"""frozen_kline_router.py — Locked Pass 2 (`G4P2-20261218`) TRUE FrozenDirectionalEncoder,
Modality-Separated Normalized Pooling & Fail-Closed K-Line Router (`G0-10`).

Directly implements Astra's Pass 1 + Pass 2 contract (`docs/MINSKY_GEMMA4_SOCRATIC_PASSES.md`):
  - ZERO lexical hashing, ZERO regex cues, ZERO silent seed fallback.
  - Extracts frozen post-block residual hidden states `H` via PyTorch forward hook on a configurable
    decoder block (`eval()`, `torch.inference_mode()`, `disable_adapter()`, `use_cache=False`, and
    EXPLICIT `logits_to_keep=0` with strict `assert hidden.shape[1] == input_token_count` catching
    the `transformers 5.24.1` E4B borrower sequence-slicing trap!).
  - Supports TWO pooling contracts:
      1. Text-only Astra pooling: `u = cat([mean(H[user_mask]), H[last_user]])` in `R^{2*D}`.
      2. **Modality-Separated Normalized Pooling (`pooling_mode="modality_separated"`)**:
         eliminates 87.5% vision dilution (280 vision vs 40 text tokens) via:
           `m_T = mean_{i in T} H_i`
           `h_Q = H_{last semantic text}` (fallback to `m_V`/`m_A` if text absent)
           `m_V = (1 / N_I) * sum_j mean_{i in I_j} H_i`
           `m_A = (1 / N_A) * sum_j mean_{i in A_j} H_i`
           `v = normalize([alpha_T * norm(m_T - mu_T), alpha_Q * norm(h_Q - mu_Q),
                           alpha_V * norm(m_V - mu_V), alpha_A * norm(m_A - mu_A),
                           m_presence])`
  - Training-only balanced centering + sub-skill max-cosine + optional closed-form FP64 ridge probe.
  - Rich fail-closed SHA-256 manifest (`gemma4_minsky_kline_v2`) + `SafeKLineDispatcher` explicitly
    routing to a declared Stock policy whenever manifest validation fails.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn


class RouterManifestError(RuntimeError):
    """Fail-closed exception raised on missing coverage, tampered checksums, or model mismatch."""


def resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for chain in candidates:
        cur: Any = model
        ok = True
        for attr in chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    raise ValueError(f"Could not locate decoder `layers` ModuleList on {type(model).__name__}")


def resolve_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        hs = getattr(tc, "hidden_size", None)
        if hs is not None:
            return int(hs)
    layers = resolve_decoder_layers(model)
    hs = getattr(layers[0], "hidden_size", None)
    if hs is not None:
        return int(hs)
    raise ValueError(f"Could not resolve text hidden_size for {type(model).__name__}")


def default_hook_layer_idx(num_hidden_layers: int) -> int:
    """Default ~2/3 depth residual block (0-based): 23/36 for Qwen3.5-9B, 31/48 for Gemma 4 12B."""
    return max(0, min(num_hidden_layers - 1, round(num_hidden_layers * (2.0 / 3.0)) - 1))


@contextmanager
def _frozen_base_inference(model: nn.Module):
    was_training = model.training
    model.eval()
    disable_ctx = model.disable_adapter() if hasattr(model, "disable_adapter") and callable(model.disable_adapter) else None
    try:
        if disable_ctx is not None:
            with disable_ctx, torch.inference_mode():
                yield
        else:
            with torch.inference_mode():
                yield
    finally:
        if was_training:
            model.train()


@dataclass
class ModalityRawFeatures:
    """Raw per-modality pooled vectors before training-only centering & normalization."""

    m_text: torch.Tensor       # [B, D]
    h_last_text: torch.Tensor  # [B, D]
    m_vision: torch.Tensor     # [B, D]
    m_audio: torch.Tensor      # [B, D]
    presence: torch.Tensor     # [B, 3] (has_text, has_vision, has_audio) in {0.0, 1.0}

    def as_concat_u(self) -> torch.Tensor:
        """Legacy 2*D text concat `[m_text, h_last_text]`."""
        return torch.cat([self.m_text, self.h_last_text], dim=-1)


class FrozenDirectionalEncoder:
    """Extracts frozen post-block residual representations via forward hook (ZERO lexical hashing)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        layer_idx: int | None = None,
        backbone_model_id: str | None = None,
        backbone_revision: str = "unspecified",
    ) -> None:
        self.model = model
        self.layers = resolve_decoder_layers(model)
        self.num_hidden_layers = len(self.layers)
        self.layer_idx = default_hook_layer_idx(self.num_hidden_layers) if layer_idx is None else int(layer_idx)
        if not (0 <= self.layer_idx < self.num_hidden_layers):
            raise ValueError(f"layer_idx={self.layer_idx} out of range [0, {self.num_hidden_layers - 1}]")
        self.hidden_size = resolve_hidden_size(model)
        self.feature_dim = 2 * self.hidden_size
        self.multimodal_feature_dim = 4 * self.hidden_size + 3
        self.backbone_model_id = backbone_model_id or str(
            getattr(getattr(model, "config", None), "_name_or_path", type(model).__name__)
        )
        self.backbone_revision = backbone_revision
        self._supports_logits_to_keep = "logits_to_keep" in inspect.signature(model.forward).parameters

    @staticmethod
    def build_user_mask(
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        exclude_token_ids: set[int] | None = None,
        user_spans: Sequence[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError(f"Expected 2D input_ids [B, T], got shape {tuple(input_ids.shape)}")
        bsz, seq_len = input_ids.shape
        mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=input_ids.device)
        if attention_mask is not None:
            mask &= attention_mask.to(device=input_ids.device).bool()
        if user_spans is not None:
            if len(user_spans) != bsz:
                raise ValueError(f"user_spans len {len(user_spans)} != batch size {bsz}")
            span_mask = torch.zeros_like(mask)
            for b, (lo, hi) in enumerate(user_spans):
                lo_c = max(0, min(seq_len, int(lo)))
                hi_c = max(lo_c, min(seq_len, int(hi)))
                span_mask[b, lo_c:hi_c] = True
            mask &= span_mask
        if exclude_token_ids:
            for tid in exclude_token_ids:
                mask &= (input_ids != int(tid))
        return mask

    def _capture_full_sequence_hidden(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        extra_forward_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of `input_ids` or `inputs_embeds`")
        ref_dev = next(self.model.parameters()).device
        if input_ids is not None:
            input_ids = input_ids.to(ref_dev)
            bsz, seq_len = input_ids.shape
        else:
            assert inputs_embeds is not None
            inputs_embeds = inputs_embeds.to(ref_dev)
            bsz, seq_len = inputs_embeds.shape[:2]

        captured: list[torch.Tensor] = []

        def _hook(_module: nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, (tuple, list)) else out
            if not isinstance(h, torch.Tensor):
                raise RuntimeError(f"Hooked layer {self.layer_idx} output is not a Tensor: {type(h)}")
            captured.append(h.detach())

        handle = self.layers[self.layer_idx].register_forward_hook(_hook)
        try:
            fwd_kwargs: dict[str, Any] = dict(extra_forward_kwargs or {})
            fwd_kwargs["use_cache"] = False
            # Explicitly force full-sequence computation (defeats transformers 5.24.1 `logits_to_keep=1` slicing trap!)
            if self._supports_logits_to_keep and "logits_to_keep" not in fwd_kwargs:
                fwd_kwargs["logits_to_keep"] = 0
            if input_ids is not None:
                fwd_kwargs["input_ids"] = input_ids
            else:
                fwd_kwargs["inputs_embeds"] = inputs_embeds
            if attention_mask is not None:
                fwd_kwargs["attention_mask"] = attention_mask.to(ref_dev)

            with _frozen_base_inference(self.model):
                _ = self.model(**fwd_kwargs)
        finally:
            handle.remove()

        if len(captured) != 1:
            raise RuntimeError(f"Expected 1 hook capture on layer {self.layer_idx}, got {len(captured)}")
        h = captured[0].float()
        # Hard Pass 2 B6/G0-10 full-sequence assertion!
        if h.dim() != 3 or h.shape[0] != bsz or h.shape[1] != seq_len or h.shape[2] != self.hidden_size:
            raise RuntimeError(
                f"Full-sequence hidden assertion failed: got {tuple(h.shape)}, expected ({bsz}, {seq_len}, {self.hidden_size})"
            )
        if not torch.isfinite(h).all():
            raise RuntimeError("Non-finite hidden state encountered in FrozenDirectionalEncoder.")
        return h

    @staticmethod
    def _mean_over_contiguous_spans(h_row: torch.Tensor, mask_row: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Compute `(1 / N_spans) * sum_j mean_{i in span_j} H_i` so multi-image/audio spans are balanced."""
        idx = torch.nonzero(mask_row, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return torch.zeros(h_row.shape[-1], dtype=torch.float32, device=h_row.device), False
        # Split into contiguous spans
        span_means: list[torch.Tensor] = []
        start = 0
        for pos in range(1, idx.numel()):
            if int(idx[pos].item()) != int(idx[pos - 1].item()) + 1:
                span_means.append(h_row[idx[start:pos]].mean(dim=0))
                start = pos
        span_means.append(h_row[idx[start:]].mean(dim=0))
        return torch.stack(span_means, dim=0).mean(dim=0), True

    def encode_modality_batch(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        user_mask: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        extra_forward_kwargs: dict[str, Any] | None = None,
    ) -> ModalityRawFeatures:
        """Pass 2 B6/G0-10 modality-separated pooling (`m_T`, `h_last_text`, `m_V`, `m_A`, `presence`).

        `mm_token_type_ids`: `0=text`, `1=image`, `2=video`, `3=audio` (all intersected with `user_mask`).
        """
        h = self._capture_full_sequence_hidden(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            extra_forward_kwargs=extra_forward_kwargs,
        )
        bsz, seq_len, d = h.shape
        dev = h.device

        if user_mask is None:
            umask = attention_mask.to(dev).bool() if attention_mask is not None else torch.ones((bsz, seq_len), dtype=torch.bool, device=dev)
        else:
            umask = user_mask.to(dev).bool()
            if attention_mask is not None:
                umask = umask & attention_mask.to(dev).bool()

        if not bool(umask.any(dim=1).all().item()):
            raise ValueError("user_mask has an all-False row; refusing to pool empty user span.")

        mm = torch.zeros((bsz, seq_len), dtype=torch.long, device=dev) if mm_token_type_ids is None else mm_token_type_ids.to(dev)

        m_text = torch.zeros((bsz, d), dtype=torch.float32)
        h_last_text = torch.zeros((bsz, d), dtype=torch.float32)
        m_vision = torch.zeros((bsz, d), dtype=torch.float32)
        m_audio = torch.zeros((bsz, d), dtype=torch.float32)
        presence = torch.zeros((bsz, 3), dtype=torch.float32)

        for b in range(bsz):
            t_mask = umask[b] & (mm[b] == 0)
            v_mask = umask[b] & ((mm[b] == 1) | (mm[b] == 2))
            a_mask = umask[b] & (mm[b] == 3)

            v_vec, has_v = self._mean_over_contiguous_spans(h[b], v_mask)
            a_vec, has_a = self._mean_over_contiguous_spans(h[b], a_mask)

            t_idx = torch.nonzero(t_mask, as_tuple=False).squeeze(-1)
            has_t = t_idx.numel() > 0
            if has_t:
                t_vec = h[b, t_idx].mean(dim=0)
                q_vec = h[b, t_idx[-1]]
            else:
                # Defined image/audio-only fallback (Astra Pass 1 B6)
                t_vec = torch.zeros(d, dtype=torch.float32, device=dev)
                q_vec = v_vec if has_v else a_vec

            m_text[b] = t_vec.cpu()
            h_last_text[b] = q_vec.cpu()
            m_vision[b] = v_vec.cpu()
            m_audio[b] = a_vec.cpu()
            presence[b, 0] = 1.0 if has_t else 0.0
            presence[b, 1] = 1.0 if has_v else 0.0
            presence[b, 2] = 1.0 if has_a else 0.0

        return ModalityRawFeatures(
            m_text=m_text,
            h_last_text=h_last_text,
            m_vision=m_vision,
            m_audio=m_audio,
            presence=presence,
        )

    def encode_batch(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        user_mask: torch.Tensor | None = None,
        extra_forward_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Return text-only `[mean(H[user_mask]), H[last_user]]` in FP32 `[B, 2*D]`."""
        feats = self.encode_modality_batch(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            user_mask=user_mask,
            mm_token_type_ids=None,
            extra_forward_kwargs=extra_forward_kwargs,
        )
        return feats.as_concat_u()


# ---------------------------------------------------------------------------
# 2. K-Line Router (Text & Modality-Separated) + Fail-Closed Stock Dispatcher
# ---------------------------------------------------------------------------

def _sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().contiguous().cpu().to(torch.float32).numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norm = x.norm(p=2, dim=-1, keepdim=True)
    if bool((norm < eps).any().item()):
        raise ValueError("Zero-norm directional vector encountered during normalization.")
    return x / norm


def _safe_optional_l2_normalize(x: torch.Tensor, present_mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize rows where `present_mask > 0.5`; emit exact zeros where modality is absent."""
    out = torch.zeros_like(x)
    sel = present_mask > 0.5
    if bool(sel.any().item()):
        sub = x[sel]
        nrm = sub.norm(p=2, dim=-1, keepdim=True).clamp(min=eps)
        out[sel] = sub / nrm
    return out


@dataclass
class KLineRouteDecision:
    primary_expert: str
    secondary_expert: str | None
    policy_mode: str  # "single" | "margin_fallback" | "stock_fail_closed"
    best_subskill: str
    margin: float
    margin_threshold: float
    cosine_scores: dict[str, float]
    subskill_scores: dict[str, dict[str, float]]
    ridge_scores: dict[str, float] | None
    scoring_backend: str  # "cosine" | "ridge" | "fail_closed"
    reason: str


class FrozenKLineRouter:
    """Semantic K-Line router supporting text (`2*D`) and modality-separated (`4*D + 3`) representations."""

    POOLING_SPEC_TEXT = "cat(mean(H[user_mask]), H[last_user])"
    POOLING_SPEC_MM = "normalize([alpha_T*mT, alpha_Q*hQ, alpha_V*mV, alpha_A*mA, presence])"

    def __init__(
        self,
        *,
        backbone_model_id: str,
        layer_idx: int,
        hidden_size: int,
        required_experts: Sequence[str],
        required_subskills: dict[str, Sequence[str]] | None = None,
        margin_threshold: float = 0.05,
        backbone_revision: str = "unspecified",
        pooling_mode: str = "text",  # "text" | "modality_separated"
        modality_weights: tuple[float, float, float, float, float] = (1.0, 1.0, 0.75, 0.75, 0.25),
        tokenizer_sha256: str = "unspecified",
        template_sha256: str = "unspecified",
        adapter_hashes: dict[str, str] | None = None,
    ) -> None:
        if pooling_mode not in ("text", "modality_separated"):
            raise ValueError(f"Unsupported pooling_mode: {pooling_mode!r}")
        self.backbone_model_id = str(backbone_model_id)
        self.backbone_revision = str(backbone_revision)
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(hidden_size)
        self.pooling_mode = pooling_mode
        self.pooling_spec = self.POOLING_SPEC_MM if pooling_mode == "modality_separated" else self.POOLING_SPEC_TEXT
        self.modality_weights = tuple(float(w) for w in modality_weights)
        self.feature_dim = (4 * self.hidden_size + 3) if pooling_mode == "modality_separated" else (2 * self.hidden_size)
        self.required_experts = tuple(sorted(set(required_experts)))
        if len(self.required_experts) < 2:
            raise ValueError("FrozenKLineRouter requires at least 2 experts.")
        self.required_subskills: dict[str, tuple[str, ...]] = (
            {e: tuple(sorted(set(ss))) for e, ss in required_subskills.items()}
            if required_subskills is not None
            else {}
        )
        self.margin_threshold = float(margin_threshold)
        self.tokenizer_sha256 = str(tokenizer_sha256)
        self.template_sha256 = str(template_sha256)
        self.adapter_hashes = dict(adapter_hashes or {})

        self.mu_train: torch.Tensor | None = None
        self.mu_modalities: dict[str, torch.Tensor] = {}  # For modality_separated centering (T, Q, V, A)
        self.prototypes: dict[str, dict[str, torch.Tensor]] = {}
        self.ridge_weights: torch.Tensor | None = None
        self.ridge_bias: torch.Tensor | None = None
        self.ridge_experts: tuple[str, ...] = ()
        self.ridge_lambda: float | None = None
        self.train_counts: dict[str, dict[str, int]] = {}
        self._is_ready: bool = False

    def _assert_ready(self) -> None:
        if not self._is_ready:
            raise RouterManifestError("FrozenKLineRouter is uninitialized; call fit() or load_verified() first.")
        if self.pooling_mode == "text" and self.mu_train is None:
            raise RouterManifestError("Missing mu_train for text pooling mode.")
        if self.pooling_mode == "modality_separated" and set(self.mu_modalities.keys()) != {"T", "Q", "V", "A"}:
            raise RouterManifestError("Missing modality centering vectors for modality_separated mode.")
        missing_exp = [e for e in self.required_experts if e not in self.prototypes or not self.prototypes[e]]
        if missing_exp:
            raise RouterManifestError(f"Incomplete expert coverage in K-Line router: missing {missing_exp}")
        for exp, req_subs in self.required_subskills.items():
            got = set(self.prototypes.get(exp, {}).keys())
            missing_sub = [s for s in req_subs if s not in got]
            if missing_sub:
                raise RouterManifestError(f"Incomplete sub-skill coverage for {exp}: missing {missing_sub}")

    def _check_coverage(self, grouped_keys: dict[str, set[str]]) -> None:
        missing_exp = [e for e in self.required_experts if e not in grouped_keys or not grouped_keys[e]]
        if missing_exp:
            raise RouterManifestError(f"Cannot fit router: missing required experts {missing_exp}")
        for exp, req_subs in self.required_subskills.items():
            present = grouped_keys.get(exp, set())
            missing_sub = [s for s in req_subs if s not in present]
            if missing_sub:
                raise RouterManifestError(f"Cannot fit router: expert {exp} missing sub-skills {missing_sub}")

    def compose_modality_v(self, feats: ModalityRawFeatures) -> torch.Tensor:
        """Transform raw `ModalityRawFeatures` into unit-norm `v in R^{4*D+3}` using frozen training centers."""
        assert set(self.mu_modalities.keys()) == {"T", "Q", "V", "A"}
        a_t, a_q, a_v, a_a, a_p = self.modality_weights
        p_t = feats.presence[:, 0]
        p_v = feats.presence[:, 1]
        p_a = feats.presence[:, 2]
        p_q = torch.ones_like(p_t)  # Last semantic text or defined image/audio fallback is always populated

        m_t = _safe_optional_l2_normalize(feats.m_text.float() - self.mu_modalities["T"], p_t) * a_t
        h_q = _safe_optional_l2_normalize(feats.h_last_text.float() - self.mu_modalities["Q"], p_q) * a_q
        m_v = _safe_optional_l2_normalize(feats.m_vision.float() - self.mu_modalities["V"], p_v) * a_v
        m_a = _safe_optional_l2_normalize(feats.m_audio.float() - self.mu_modalities["A"], p_a) * a_a
        pres = feats.presence.float() * a_p
        return _safe_l2_normalize(torch.cat([m_t, h_q, m_v, m_a, pres], dim=-1))

    def fit_modality(
        self,
        grouped_train_feats: dict[str, dict[str, ModalityRawFeatures]],
        *,
        balanced_centering: bool = True,
        ridge_lambda: float | None = None,
    ) -> dict[str, Any]:
        """Fit modality-separated training-only centers `mu_{T,Q,V,A}`, unit sub-skill prototypes & optional ridge."""
        if self.pooling_mode != "modality_separated":
            raise ValueError("fit_modality() requires pooling_mode='modality_separated'")
        self._check_coverage({e: set(sm.keys()) for e, sm in grouped_train_feats.items()})

        means_by_mod: dict[str, list[torch.Tensor]] = {"T": [], "Q": [], "V": [], "A": []}
        counts: dict[str, dict[str, int]] = {}
        for exp in sorted(grouped_train_feats.keys()):
            counts[exp] = {}
            for sub in sorted(grouped_train_feats[exp].keys()):
                f = grouped_train_feats[exp][sub]
                n = int(f.m_text.shape[0])
                if n == 0 or f.m_text.shape[1] != self.hidden_size:
                    raise ValueError(f"Bad modality feature shape for ({exp},{sub})")
                counts[exp][sub] = n
                if bool((f.presence[:, 0] > 0.5).any().item()):
                    means_by_mod["T"].append(f.m_text[f.presence[:, 0] > 0.5].double().mean(dim=0))
                means_by_mod["Q"].append(f.h_last_text.double().mean(dim=0))
                if bool((f.presence[:, 1] > 0.5).any().item()):
                    means_by_mod["V"].append(f.m_vision[f.presence[:, 1] > 0.5].double().mean(dim=0))
                if bool((f.presence[:, 2] > 0.5).any().item()):
                    means_by_mod["A"].append(f.m_audio[f.presence[:, 2] > 0.5].double().mean(dim=0))

        self.mu_modalities = {
            m: (
                torch.stack(lst, dim=0).mean(dim=0).to(torch.float32)
                if lst
                else torch.zeros(self.hidden_size, dtype=torch.float32)
            )
            for m, lst in means_by_mod.items()
        }
        self.mu_train = torch.zeros(self.feature_dim, dtype=torch.float32)

        prototypes: dict[str, dict[str, torch.Tensor]] = {}
        v_groups: dict[str, dict[str, torch.Tensor]] = {}
        for exp in sorted(grouped_train_feats.keys()):
            prototypes[exp] = {}
            v_groups[exp] = {}
            for sub in sorted(grouped_train_feats[exp].keys()):
                v = self.compose_modality_v(grouped_train_feats[exp][sub])
                v_groups[exp][sub] = v
                prototypes[exp][sub] = _safe_l2_normalize(v.double().mean(dim=0, keepdim=True)).squeeze(0).to(torch.float32)

        self.prototypes = prototypes
        self.train_counts = counts
        self.ridge_weights = None
        self.ridge_bias = None
        self.ridge_experts = ()
        self.ridge_lambda = None
        if ridge_lambda is not None:
            self._fit_ridge_on_v(v_groups, lam=float(ridge_lambda), balanced_weights=balanced_centering)
        self._is_ready = True
        self._assert_ready()
        return {
            "pooling_mode": self.pooling_mode,
            "n_experts": len(self.prototypes),
            "n_subskills": sum(len(v) for v in self.prototypes.values()),
            "train_counts": counts,
            "ridge_fitted": self.ridge_weights is not None,
        }

    def fit(
        self,
        grouped_train_u: dict[str, dict[str, torch.Tensor]],
        *,
        balanced_centering: bool = True,
        ridge_lambda: float | None = None,
    ) -> dict[str, Any]:
        """Fit text-mode (`2*D`) training-only centering `mu_train`, unit sub-skill prototypes & optional ridge."""
        if self.pooling_mode != "text":
            raise ValueError("fit() is for pooling_mode='text'; use fit_modality() for modality_separated mode.")
        self._check_coverage(
            {e: {s for s, t in sm.items() if isinstance(t, torch.Tensor) and t.shape[0] > 0} for e, sm in grouped_train_u.items()}
        )

        subskill_means: list[torch.Tensor] = []
        all_rows: list[torch.Tensor] = []
        clean_groups: dict[str, dict[str, torch.Tensor]] = {}
        counts: dict[str, dict[str, int]] = {}

        for exp in sorted(grouped_train_u.keys()):
            clean_groups[exp] = {}
            counts[exp] = {}
            for sub in sorted(grouped_train_u[exp].keys()):
                u = grouped_train_u[exp][sub].detach().cpu().to(torch.float64)
                if u.dim() != 2 or u.shape[0] == 0 or u.shape[1] != self.feature_dim:
                    raise ValueError(f"Bad training tensor for ({exp}, {sub}): shape {tuple(u.shape)}")
                if not torch.isfinite(u).all():
                    raise ValueError(f"Non-finite training vectors in ({exp}, {sub})")
                clean_groups[exp][sub] = u
                counts[exp][sub] = int(u.shape[0])
                subskill_means.append(u.mean(dim=0))
                all_rows.append(u)

        mu64 = torch.stack(subskill_means, dim=0).mean(dim=0) if balanced_centering else torch.cat(all_rows, dim=0).mean(dim=0)
        prototypes: dict[str, dict[str, torch.Tensor]] = {}
        v_groups: dict[str, dict[str, torch.Tensor]] = {}
        for exp, sub_map in clean_groups.items():
            prototypes[exp] = {}
            v_groups[exp] = {}
            for sub, u in sub_map.items():
                v = _safe_l2_normalize(u - mu64.unsqueeze(0))
                v_groups[exp][sub] = v.to(torch.float32)
                prototypes[exp][sub] = _safe_l2_normalize(v.mean(dim=0, keepdim=True)).squeeze(0).to(torch.float32)

        self.mu_train = mu64.to(torch.float32)
        self.prototypes = prototypes
        self.train_counts = counts
        self.ridge_weights = None
        self.ridge_bias = None
        self.ridge_experts = ()
        self.ridge_lambda = None
        if ridge_lambda is not None:
            self._fit_ridge_on_v(v_groups, lam=float(ridge_lambda), balanced_weights=balanced_centering)

        self._is_ready = True
        self._assert_ready()
        return {
            "pooling_mode": self.pooling_mode,
            "n_experts": len(self.prototypes),
            "n_subskills": sum(len(v) for v in self.prototypes.values()),
            "train_counts": counts,
            "balanced_centering": balanced_centering,
            "ridge_fitted": self.ridge_weights is not None,
        }

    def _fit_ridge_on_v(
        self,
        v_groups: dict[str, dict[str, torch.Tensor]],
        *,
        lam: float,
        balanced_weights: bool,
    ) -> None:
        if lam <= 0.0:
            raise ValueError(f"ridge lambda must be > 0, got {lam}")
        experts = tuple(sorted(v_groups.keys()))
        n_cls = len(experts)
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        ws: list[torch.Tensor] = []
        for cls_idx, exp in enumerate(experts):
            v_exp = torch.cat([t.detach().cpu().to(torch.float64) for t in v_groups[exp].values()], dim=0)
            n_e = v_exp.shape[0]
            y_exp = torch.zeros((n_e, n_cls), dtype=torch.float64)
            y_exp[:, cls_idx] = 1.0
            w_e = torch.full((n_e,), (1.0 / n_e) if balanced_weights else 1.0, dtype=torch.float64)
            xs.append(v_exp)
            ys.append(y_exp)
            ws.append(w_e)

        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        sw = torch.cat(ws, dim=0)
        sw = sw * (X.shape[0] / sw.sum())
        ones = torch.ones((X.shape[0], 1), dtype=torch.float64)
        Xa = torch.cat([X, ones], dim=1)
        Xaw = Xa * sw.unsqueeze(1)
        gram = Xaw.T @ Xa
        reg = torch.eye(self.feature_dim + 1, dtype=torch.float64) * float(lam)
        reg[-1, -1] = 1e-8
        sol = torch.linalg.solve(gram + reg, Xaw.T @ Y)
        self.ridge_weights = sol[:-1, :].to(torch.float32).contiguous()
        self.ridge_bias = sol[-1, :].to(torch.float32).contiguous()
        self.ridge_experts = experts
        self.ridge_lambda = float(lam)

    def normalize_u(self, u: torch.Tensor) -> torch.Tensor:
        self._assert_ready()
        assert self.mu_train is not None
        u_f = u.detach().cpu().to(torch.float32)
        if u_f.shape[-1] != self.feature_dim:
            raise ValueError(f"Vector dim {u_f.shape[-1]} != expected {self.feature_dim}")
        return _safe_l2_normalize(u_f - self.mu_train)

    def _route_normalized_v(
        self,
        v: torch.Tensor,
        *,
        use_ridge: bool = False,
        allow_margin_fallback: bool = True,
        margin_threshold: float | None = None,
    ) -> KLineRouteDecision:
        subskill_scores: dict[str, dict[str, float]] = {}
        cosine_scores: dict[str, float] = {}
        raw_cosine: dict[str, float] = {}
        best_sub_per_exp: dict[str, str] = {}

        for exp, sub_map in self.prototypes.items():
            s_dict = {sub: float(torch.dot(v, proto).item()) for sub, proto in sub_map.items()}
            subskill_scores[exp] = {k: round(val, 6) for k, val in s_dict.items()}
            best_sub, best_val = max(s_dict.items(), key=lambda kv: kv[1])
            raw_cosine[exp] = best_val  # Rank on UNROUNDED exact scores!
            cosine_scores[exp] = round(best_val, 6)
            best_sub_per_exp[exp] = best_sub

        ridge_scores: dict[str, float] | None = None
        raw_ridge: dict[str, float] | None = None
        if self.ridge_weights is not None and self.ridge_bias is not None:
            logits = (v @ self.ridge_weights) + self.ridge_bias
            raw_ridge = {exp: float(logits[i].item()) for i, exp in enumerate(self.ridge_experts)}
            ridge_scores = {k: round(val, 6) for k, val in raw_ridge.items()}

        if use_ridge:
            if raw_ridge is None:
                raise RouterManifestError("use_ridge=True requested, but ridge probe has not been fitted.")
            active_raw = raw_ridge
            backend = "ridge"
        else:
            active_raw = raw_cosine
            backend = "cosine"

        ranked = sorted(active_raw.items(), key=lambda kv: kv[1], reverse=True)
        top1_exp, s1 = ranked[0]
        top2_exp, s2 = ranked[1]
        margin = float(s1 - s2)
        thresh = self.margin_threshold if margin_threshold is None else float(margin_threshold)

        if allow_margin_fallback and margin < thresh:
            return KLineRouteDecision(
                primary_expert=top1_exp,
                secondary_expert=top2_exp,
                policy_mode="margin_fallback",
                best_subskill=best_sub_per_exp[top1_exp],
                margin=round(margin, 6),
                margin_threshold=thresh,
                cosine_scores=cosine_scores,
                subskill_scores=subskill_scores,
                ridge_scores=ridge_scores,
                scoring_backend=backend,
                reason=f"margin={margin:.4f} < threshold={thresh:.4f} -> invoke secondary [{top2_exp}]",
            )
        return KLineRouteDecision(
            primary_expert=top1_exp,
            secondary_expert=None,
            policy_mode="single",
            best_subskill=best_sub_per_exp[top1_exp],
            margin=round(margin, 6),
            margin_threshold=thresh,
            cosine_scores=cosine_scores,
            subskill_scores=subskill_scores,
            ridge_scores=ridge_scores,
            scoring_backend=backend,
            reason=f"margin={margin:.4f} >= threshold={thresh:.4f} -> single [{top1_exp}/{best_sub_per_exp[top1_exp]}]",
        )

    def route_vector(
        self,
        u: torch.Tensor,
        *,
        use_ridge: bool = False,
        allow_margin_fallback: bool = True,
        margin_threshold: float | None = None,
    ) -> KLineRouteDecision:
        self._assert_ready()
        if self.pooling_mode != "text":
            raise ValueError("route_vector() is for text mode; use route_modality_features() for modality_separated mode.")
        if u.dim() == 2 and u.shape[0] == 1:
            u = u.squeeze(0)
        if u.dim() != 1:
            raise ValueError(f"Expected 1D vector u [2*D], got shape {tuple(u.shape)}")
        v = self.normalize_u(u)
        return self._route_normalized_v(
            v, use_ridge=use_ridge, allow_margin_fallback=allow_margin_fallback, margin_threshold=margin_threshold
        )

    def route_modality_features(
        self,
        feats: ModalityRawFeatures,
        *,
        row_idx: int = 0,
        use_ridge: bool = False,
        allow_margin_fallback: bool = True,
        margin_threshold: float | None = None,
    ) -> KLineRouteDecision:
        self._assert_ready()
        if self.pooling_mode != "modality_separated":
            raise ValueError("route_modality_features() requires pooling_mode='modality_separated'")
        v_batch = self.compose_modality_v(feats)
        return self._route_normalized_v(
            v_batch[row_idx],
            use_ridge=use_ridge,
            allow_margin_fallback=allow_margin_fallback,
            margin_threshold=margin_threshold,
        )

    def save_bundle(self, bundle_dir: Path) -> dict[str, Any]:
        self._assert_ready()
        bundle_dir = Path(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)

        tensors: dict[str, torch.Tensor] = {}
        hashes: dict[str, str] = {}
        if self.mu_train is not None:
            tensors["mu_train"] = self.mu_train.contiguous().cpu().to(torch.float32)
            hashes["mu_train"] = _sha256_tensor(tensors["mu_train"])
        for m, t in sorted(self.mu_modalities.items()):
            key = f"mu_mod::{m}"
            tensors[key] = t.contiguous().cpu().to(torch.float32)
            hashes[key] = _sha256_tensor(tensors[key])

        proto_index: dict[str, list[str]] = {}
        for exp in sorted(self.prototypes.keys()):
            proto_index[exp] = sorted(self.prototypes[exp].keys())
            for sub in proto_index[exp]:
                key = f"proto::{exp}::{sub}"
                t = self.prototypes[exp][sub].contiguous().cpu().to(torch.float32)
                tensors[key] = t
                hashes[key] = _sha256_tensor(t)

        if self.ridge_weights is not None and self.ridge_bias is not None:
            tensors["ridge_weights"] = self.ridge_weights.contiguous().cpu().to(torch.float32)
            tensors["ridge_bias"] = self.ridge_bias.contiguous().cpu().to(torch.float32)
            hashes["ridge_weights"] = _sha256_tensor(tensors["ridge_weights"])
            hashes["ridge_bias"] = _sha256_tensor(tensors["ridge_bias"])

        weights_path = bundle_dir / "kline_prototypes.pt"
        torch.save(tensors, weights_path)
        weights_file_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()

        manifest = {
            "schema_version": "gemma4_minsky_kline_v2",
            "backbone_model_id": self.backbone_model_id,
            "backbone_revision": self.backbone_revision,
            "tokenizer_sha256": self.tokenizer_sha256,
            "template_sha256": self.template_sha256,
            "adapter_hashes": self.adapter_hashes,
            "layer_idx": self.layer_idx,
            "hidden_size": self.hidden_size,
            "feature_dim": self.feature_dim,
            "pooling_mode": self.pooling_mode,
            "pooling_spec": self.pooling_spec,
            "modality_weights": list(self.modality_weights),
            "required_experts": list(self.required_experts),
            "required_subskills": {e: list(ss) for e, ss in self.required_subskills.items()},
            "prototype_index": proto_index,
            "margin_threshold": self.margin_threshold,
            "ridge_experts": list(self.ridge_experts),
            "ridge_lambda": self.ridge_lambda,
            "train_counts": self.train_counts,
            "weights_file": weights_path.name,
            "weights_file_sha256": weights_file_sha,
            "tensor_sha256": hashes,
        }
        manifest_text = json.dumps(manifest, indent=2, sort_keys=True)
        (bundle_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
        manifest["manifest_sha256"] = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
        return manifest

    @classmethod
    def load_verified(
        cls,
        bundle_dir: Path,
        *,
        expected_manifest_sha256: str | None = None,
        expected_backbone_model_id: str | None = None,
        expected_backbone_revision: str | None = None,
        expected_layer_idx: int | None = None,
        expected_hidden_size: int | None = None,
        expected_tokenizer_sha256: str | None = None,
        expected_template_sha256: str | None = None,
        expected_margin_threshold: float | None = None,
        required_experts: Sequence[str] | None = None,
        required_subskills: dict[str, Sequence[str]] | None = None,
    ) -> "FrozenKLineRouter":
        try:
            bundle_dir = Path(bundle_dir)
            manifest_path = bundle_dir / "manifest.json"
            if not manifest_path.exists():
                raise RouterManifestError(f"Missing K-Line manifest: {manifest_path}")
            manifest_bytes = manifest_path.read_bytes()
            if expected_manifest_sha256 is not None:
                act_msha = hashlib.sha256(manifest_bytes).hexdigest()
                if act_msha != expected_manifest_sha256:
                    raise RouterManifestError(f"Manifest SHA-256 mismatch: {act_msha} != {expected_manifest_sha256}")
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if not isinstance(manifest, dict):
                raise RouterManifestError("Manifest root must be a JSON object")

            if manifest.get("schema_version") not in ("gemma4_minsky_kline_v1", "gemma4_minsky_kline_v2"):
                raise RouterManifestError(f"Unsupported manifest schema: {manifest.get('schema_version')}")

            pooling_mode = str(manifest.get("pooling_mode", "text"))
            exp_spec = cls.POOLING_SPEC_MM if pooling_mode == "modality_separated" else cls.POOLING_SPEC_TEXT
            if manifest.get("pooling_spec") != exp_spec:
                raise RouterManifestError(f"Pooling spec mismatch: {manifest.get('pooling_spec')} != {exp_spec}")

            if expected_backbone_model_id is not None and manifest["backbone_model_id"] != expected_backbone_model_id:
                raise RouterManifestError(f"Backbone mismatch: {manifest['backbone_model_id']} != {expected_backbone_model_id}")
            if expected_backbone_revision is not None and manifest.get("backbone_revision") != expected_backbone_revision:
                raise RouterManifestError(
                    f"Backbone revision mismatch: {manifest.get('backbone_revision')} != {expected_backbone_revision}"
                )
            if expected_layer_idx is not None and int(manifest["layer_idx"]) != int(expected_layer_idx):
                raise RouterManifestError(f"Layer mismatch: {manifest['layer_idx']} != {expected_layer_idx}")
            if expected_hidden_size is not None and int(manifest["hidden_size"]) != int(expected_hidden_size):
                raise RouterManifestError(f"Hidden size mismatch: {manifest['hidden_size']} != {expected_hidden_size}")
            if expected_tokenizer_sha256 is not None and manifest.get("tokenizer_sha256") != expected_tokenizer_sha256:
                raise RouterManifestError("Tokenizer SHA-256 mismatch")
            if expected_template_sha256 is not None and manifest.get("template_sha256") != expected_template_sha256:
                raise RouterManifestError("Template SHA-256 mismatch")
            if expected_margin_threshold is not None and abs(float(manifest["margin_threshold"]) - float(expected_margin_threshold)) > 1e-9:
                raise RouterManifestError(
                    f"Margin threshold mismatch: {manifest['margin_threshold']} != {expected_margin_threshold}"
                )
            if required_experts is not None:
                exp_order = sorted(set(required_experts))
                if list(manifest["required_experts"]) != exp_order:
                    raise RouterManifestError(
                        f"Required experts order/set mismatch: {manifest['required_experts']} != {exp_order}"
                    )

            weights_path = bundle_dir / str(manifest["weights_file"])
            if not weights_path.exists():
                raise RouterManifestError(f"Missing weights file: {weights_path}")
            actual_file_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
            if actual_file_sha != manifest["weights_file_sha256"]:
                raise RouterManifestError(f"Weights file SHA-256 mismatch: {actual_file_sha} != {manifest['weights_file_sha256']}")

            tensors = torch.load(weights_path, map_location="cpu", weights_only=True)
            for key, exp_sha in manifest["tensor_sha256"].items():
                if key not in tensors:
                    raise RouterManifestError(f"Missing tensor {key!r} listed in manifest")
                if _sha256_tensor(tensors[key]) != exp_sha:
                    raise RouterManifestError(f"Tensor SHA-256 mismatch for {key!r}")
                if not torch.isfinite(tensors[key]).all():
                    raise RouterManifestError(f"Non-finite values in tensor {key!r}")

            req_exp = tuple(required_experts) if required_experts is not None else tuple(manifest["required_experts"])
            req_sub = required_subskills if required_subskills is not None else manifest.get("required_subskills", {})
            mod_w = tuple(manifest.get("modality_weights", (1.0, 1.0, 0.75, 0.75, 0.25)))
            router = cls(
                backbone_model_id=manifest["backbone_model_id"],
                backbone_revision=manifest.get("backbone_revision", "unspecified"),
                layer_idx=int(manifest["layer_idx"]),
                hidden_size=int(manifest["hidden_size"]),
                required_experts=req_exp,
                required_subskills=req_sub,
                margin_threshold=float(manifest["margin_threshold"]),
                pooling_mode=pooling_mode,
                modality_weights=mod_w,
                tokenizer_sha256=manifest.get("tokenizer_sha256", "unspecified"),
                template_sha256=manifest.get("template_sha256", "unspecified"),
                adapter_hashes=manifest.get("adapter_hashes", {}),
            )
            if "mu_train" in tensors:
                router.mu_train = tensors["mu_train"].to(torch.float32)
            for m in ("T", "Q", "V", "A"):
                k = f"mu_mod::{m}"
                if k in tensors:
                    router.mu_modalities[m] = tensors[k].to(torch.float32)

            for exp, subs in manifest["prototype_index"].items():
                router.prototypes[exp] = {}
                for sub in subs:
                    t = tensors[f"proto::{exp}::{sub}"].to(torch.float32)
                    if t.shape != (router.feature_dim,):
                        raise RouterManifestError(f"Prototype ({exp},{sub}) shape mismatch: {tuple(t.shape)}")
                    norm = float(t.norm(p=2).item())
                    if not (0.99 <= norm <= 1.01):
                        raise RouterManifestError(f"Prototype ({exp},{sub}) not unit-norm: norm={norm}")
                    router.prototypes[exp][sub] = t

            if "ridge_weights" in tensors and "ridge_bias" in tensors:
                router.ridge_weights = tensors["ridge_weights"].to(torch.float32)
                router.ridge_bias = tensors["ridge_bias"].to(torch.float32)
                router.ridge_experts = tuple(manifest["ridge_experts"])
                router.ridge_lambda = manifest.get("ridge_lambda")

            router.train_counts = manifest.get("train_counts", {})
            router._is_ready = True
            router._assert_ready()
            return router
        except RouterManifestError:
            raise
        except (KeyError, ValueError, TypeError, json.JSONDecodeError, OSError, RuntimeError) as exc:
            raise RouterManifestError(f"Fail-closed manifest/weights load error: {type(exc).__name__}: {exc}") from exc


class SafeKLineDispatcher:
    """Fail-closed dispatcher: if bundle verification fails, disables learned dispatch -> explicit Stock policy."""

    def __init__(
        self,
        bundle_dir: Path,
        *,
        stock_fallback_policy: str = "stock_default",
        **verify_kwargs: Any,
    ) -> None:
        self.stock_fallback_policy = stock_fallback_policy
        self.router: FrozenKLineRouter | None = None
        self.fail_closed_reason: str | None = None
        try:
            self.router = FrozenKLineRouter.load_verified(bundle_dir, **verify_kwargs)
        except RouterManifestError as exc:
            self.fail_closed_reason = str(exc)

    @property
    def learned_dispatch_enabled(self) -> bool:
        return self.router is not None

    def dispatch(self, x: Any, **kwargs: Any) -> KLineRouteDecision:
        if self.router is None:
            return KLineRouteDecision(
                primary_expert=self.stock_fallback_policy,
                secondary_expert=None,
                policy_mode="stock_fail_closed",
                best_subskill="none",
                margin=0.0,
                margin_threshold=0.0,
                cosine_scores={},
                subskill_scores={},
                ridge_scores=None,
                scoring_backend="fail_closed",
                reason=f"fail_closed_stock_fallback: {self.fail_closed_reason}",
            )
        if isinstance(x, ModalityRawFeatures):
            return self.router.route_modality_features(x, **kwargs)
        return self.router.route_vector(x, **kwargs)
