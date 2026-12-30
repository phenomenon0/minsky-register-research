"""Offline CPU regressions. Run after package.py, with CUDA_VISIBLE_DEVICES empty."""

import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import torch

from package import OUT, PINS
import train_only as t

sys.path.insert(0, str(OUT))
import training_helpers as h


def trial(out, *, stop=None, resume=None, seed=7):
    """Use dropout and all three host random streams. Tie CE so epoch 1 wins."""
    out.mkdir()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(4, 1))
    bias = torch.nn.Parameter(torch.tensor(0.0))
    params = dict(net.named_parameters())
    params["router_bias.u"] = bias
    batches = [list(range(8)), list(range(8, 16)), [16]] * 2

    def loss(i):
        x = torch.tensor([i / 17, random.random(), np.random.random(), 0.75], dtype=torch.float32)
        err = (net(x).sum() + bias - 1).square()
        return err, err.detach().item(), 0.

    def validate():
        return {"val_ce": 0.42}

    with contextlib.redirect_stdout(io.StringIO()):
        progress, best = t.fit(out, {"sha": "mock-data"}, params, batches, loss, validate,
                               stop_after=stop, resume=resume)
    return progress, best, t.snapshot(params)


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_package_excludes_decoders_and_benchmarks(self):
        with zipfile.ZipFile(OUT) as z:
            self.assertEqual(set(z.namelist()), {"__main__.py", "training_helpers.py", "train.json", "sources.json"})
            self.assertEqual(json.loads(z.read("sources.json")), PINS)
            self.assertEqual(z.read("__main__.py"), Path(t.__file__).read_bytes())
            code = z.read("training_helpers.py") + z.read("__main__.py")
            for banned in (b".generate(", b"def _grade", b"blind_panel", b"subprocess", b"exec(", b"eval("):
                self.assertNotIn(banned, code.replace(b".eval()", b""))

    def test_original_family_split_and_two_shuffles(self):
        with zipfile.ZipFile(OUT) as z:
            rows = json.loads(z.read("train.json"))
        batches, valid = t.make_batches(rows)
        self.assertEqual([len(rows), len(valid), len(batches)], [754, 75, 170])
        ids = [r["family_id"] for r in rows]
        val_ids = {ids[i] for i in valid}
        self.assertEqual(len(val_ids), 74)
        order = [i for i, family in enumerate(ids) if family not in val_ids]
        self.assertEqual(len(order), 679)
        rng = random.Random(t.SEED)
        families = sorted(set(ids))
        rng.shuffle(families)
        self.assertEqual(val_ids, set(families[:74]))
        for off in (0, 85):
            rng.shuffle(order)
            self.assertEqual(sum(batches[off:off + 85], []), order)

    def test_resume_before_and_after_best_and_after_final_step(self):
        full = trial(self.tmp / "full")
        self.assertEqual(full[0]["best_step"], 3)
        self.assertFalse(torch.equal(full[1]["router_bias.u"], full[2]["router_bias.u"]))
        for stop in (1, 3, 4, 5, 6):
            with self.subTest(stop=stop):
                out = self.tmp / str(stop)
                trial(out, stop=stop)
                path = out / f"step-{stop:04d}.pt"
                meta = json.loads(path.with_suffix(".json").read_text())
                self.assertEqual(meta["bytes"], path.stat().st_size)
                self.assertFalse(any(out.glob("*.partial")))
                state = t.load_trusted(path, meta["sha256"])
                replay = trial(self.tmp / f"r{stop}", resume=state, seed=99)
                self.assertEqual(full[0], replay[0])
                for a, b in zip(full[1:], replay[1:]):
                    for key in a:
                        self.assertTrue(torch.equal(a[key], b[key]), key)

    def test_tamper_rejected_before_loading(self):
        path = self.tmp / "invalid.pt"
        path.write_bytes(b"broken")
        trusted = t.digest(path)
        path.write_bytes(b"altered")
        with patch.object(torch, "load") as load, self.assertRaisesRegex(ValueError, "SHA mismatch"):
            t.load_trusted(path, trusted)
        load.assert_not_called()

    def test_invalid_identity_best_and_optimizer_rejected(self):
        out = self.tmp / "stopped"
        trial(out, stop=3)
        path = out / "step-0003.pt"
        for i, msg in enumerate(("configuration", "Incompatible tensor", "AdamW step", "best validation")):
            state = t.load_trusted(path, t.digest(path))
            if i == 0:
                state["context"]["sha"] = "different"
            elif i == 1:
                state["best"]["router_bias.u"] = torch.zeros(8)
            elif i == 2:
                state["optimizer"]["state"][0]["step"] += 1
            else:
                state["progress"]["best_step"] = 2
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
                trial(self.tmp / str(i), resume=state)

    def test_tiny_cpu_gemma_forward_backward_freeze_and_export(self):
        from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
        tc = Gemma4TextConfig(
            vocab_size=2048, hidden_size=128, hidden_size_per_layer_input=0, intermediate_size=192, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1,
            head_dim=32, global_head_dim=64, layer_types=["sliding_attention", "full_attention"],
            sliding_window=32, attention_k_eq_v=True, enable_moe_block=True, num_experts=8,
            top_k_experts=2, moe_intermediate_size=64, final_logit_softcapping=30.0,
        )
        cfg = Gemma4Config(text_config=tc, vision_config={
            "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 32,
        })
        torch.manual_seed(12)
        model = Gemma4ForConditionalGeneration(cfg).to(torch.bfloat16).requires_grad_(False).eval()
        tok = Mock()
        tok.encode.return_value = [2, 105, 973, 107]
        with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "empty_cache"):
            report = h._select_best_experts_impl(model, tok, torch.device("cpu"))["report"]
        self.assertTrue(report["eager"]["parity_ok"] and report["eager"]["bwd_ok"], report)
        model.set_experts_implementation("eager")
        before = h.compute_frozen_component_hashes(model)
        inp = torch.randint(10, 500, (1, 12))
        label = inp.clone()
        label[:, :6] = -100
        with torch.no_grad():
            base = model(input_ids=inp, use_cache=False).logits
        net, info = h.attach_gemma4_shared_lora(model, r=4, lora_alpha=8)
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        bias = h.BoundedFrameRouterBias(2, 8)
        hooks = h.RouterBiasHookManager(net, bias)
        self.addCleanup(hooks.remove)
        hooks.capture_z_base = True
        params = [p for p in net.parameters() if p.requires_grad] + [bias.u]
        net.train()
        ce = h.compute_softcapped_chunked_ce_loss(net, inp, label, chunk_size=4)
        mask = t.F.pad(label[:, 1:].ne(-100), (0, 1), value=False)
        reg, _ = hooks.compute_regularizer(action_mask=mask)
        (ce + reg).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))
        self.assertGreater(bias.u.grad.abs().max().item(), 0.)
        torch.optim.AdamW(params).step()
        self.assertEqual(hooks.summarize_stability(top_k=2)["n_layers_certified"], 2)
        self.assertEqual(before, h.compute_frozen_component_hashes(net))
        hooks.enabled = hooks.capture_z_base = False
        net.eval()
        with torch.no_grad(), net.disable_adapter():
            self.assertTrue(torch.equal(base, net(input_ids=inp, use_cache=False).logits))
        adapter, flat = self.tmp / "adapter", self.tmp / "flat"
        net.save_pretrained(str(adapter), safe_serialization=True, save_embedding_layers=False)
        h.save_router_bias_artifacts(bias, adapter)
        manifest = h.export_eureka_flat_binaries(adapter, flat, base_model_id="tiny-cpu")
        self.assertEqual(manifest["lora_param_count"], info["trainable_lora_params"])
        self.assertEqual(manifest["runtime_scale"], 2.)
        self.assertEqual(manifest["router_bias"]["bf16_bytes"], 32)
        self.assertEqual(t.digest(flat / manifest["g4la_file"]), manifest["g4la_sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
