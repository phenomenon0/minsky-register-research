// omega/c7_code_arena/c7_tx_exports.c
// Thin C11 shared-library ABI wrapper compiled directly against the unified
// Minsky-Omega v2 engine (<llb_minsky_omega.h>, feat/minsky-omega-v2-unified):
//   - Multi-file POSIX LlbWorldStm + LlbOmegaCoordinator / LlbOmegaTx durable 2PC
//   - Canonical 232 B OECP-2 code-verification witness frames (llb_pwit_build_232b_frame / decode)
//   - Authoritative C11 LlbEvidenceStore (Belnap/CvRDT + FIPS 180-4 SHA-256 CID)

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <llb_minsky_omega.h>

size_t llb_c7_sizeof_evidence_store(void) { return sizeof(LlbEvidenceStore); }
void   llb_c7_ev_init(LlbEvidenceStore* st) { llb_ev_store_init(st); }
uint32_t llb_c7_ev_n_atoms(const LlbEvidenceStore* st)  { return st ? st->n_atoms : 0u; }
uint32_t llb_c7_ev_n_claims(const LlbEvidenceStore* st) { return st ? st->n_claims : 0u; }

int llb_c7_ev_compute_cid(const LlbEvidenceStore* st, uint8_t out_cid32[32]) {
  if (!st || !out_cid32) return LLB_CONT_ERR_ARG;
  LlbCid cid;
  int rc = llb_compute_evidence_store_cid(st, &cid);
  if (rc != OECP2_OK) return LLB_CONT_ERR_ARG;
  memcpy(out_cid32, cid.bytes, 32u);
  return LLB_CONT_OK;
}

void llb_c7_cid_from_domain(const char* domain,
                            const uint8_t* payload,
                            size_t len,
                            uint8_t out_cid32[32]) {
  if (!out_cid32) return;
  LlbCid c;
  llb_cid_from_domain(domain, payload, len, &c);
  memcpy(out_cid32, c.bytes, 32u);
}

int llb_c7_ev_ingest_raw(LlbEvidenceStore* st,
                         uint64_t claim_id,
                         uint64_t witness_id,
                         uint64_t premise_mask,
                         uint64_t world_id,
                         uint32_t kind,
                         uint32_t weight_q16) {
  if (!st) return LLB_CONT_ERR_ARG;
  if (kind != (uint32_t)LLB_EV_CANDIDATE_SUPPORT &&
      kind != (uint32_t)LLB_EV_MATH_REFUTATION &&
      kind != (uint32_t)LLB_EV_EXEC_ERROR) {
    return LLB_CONT_ERR_ARG;
  }
  LlbEvidenceEvent ev;
  memset(&ev, 0, sizeof(ev));
  ev.claim_id     = claim_id;
  ev.witness_id   = witness_id;
  ev.premise_mask = premise_mask;
  ev.world_id     = world_id;
  ev.produced_at  = llb_ref_nil();
  ev.kind         = kind;
  ev.weight_q16   = weight_q16 ? weight_q16 : 65536u;
  return llb_ev_ingest(st, &ev);
}

// Build, decode-verify, and ingest a canonical 232 B OECP-2 code-test witness frame:
//   body[0..31]  = workspace_cid (SHA-256 of canonical patched multi-file tree)
//   body[32..33] = passed (uint16 LE)
//   body[34..35] = total  (uint16 LE)
//   body[36..39] = flags  (bit0=public_ok, bit1=c11, bit2=san_err, bit3=timeout, bit4=compile_err)
//   body[40..43] = wall_us (uint32 LE)
//   body[44..47] = returncode (int32 LE)
int llb_c7_build_and_ingest_code_witness_232b(LlbEvidenceStore* dst_store,
                                              const uint8_t problem_cid32[32],
                                              const uint8_t world_cid32[32],
                                              const uint8_t workspace_cid32[32],
                                              uint64_t request_id,
                                              uint64_t world_epoch,
                                              uint64_t witness_id,
                                              uint64_t premise_mask,
                                              uint16_t passed,
                                              uint16_t total,
                                              uint32_t flags,
                                              uint32_t wall_us,
                                              int32_t returncode,
                                              uint8_t out_wire232[232]) {
  if (!dst_store || !problem_cid32 || !world_cid32 || !workspace_cid32 || !out_wire232) {
    return LLB_PDAG_ERR_ARG;
  }
  if (witness_id >= 64ULL || total == 0u || passed > total) {
    return LLB_PDAG_ERR_ARG;
  }

  LlbCid gcid, wcid;
  uint8_t gbuf[68];
  memcpy(gbuf, problem_cid32, 32u);
  memcpy(gbuf + 32u, workspace_cid32, 32u);
  oecp2_put_u16_le(gbuf + 64u, total);
  oecp2_put_u16_le(gbuf + 66u, (uint16_t)(flags & 0xffffu));
  llb_cid_from_domain("oecp2.proof_goal.code_test.v1", gbuf, sizeof(gbuf), &gcid);
  memcpy(wcid.bytes, world_cid32, 32u);

  uint8_t body[LLB_PWIT_BODY_WIRE_BYTES];
  memset(body, 0, sizeof(body));
  memcpy(body, workspace_cid32, 32u);
  oecp2_put_u16_le(body + 32u, passed);
  oecp2_put_u16_le(body + 34u, total);
  oecp2_put_u32_le(body + 36u, flags);
  oecp2_put_u32_le(body + 40u, wall_us);
  oecp2_put_u32_le(body + 44u, (uint32_t)returncode);

  uint64_t claim_id = oecp2_get_u64_le(workspace_cid32);
  int is_full_pass = ((flags & 1u) != 0u && passed == total && returncode == 0);
  uint32_t checker_kind = is_full_pass ? (uint32_t)LLB_CHK_PATCH_BUILD_TEST
                                       : (uint32_t)LLB_CHK_COUNTEREXAMPLE_REFUTE;
  // OECP-2 232 B proof witness envelopes strictly carry VERIFIED_SUPPORT or MATH_REFUTATION;
  // exact failure taxonomy (sanitizer/timeout/compile error) is sealed inside body[36..39] flags.
  uint32_t ev_kind = is_full_pass ? (uint32_t)LLB_EV_VERIFIED_SUPPORT
                                  : (uint32_t)LLB_EV_MATH_REFUTATION;

  int rc = llb_pwit_build_232b_frame(&gcid, &wcid, checker_kind,
                                     request_id, world_epoch, claim_id, witness_id, premise_mask,
                                     ev_kind, 65536u, body, out_wire232);
  if (rc != LLB_PDAG_OK) return rc;

  // Fail-closed round-trip decode & cryptographic seal verification before store ingest!
  LlbProofWitnessEnvelope env;
  rc = llb_pwit_decode(out_wire232, LLB_PWIT_DEFAULT_WIRE_BYTES, &env);
  if (rc != LLB_PDAG_OK) return rc;
  if (!llb_cid_eq(&env.goal_cid, &gcid) || !llb_cid_eq(&env.world_cid, &wcid) ||
      env.hdr.epoch != world_epoch || env.hdr.request_id != request_id ||
      env.ev.claim_id != claim_id || env.ev.kind != ev_kind) {
    return LLB_PDAG_ERR_INTEGRITY;
  }

  int ev_rc = llb_ev_ingest(dst_store, &env.ev);
  if (ev_rc != LLB_CONT_OK) {
    return (ev_rc == LLB_CONT_ERR_CAPACITY) ? LLB_PDAG_ERR_CAPACITY : LLB_PDAG_ERR_BAD_EVENT;
  }
  return LLB_PDAG_OK;
}

// ============================================================================
// Multi-file Durable LlbOmegaCoordinator / LlbOmegaTx / WorldSTM 2PC ABI
// ============================================================================

LlbOmegaCoordinator* llb_c7_omega_coord_open(const char* base_dir,
                                             const char* meta_dir,
                                             uint32_t initial_pos,
                                             int32_t initial_next_token,
                                             uint64_t* out_epoch,
                                             uint8_t out_world_cid32[32],
                                             uint8_t out_commit_cid32[32]) {
  if (!base_dir || !meta_dir) return NULL;
  LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(*c));
  if (!c) return NULL;
  LlbOmegaCoordConfig cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.base_dir           = base_dir;
  cfg.meta_dir           = meta_dir;
  cfg.preferred_cow_mode = LLB_WSTM_COW_AUTO;
  cfg.backend            = LLB_TX_BACKEND_GEMMA_KV;
  cfg.initial_pos        = initial_pos;
  cfg.initial_next_token = initial_next_token;
  cfg.cont_capacity      = 64u;
  cfg.hogwild_n_workers  = 8u;
  cfg.kv_row_stride      = 16u;
  cfg.gdn_enabled        = 0;
  if (llb_omega_coord_open_or_init(c, &cfg) != LLB_TX_OK) {
    llb_omega_coord_close(c);
    free(c);
    return NULL;
  }
  if (out_epoch)        *out_epoch = c->auth.world_epoch;
  if (out_world_cid32)  memcpy(out_world_cid32,  c->auth.world_cid.bytes,  32u);
  if (out_commit_cid32) memcpy(out_commit_cid32, c->auth.commit_cid.bytes, 32u);
  return c;
}

void llb_c7_omega_coord_close(LlbOmegaCoordinator* c) {
  if (!c) return;
  llb_omega_coord_close(c);
  free(c);
}

uint32_t llb_c7_omega_coord_kv_len(const LlbOmegaCoordinator* c) {
  return c ? c->kv_len : 0u;
}

uint32_t llb_c7_omega_coord_branch_cap(const LlbOmegaCoordinator* c) {
#ifdef LLB_OMEGA_TX_DEFAULT_BRANCH_TOKENS
  return c ? c->branch_token_cap : (uint32_t)LLB_OMEGA_TX_DEFAULT_BRANCH_TOKENS;
#else
  (void)c;
  return (uint32_t)LLB_OMEGA_TX_MAX_TOKENS;
#endif
}

uint32_t llb_c7_omega_coord_history_cap(const LlbOmegaCoordinator* c) {
#ifdef LLB_OMEGA_TX_DEFAULT_HISTORY_TOKENS
  return c ? c->history_token_cap : (uint32_t)LLB_OMEGA_TX_DEFAULT_HISTORY_TOKENS;
#else
  (void)c;
  return (uint32_t)LLB_OMEGA_TX_MAX_TOKENS;
#endif
}

uint32_t llb_c7_omega_tx_max_tokens(void) {
  return (uint32_t)LLB_OMEGA_TX_MAX_TOKENS;
}

int llb_c7_omega_tx_err_deadline(void) {
  return LLB_TX_ERR_DEADLINE;
}

// Atomically commits an arbitrary multi-file workspace + witness_232b.bin + manifest.json
// through real LlbWorldStm + LlbOmegaTx 6-seal 2PC publication with optional monotonic deadline!
int llb_c7_omega_tx_commit_files_ex(LlbOmegaCoordinator* c,
                                    const uint8_t problem_cid32[32],
                                    uint32_t worker,
                                    uint32_t lane,
                                    uint64_t premise_mask,
                                    const int32_t* tok_ids,
                                    uint32_t n_toks,
                                    int32_t terminal_next_token,
                                    uint64_t rng_counter,
                                    uint32_t n_files,
                                    const char* const* file_paths,
                                    const uint8_t* const* file_datas,
                                    const size_t* file_lens,
                                    const uint8_t wire232[232],
                                    uint64_t expected_request_id,
                                    uint64_t deadline_mono_ns,
                                    uint64_t* out_next_epoch,
                                    uint8_t out_world_cid32[32],
                                    uint8_t out_commit_cid32[32],
                                    uint64_t* out_durable_bytes,
                                    uint64_t* out_publish_mono_ns,
                                    uint64_t* out_dir_fsync_mono_ns,
                                    uint32_t* out_committed_after_deadline) {
  if (!c || !problem_cid32 || !tok_ids || n_toks == 0u ||
      n_files == 0u || !file_paths || !file_datas || !file_lens || !wire232) {
    return LLB_TX_ERR_ARG;
  }
#ifdef LLB_OMEGA_TX_DEFAULT_BRANCH_TOKENS
  if (n_toks > c->branch_token_cap) return LLB_TX_ERR_CAPACITY;
  if (c->kv_len > c->history_token_cap || n_toks > c->history_token_cap - c->kv_len) {
    return LLB_TX_ERR_CAPACITY;
  }
#else
  uint32_t rem_cap = (c->kv_len < LLB_OMEGA_TX_MAX_TOKENS) ? (LLB_OMEGA_TX_MAX_TOKENS - c->kv_len) : 0u;
  if (n_toks > rem_cap) return LLB_TX_ERR_CAPACITY;
#endif

  // Fail-closed 232 B OECP-2 envelope integrity + request_id verification before 2PC!
  LlbProofWitnessEnvelope env;
  if (llb_pwit_decode(wire232, LLB_PWIT_DEFAULT_WIRE_BYTES, &env) != LLB_PDAG_OK) {
    return LLB_TX_ERR_EVIDENCE;
  }
  if (expected_request_id != 0ULL && env.hdr.request_id != expected_request_id) {
    return LLB_TX_ERR_EVIDENCE;
  }

  LlbOmegaBranchSpec bspec;
  memset(&bspec, 0, sizeof(bspec));
  bspec.worker           = worker;
  bspec.lane             = lane;
  bspec.reserved_tokens  = n_toks;
  bspec.premise_mask     = premise_mask;
  memcpy(bspec.problem_cid.bytes, problem_cid32, 32u);
  bspec.allocate_shm_gdn = 0u;

  TxHandle h;
  int rc = llb_omega_tx_begin(c, &bspec, &h);
  if (rc != LLB_TX_OK) return rc;

  for (uint32_t i = 0u; i < n_files; i++) {
    if (!file_paths[i] || (!file_datas[i] && file_lens[i] > 0u)) {
      (void)llb_omega_tx_abort(c, h);
      return LLB_TX_ERR_ARG;
    }
    rc = llb_omega_tx_write_file(c, h, file_paths[i], file_datas[i], file_lens[i], 0644u);
    if (rc != LLB_TX_OK) {
      (void)llb_omega_tx_abort(c, h);
      return rc;
    }
  }
  rc = llb_omega_tx_write_file(c, h, "witness_232b.bin", wire232, LLB_PWIT_DEFAULT_WIRE_BYTES, 0644u);
  if (rc != LLB_TX_OK) {
    (void)llb_omega_tx_abort(c, h);
    return rc;
  }

  for (uint32_t s = 0u; s < n_toks; s++) {
    int32_t tid = tok_ids[s];
    int32_t pred_next = (s + 1u < n_toks) ? tok_ids[s + 1u] : terminal_next_token;
    rc = llb_omega_tx_record_step_ex(c, h, tid, pred_next, NULL, 0u, rng_counter + s);
    if (rc != LLB_TX_OK) {
      (void)llb_omega_tx_abort(c, h);
      return rc;
    }
  }

  if ((rc = llb_omega_tx_freeze(c, h, n_toks)) != LLB_TX_OK ||
      (rc = llb_omega_tx_prepare(c, h)) != LLB_TX_OK) {
    (void)llb_omega_tx_abort(c, h);
    return rc;
  }

  LlbOmegaReceipt receipt;
  rc = llb_omega_tx_publish_with_deadline(c, h, deadline_mono_ns, &receipt);
  if (out_publish_mono_ns)          *out_publish_mono_ns          = receipt.publish_mono_ns;
  if (out_dir_fsync_mono_ns)        *out_dir_fsync_mono_ns        = receipt.dir_fsync_mono_ns;
  if (out_committed_after_deadline) *out_committed_after_deadline = receipt.committed_after_deadline;
  if (rc != LLB_TX_OK) return rc;

  if (out_next_epoch)    *out_next_epoch    = receipt.authority.world_epoch;
  if (out_world_cid32)   memcpy(out_world_cid32,  receipt.authority.world_cid.bytes,  32u);
  if (out_commit_cid32)  memcpy(out_commit_cid32, receipt.authority.commit_cid.bytes, 32u);
  if (out_durable_bytes) *out_durable_bytes = receipt.durable_recovery_bytes;
  return LLB_TX_OK;
}

int llb_c7_omega_tx_commit_files(LlbOmegaCoordinator* c,
                                 const uint8_t problem_cid32[32],
                                 uint32_t worker,
                                 uint32_t lane,
                                 uint64_t premise_mask,
                                 const int32_t* tok_ids,
                                 uint32_t n_toks,
                                 int32_t terminal_next_token,
                                 uint64_t rng_counter,
                                 uint32_t n_files,
                                 const char* const* file_paths,
                                 const uint8_t* const* file_datas,
                                 const size_t* file_lens,
                                 const uint8_t wire232[232],
                                 uint64_t expected_request_id,
                                 uint64_t* out_next_epoch,
                                 uint8_t out_world_cid32[32],
                                 uint8_t out_commit_cid32[32],
                                 uint64_t* out_durable_bytes) {
  return llb_c7_omega_tx_commit_files_ex(
      c, problem_cid32, worker, lane, premise_mask, tok_ids, n_toks,
      terminal_next_token, rng_counter, n_files, file_paths, file_datas, file_lens,
      wire232, expected_request_id, 0ULL, out_next_epoch, out_world_cid32,
      out_commit_cid32, out_durable_bytes, NULL, NULL, NULL);
}
