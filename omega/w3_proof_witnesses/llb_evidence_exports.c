// omega/w3_proof_witnesses/llb_evidence_exports.c
// Thin C11 shared-library ABI wrapper around the single master Minsky-Omega
// umbrella header (<llb_minsky_omega.h>, 14 core headers):
//   - LlbEvidenceStore + master llb_compute_evidence_store_cid()
//   - LlbProofDag + 232 B OECP-2 Proof Witness verifiers (incl. LLB_CHK_NETWORK_{CORRECT,COUNTEREXAMPLE})
//   - LlbOmegaCoordinator / LlbOmegaTx / WorldSTM zero-pointer durable 2PC publication
//
// Astra Round 2 §4.1/§4.3 C-side authority invariants:
//   1. Single header authority: #include <llb_minsky_omega.h> from master host/.
//   2. Raw unverified ingestion rejects LLB_EV_VERIFIED_SUPPORT (2) in C11.
//   3. Checked witness ingestion verifies problem_cid, goal_cid, world_cid,
//      world_epoch, checker_cid, AND expected request_id (when nonzero) in C11.
//   4. Winning C6-ARENA incumbents publish through real durable LlbOmegaTx 2PC!

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <llb_minsky_omega.h>

size_t llb_c11_sizeof_evidence_store(void) { return sizeof(LlbEvidenceStore); }
size_t llb_c11_sizeof_claim_cell(void)     { return sizeof(LlbClaimCell); }
size_t llb_c11_sizeof_proof_dag(void)      { return sizeof(LlbProofDag); }
void   llb_c11_ev_init(LlbEvidenceStore* st) { llb_ev_store_init(st); }

// Strictly unverified raw event ingestion: C11 allowlist rejects LLB_EV_VERIFIED_SUPPORT (2)!
int llb_c11_ev_ingest_fields(LlbEvidenceStore* st,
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

int llb_c11_ev_record_nogood(LlbEvidenceStore* st, uint64_t premise_mask) {
  return llb_ev_record_nogood(st, premise_mask);
}

int llb_c11_ev_premises_valid(const LlbEvidenceStore* st, uint64_t premise_mask) {
  return llb_ev_premises_valid(st, premise_mask);
}

int llb_c11_ev_merge(LlbEvidenceStore* dst, const LlbEvidenceStore* src) {
  return llb_ev_merge(dst, src);
}

int llb_c11_ev_merge_batch(LlbEvidenceStore* dst,
                           const LlbEvidenceStore* const* srcs,
                           uint32_t n_srcs) {
  return llb_ev_merge_batch(dst, srcs, n_srcs);
}

int llb_c11_ev_claim_state(const LlbEvidenceStore* st, uint64_t claim_id) {
  return (int)llb_ev_claim_state(st, claim_id);
}

int llb_c11_ev_get_claim_cell(const LlbEvidenceStore* st,
                              uint64_t claim_id,
                              LlbClaimCell* out_cell) {
  if (!st || !out_cell) return 0;
  const LlbClaimCell* c = llb_ev_find_claim(st, claim_id);
  if (!c) {
    memset(out_cell, 0, sizeof(*out_cell));
    return 0;
  }
  *out_cell = *c;
  return 1;
}

int llb_c11_ev_select_winner(const LlbEvidenceStore* st,
                             uint64_t incumbent_claim_id,
                             int has_incumbent,
                             uint64_t* out_claim_id) {
  return llb_ev_select_winner(st, incumbent_claim_id, has_incumbent, out_claim_id);
}

uint32_t llb_c11_ev_n_atoms(const LlbEvidenceStore* st)   { return st ? st->n_atoms   : 0u; }
uint32_t llb_c11_ev_n_claims(const LlbEvidenceStore* st)  { return st ? st->n_claims  : 0u; }
uint32_t llb_c11_ev_n_nogoods(const LlbEvidenceStore* st) { return st ? st->n_nogoods : 0u; }

// Delegates strictly to master host/llb_oecp2.h llb_compute_evidence_store_cid()!
int llb_c11_ev_compute_cid(const LlbEvidenceStore* st, uint8_t out_cid32[32]) {
  if (!st || !out_cid32) return LLB_CONT_ERR_ARG;
  LlbCid cid;
  int rc = llb_compute_evidence_store_cid(st, &cid);
  if (rc != OECP2_OK) return LLB_CONT_ERR_ARG;
  memcpy(out_cid32, cid.bytes, 32u);
  return LLB_CONT_OK;
}

void llb_c11_cid_from_domain(const char* domain,
                             const uint8_t* payload,
                             size_t len,
                             uint8_t out_cid32[32]) {
  if (!out_cid32) return;
  LlbCid c;
  llb_cid_from_domain(domain, payload, len, &c);
  memcpy(out_cid32, c.bytes, 32u);
}

int llb_c11_build_recurrence_witness_232b(const LlbRecurrenceGoalSpec* spec,
                                          const uint8_t world_cid32[32],
                                          uint64_t request_id,
                                          uint64_t world_epoch,
                                          uint64_t claim_id,
                                          uint64_t witness_id,
                                          uint64_t premise_mask,
                                          const int64_t x6[6],
                                          uint8_t out_wire232[232]) {
  if (!spec || !world_cid32 || !x6 || !out_wire232) return LLB_PDAG_ERR_ARG;
  LlbCid gcid, wcid;
  llb_recurrence_goal_compute_cid(spec, &gcid);
  memcpy(wcid.bytes, world_cid32, 32u);
  uint8_t body[LLB_PWIT_BODY_WIRE_BYTES];
  llb_recurrence_pack_witness_body(x6, body);
  return llb_pwit_build_232b_frame(&gcid, &wcid, (uint32_t)LLB_CHK_RECURRENCE_CERT,
                                   request_id, world_epoch, claim_id, witness_id, premise_mask,
                                   (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, body, out_wire232);
}

int llb_c11_verify_and_ingest_recurrence_232b(LlbEvidenceStore* dst_store,
                                              const uint8_t store_problem_cid32[32],
                                              const LlbRecurrenceGoalSpec* spec,
                                              const uint8_t expected_world_cid32[32],
                                              uint64_t expected_world_epoch,
                                              const uint8_t* wire,
                                              size_t wire_len) {
  if (!dst_store || !store_problem_cid32 || !spec || !expected_world_cid32 || !wire) {
    return LLB_PDAG_ERR_ARG;
  }
  if (memcmp(spec->problem_cid.bytes, store_problem_cid32, 32u) != 0) {
    return LLB_PDAG_ERR_PROBLEM_CID;
  }
  LlbProofWitnessEnvelope env;
  int rc = llb_pwit_decode(wire, wire_len, &env);
  if (rc != LLB_PDAG_OK) return rc;

  LlbCid exp_gcid, exp_wcid, exp_ccid;
  llb_recurrence_goal_compute_cid(spec, &exp_gcid);
  memcpy(exp_wcid.bytes, expected_world_cid32, 32u);
  llb_checker_compute_cid((uint32_t)LLB_CHK_RECURRENCE_CERT, 1u, &exp_ccid);

  if (!llb_cid_eq(&exp_gcid, &env.goal_cid)) return LLB_PDAG_ERR_GOAL_CID;
  if (!llb_cid_eq(&exp_wcid, &env.world_cid) ||
      env.hdr.epoch != expected_world_epoch ||
      env.ev.world_id != expected_world_epoch) {
    return LLB_PDAG_ERR_WORLD_CID;
  }
  if (!llb_cid_eq(&exp_ccid, &env.checker_cid)) return LLB_PDAG_ERR_CHECKER_CID;

  int chk_rc = llb_check_recurrence_cert(spec, env.ev.claim_id, env.ev.kind,
                                         env.witness_payload, env.payload_len);
  if (chk_rc != (int)LLB_CHK_OK) {
    return (chk_rc == (int)LLB_CHK_ERR_OVERFLOW) ? LLB_PDAG_ERR_OVERFLOW
                                                 : LLB_PDAG_ERR_CHECK_FAILED;
  }
  int ev_rc = llb_ev_ingest(dst_store, &env.ev);
  if (ev_rc != LLB_CONT_OK) {
    return (ev_rc == LLB_CONT_ERR_CAPACITY) ? LLB_PDAG_ERR_CAPACITY : LLB_PDAG_ERR_BAD_EVENT;
  }
  return LLB_PDAG_OK;
}

int llb_c11_build_network_witness_232b(const LlbNetworkGoalSpec* spec,
                                       uint32_t checker_kind,
                                       const uint8_t world_cid32[32],
                                       uint64_t request_id,
                                       uint64_t world_epoch,
                                       uint64_t witness_id,
                                       uint64_t premise_mask,
                                       uint16_t input_mask,
                                       uint16_t expected_mask,
                                       uint16_t observed_mask,
                                       uint8_t out_wire232[232]) {
  if (!spec || !world_cid32 || !out_wire232) return LLB_PDAG_ERR_ARG;
  if (checker_kind != (uint32_t)LLB_CHK_NETWORK_CORRECT &&
      checker_kind != (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE) {
    return LLB_PDAG_ERR_CHECKER_CID;
  }
  LlbCid gcid, wcid, cand_cid;
  if (llb_network_candidate_compute_cid(spec->width, spec->comps_ij, spec->n_comps, &cand_cid) != LLB_PDAG_OK) {
    return LLB_PDAG_ERR_ARG;
  }
  llb_network_goal_compute_cid(spec, &gcid);
  memcpy(wcid.bytes, world_cid32, 32u);
  uint16_t dep = llb_network_depth_c11(spec->width, spec->comps_ij, spec->n_comps);
  uint32_t flags = (spec->family_id << 8) | (uint32_t)spec->width;
  uint8_t body[LLB_PWIT_BODY_WIRE_BYTES];
  llb_network_pack_witness_body(&cand_cid, input_mask, expected_mask, observed_mask,
                                spec->req_rank_mask, spec->n_comps, dep, flags, body);
  uint64_t claim_id = oecp2_get_u64_le(cand_cid.bytes);
  uint32_t ev_kind = (checker_kind == (uint32_t)LLB_CHK_NETWORK_CORRECT)
                       ? (uint32_t)LLB_EV_VERIFIED_SUPPORT
                       : (uint32_t)LLB_EV_MATH_REFUTATION;
  return llb_pwit_build_232b_frame(&gcid, &wcid, checker_kind,
                                   request_id, world_epoch, claim_id, witness_id, premise_mask,
                                   ev_kind, 65536u, body, out_wire232);
}

// Verifies 232 B network witness against (problem_cid, spec, checker_kind, world_cid,
// world_epoch, AND expected_request_id when nonzero) BEFORE atomic C11 store ingestion.
int llb_c11_verify_and_ingest_network_232b(LlbEvidenceStore* dst_store,
                                           const uint8_t store_problem_cid32[32],
                                           const LlbNetworkGoalSpec* spec,
                                           uint32_t checker_kind,
                                           const uint8_t expected_world_cid32[32],
                                           uint64_t expected_world_epoch,
                                           uint64_t expected_request_id,
                                           const uint8_t* wire,
                                           size_t wire_len) {
  if (!dst_store || !store_problem_cid32 || !spec || !expected_world_cid32 || !wire) {
    return LLB_PDAG_ERR_ARG;
  }
  if (memcmp(spec->problem_cid.bytes, store_problem_cid32, 32u) != 0) {
    return LLB_PDAG_ERR_PROBLEM_CID;
  }
  LlbProofWitnessEnvelope env;
  int rc = llb_pwit_decode(wire, wire_len, &env);
  if (rc != LLB_PDAG_OK) return rc;
  if (expected_request_id != 0ULL && env.hdr.request_id != expected_request_id) {
    return LLB_PDAG_ERR_CHECK_FAILED;
  }

  LlbCid exp_gcid, exp_wcid, exp_ccid;
  llb_network_goal_compute_cid(spec, &exp_gcid);
  memcpy(exp_wcid.bytes, expected_world_cid32, 32u);
  llb_checker_compute_cid(checker_kind, 1u, &exp_ccid);

  if (!llb_cid_eq(&exp_gcid, &env.goal_cid)) return LLB_PDAG_ERR_GOAL_CID;
  if (!llb_cid_eq(&exp_wcid, &env.world_cid) ||
      env.hdr.epoch != expected_world_epoch ||
      env.ev.world_id != expected_world_epoch) {
    return LLB_PDAG_ERR_WORLD_CID;
  }
  if (!llb_cid_eq(&exp_ccid, &env.checker_cid)) return LLB_PDAG_ERR_CHECKER_CID;

  int chk_rc = llb_check_network_witness(spec, checker_kind, env.ev.claim_id, env.ev.kind,
                                         env.witness_payload, env.payload_len);
  if (chk_rc != (int)LLB_CHK_OK) return LLB_PDAG_ERR_CHECK_FAILED;

  int ev_rc = llb_ev_ingest(dst_store, &env.ev);
  if (ev_rc != LLB_CONT_OK) {
    return (ev_rc == LLB_CONT_ERR_CAPACITY) ? LLB_PDAG_ERR_CAPACITY : LLB_PDAG_ERR_BAD_EVENT;
  }
  return LLB_PDAG_OK;
}

// ============================================================================
// Durable LlbOmegaCoordinator / LlbOmegaTx / WorldSTM ABI for C6-ARENA Arm 2
// ============================================================================

LlbOmegaCoordinator* llb_c11_omega_coord_open(const char* base_dir,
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

void llb_c11_omega_coord_close(LlbOmegaCoordinator* c) {
  if (!c) return;
  llb_omega_coord_close(c);
  free(c);
}

uint32_t llb_c11_omega_coord_kv_len(const LlbOmegaCoordinator* c) {
  return c ? c->kv_len : 0u;
}

uint32_t llb_c11_omega_tx_max_tokens(void) {
  return (uint32_t)LLB_OMEGA_TX_MAX_TOKENS;
}

// Executes a complete durable single-winner 2PC transaction (begin -> write WorldSTM files ->
// record real accepted tokens + boundary next_token via llb_omega_tx_record_step_ex ->
// coordinator-derived checked witness admission -> freeze -> prepare -> zero-pointer publish)!
int llb_c11_omega_tx_commit_network(LlbOmegaCoordinator* c,
                                    const LlbNetworkGoalSpec* spec,
                                    uint32_t worker,
                                    uint32_t lane,
                                    uint64_t premise_mask,
                                    const int32_t* tok_ids,
                                    uint32_t n_toks,
                                    int32_t terminal_next_token,
                                    uint64_t rng_counter,
                                    const char* net_hex,
                                    const char* c11_src,
                                    const char* manifest_json,
                                    const uint8_t wire232[232],
                                    uint64_t expected_request_id,
                                    uint64_t* out_next_epoch,
                                    uint8_t out_world_cid32[32],
                                    uint8_t out_commit_cid32[32],
                                    uint64_t* out_durable_bytes) {
  if (!c || !spec || !tok_ids || n_toks == 0u || !net_hex || !c11_src || !manifest_json || !wire232) {
    return LLB_TX_ERR_ARG;
  }
  uint32_t rem_cap = (c->kv_len < LLB_OMEGA_TX_MAX_TOKENS) ? (LLB_OMEGA_TX_MAX_TOKENS - c->kv_len) : 0u;
  if (n_toks > rem_cap) return LLB_TX_ERR_CAPACITY;

  // Validate expected_request_id on wire frame before entering coordinator-owned 2PC
  LlbProofWitnessEnvelope env;
  if (llb_pwit_decode(wire232, LLB_PWIT_DEFAULT_WIRE_BYTES, &env) != LLB_PDAG_OK) return LLB_TX_ERR_EVIDENCE;
  if (expected_request_id != 0ULL && env.hdr.request_id != expected_request_id) return LLB_TX_ERR_EVIDENCE;

  // Register network goal inside coordinator-owned ProofDag (coordinator derives ALL witness bindings!)
  LlbCid goal_cid;
  int rc = llb_omega_coord_register_network_goal(c, spec, LLB_CHK_NETWORK_CORRECT, &goal_cid);
  if (rc != LLB_TX_OK) return rc;

  LlbOmegaBranchSpec bspec;
  memset(&bspec, 0, sizeof(bspec));
  bspec.worker           = worker;
  bspec.lane             = lane;
  bspec.reserved_tokens  = n_toks;
  bspec.premise_mask     = premise_mask;
  bspec.problem_cid      = goal_cid;
  bspec.allocate_shm_gdn = 0u;

  TxHandle h;
  rc = llb_omega_tx_begin(c, &bspec, &h);
  if (rc != LLB_TX_OK) return rc;

  if ((rc = llb_omega_tx_write_file(c, h, "incumbent.hex", net_hex, strlen(net_hex), 0644u)) != LLB_TX_OK ||
      (rc = llb_omega_tx_write_file(c, h, "incumbent.c", c11_src, strlen(c11_src), 0644u)) != LLB_TX_OK ||
      (rc = llb_omega_tx_write_file(c, h, "manifest.json", manifest_json, strlen(manifest_json), 0644u)) != LLB_TX_OK) {
    (void)llb_omega_tx_abort(c, h);
    return rc;
  }

  for (uint32_t s = 0u; s < n_toks; s++) {
    int32_t tid = tok_ids[s];
    int32_t pred_next = (s + 1u < n_toks) ? tok_ids[s + 1u] : terminal_next_token;
    rc = llb_omega_tx_record_step_ex(c, h, tid, pred_next, NULL, 0u, rng_counter + s);
    if (rc != LLB_TX_OK) { (void)llb_omega_tx_abort(c, h); return rc; }
  }

  // Coordinator-derived checked witness admission (derives goal/world/checker/epoch & runs C11 checker!)
  rc = llb_omega_tx_stage_witness(c, h, wire232);
  if (rc != LLB_TX_OK) { (void)llb_omega_tx_abort(c, h); return rc; }

  if ((rc = llb_omega_tx_freeze(c, h, n_toks)) != LLB_TX_OK ||
      (rc = llb_omega_tx_prepare(c, h)) != LLB_TX_OK) {
    (void)llb_omega_tx_abort(c, h);
    return rc;
  }

  LlbOmegaReceipt receipt;
  rc = llb_omega_tx_publish(c, h, &receipt);
  if (rc != LLB_TX_OK) return rc;

  if (out_next_epoch)    *out_next_epoch    = receipt.authority.world_epoch;
  if (out_world_cid32)   memcpy(out_world_cid32,  receipt.authority.world_cid.bytes,  32u);
  if (out_commit_cid32)  memcpy(out_commit_cid32, receipt.authority.commit_cid.bytes, 32u);
  if (out_durable_bytes) *out_durable_bytes = receipt.durable_recovery_bytes;
  return LLB_TX_OK;
}
