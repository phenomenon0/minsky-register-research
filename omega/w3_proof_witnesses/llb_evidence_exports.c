// omega/w3_proof_witnesses/llb_evidence_exports.c
// Thin C11 shared-library ABI wrapper around v2 LlbEvidenceStore (llb_continuation.h @ 539f93f)
// and LlbProofDag / 232 B OECP-2 Proof Witness verifiers (llb_proof_dag.h).
// Compiled into /tmp/minsky-omega-build/w3-proof-witnesses/libllb_evidence.so so Python cognition
// delegates 100% of Belnap/CvRDT/DDB state & witness verification to the single C11 authority.
//
// Astra Round 3A §5.3 C-side authority invariants:
//   1. Raw unverified ingestion (`llb_c11_ev_ingest_fields`) enforces an explicit C-side allowlist
//      {CANDIDATE_SUPPORT, MATH_REFUTATION, EXEC_ERROR}, rejecting LLB_EV_VERIFIED_SUPPORT (2) and
//      any out-of-range kind directly in C11.
//   2. Checked witness ingestion (`llb_c11_verify_and_ingest_recurrence_232b`) enforces
//      `memcmp(spec->problem_cid.bytes, store_problem_cid32, 32) == 0` directly in C11 BEFORE
//      computing `goal_cid` and running `llb_check_recurrence_cert`, blocking cross-problem replay.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "llb_proof_dag.h"

size_t llb_c11_sizeof_evidence_store(void) {
  return sizeof(LlbEvidenceStore);
}

size_t llb_c11_sizeof_claim_cell(void) {
  return sizeof(LlbClaimCell);
}

size_t llb_c11_sizeof_proof_dag(void) {
  return sizeof(LlbProofDag);
}

void llb_c11_ev_init(LlbEvidenceStore* st) {
  llb_ev_store_init(st);
}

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

uint32_t llb_c11_ev_n_atoms(const LlbEvidenceStore* st) {
  return st ? st->n_atoms : 0u;
}

uint32_t llb_c11_ev_n_claims(const LlbEvidenceStore* st) {
  return st ? st->n_claims : 0u;
}

uint32_t llb_c11_ev_n_nogoods(const LlbEvidenceStore* st) {
  return st ? st->n_nogoods : 0u;
}

// Canonical domain-separated SHA-256 CID of normal-form LlbEvidenceStore (fail-closed return code)
int llb_c11_ev_compute_cid(const LlbEvidenceStore* st, uint8_t out_cid32[32]) {
  if (!st || !out_cid32) return LLB_CONT_ERR_ARG;
  memset(out_cid32, 0, 32u);

  size_t len = 8u + (size_t)st->n_nogoods * 8u + (size_t)st->n_atoms * 48u;
  uint8_t* buf = (uint8_t*)malloc(len);
  if (!buf) return LLB_CONT_ERR_OOM;

  oecp2_put_u32_le(buf + 0u, st->n_nogoods);
  oecp2_put_u32_le(buf + 4u, st->n_atoms);
  size_t off = 8u;
  for (uint32_t i = 0u; i < st->n_nogoods; i++) {
    oecp2_put_u64_le(buf + off, st->nogoods[i]);
    off += 8u;
  }
  for (uint32_t i = 0u; i < st->n_atoms; i++) {
    const LlbEvidenceEvent* a = &st->atoms[i];
    oecp2_put_u64_le(buf + off + 0u,  a->claim_id);
    oecp2_put_u64_le(buf + off + 8u,  a->witness_id);
    oecp2_put_u64_le(buf + off + 16u, a->premise_mask);
    oecp2_put_u64_le(buf + off + 24u, a->world_id);
    oecp2_put_u32_le(buf + off + 32u, a->produced_at.slot);
    oecp2_put_u32_le(buf + off + 36u, a->produced_at.generation);
    oecp2_put_u32_le(buf + off + 40u, a->kind);
    oecp2_put_u32_le(buf + off + 44u, a->weight_q16);
    off += 48u;
  }
  LlbCid cid;
  llb_cid_from_domain("oecp2.evidence_store.v1", buf, len, &cid);
  memcpy(out_cid32, cid.bytes, 32u);
  free(buf);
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

// Build & verify 232 B recurrence certificate witness envelopes directly from Python via C11!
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

// Verifies a 232 B recurrence witness envelope against (store_problem_cid32, spec,
// expected_world_cid32, expected_world_epoch) using C11 Check(...) == LLB_CHK_OK BEFORE
// atomically ingesting VERIFIED_SUPPORT into `dst_store`.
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
  // C-side problem partition check: goal specification MUST belong to dst_store's problem_cid!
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

// Build 232 B comparator-network correctness (4u) or counterexample (5u) witness frame in C11!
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

// Verify 232 B comparator-network witness directly in C11 (bit-parallel Knuth 0-1 for 4u,
// single-input counterexample check for 5u) BEFORE atomically ingesting into `dst_store`.
int llb_c11_verify_and_ingest_network_232b(LlbEvidenceStore* dst_store,
                                           const uint8_t store_problem_cid32[32],
                                           const LlbNetworkGoalSpec* spec,
                                           uint32_t checker_kind,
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
