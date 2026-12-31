/*
 * Standalone C11 verification suite for C6-ARENA 232 B OECP-2 Network Witnesses:
 *   - LLB_CHK_NETWORK_CORRECT        (4u -> LLB_EV_VERIFIED_SUPPORT)
 *   - LLB_CHK_NETWORK_COUNTEREXAMPLE (5u -> LLB_EV_MATH_REFUTATION)
 *
 * Tests:
 *   1. Valid odd-even transposition networks across n=8..12 discharge goals in LlbProofDag.
 *   2. Exhaustive 1,856 / 1,856 single-bit wire tamper rejection on a 232 B network frame.
 *   3. Broken network rejected by LLB_CHK_NETWORK_CORRECT, accepted by LLB_CHK_NETWORK_COUNTEREXAMPLE.
 *   4. Forged counterexample (wrong observed_mask / non-failing input_mask) rejected fail-closed.
 *   5. Cross-problem replay (different problem_cid) rejected fail-closed.
 */

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llb_proof_dag.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
  if (cond) { g_pass++; } else { fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } \
} while (0)

static uint16_t build_odd_even(uint16_t n, uint8_t comps_ij[LLB_NET_MAX_COMPS * 2u]) {
  uint16_t cnt = 0u;
  for (uint16_t p = 0u; p < n; p++) {
    for (uint16_t i = (uint16_t)(p & 1u); (uint16_t)(i + 1u) < n; i = (uint16_t)(i + 2u)) {
      comps_ij[(size_t)cnt * 2u]      = (uint8_t)i;
      comps_ij[(size_t)cnt * 2u + 1u] = (uint8_t)(i + 1u);
      cnt++;
    }
  }
  return cnt;
}

int main(void) {
  LlbCid world_cid;
  llb_world_compute_cid("c6_arena_world_e1", 17u, &world_cid);

  /* 1. Test widths n = 8..12 valid sorting networks via LlbProofDag */
  for (uint16_t n = 8u; n <= 12u; n++) {
    LlbProofDag* dag = (LlbProofDag*)calloc(1u, sizeof(*dag));
    if (!dag) abort();
    llb_pdag_init(dag);

    LlbNetworkGoalSpec spec;
    memset(&spec, 0, sizeof(spec));
    char tag[32];
    int tlen = snprintf(tag, sizeof(tag), "sort_n%u", (unsigned)n);
    llb_cid_from_domain("c6_arena.problem", tag, (size_t)tlen, &spec.problem_cid);
    spec.width         = n;
    spec.req_rank_mask = (uint16_t)((1u << n) - 1u);
    spec.target_comps  = (uint16_t)((n * (n - 1u)) / 2u);
    spec.max_comps     = 96u;
    spec.family_id     = 1u;
    spec.n_comps       = build_odd_even(n, spec.comps_ij);

    LlbCid gcid, ccid, cand_cid;
    llb_network_goal_compute_cid(&spec, &gcid);
    llb_checker_compute_cid((uint32_t)LLB_CHK_NETWORK_CORRECT, 1u, &ccid);
    CHECK(llb_network_candidate_compute_cid(n, spec.comps_ij, spec.n_comps, &cand_cid) == LLB_PDAG_OK,
          "candidate cid compute");

    LlbProofGoal* g = &dag->goals[0];
    dag->n_goals = 1u;
    g->goal_id           = 0u;
    g->goal_cid          = gcid;
    g->world_cid         = world_cid;
    g->checker_cid       = ccid;
    g->expected_world_id = 1ULL;
    g->checker_kind      = (uint32_t)LLB_CHK_NETWORK_CORRECT;
    g->status            = (uint32_t)LLB_GOAL_OPEN;
    g->dep_head          = UINT32_MAX;
    g->net_spec          = spec;
    llb_ev_store_init(&g->evidence);

    uint16_t dep = llb_network_depth_c11(n, spec.comps_ij, spec.n_comps);
    uint8_t body[LLB_PWIT_BODY_WIRE_BYTES];
    llb_network_pack_witness_body(&cand_cid, 0u, 0u, 0u, spec.req_rank_mask,
                                  spec.n_comps, dep, (spec.family_id << 8) | (uint32_t)n, body);
    uint8_t wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
    uint64_t claim_id = oecp2_get_u64_le(cand_cid.bytes);
    CHECK(llb_pwit_build_232b_frame(&gcid, &world_cid, (uint32_t)LLB_CHK_NETWORK_CORRECT,
                                    100ULL + n, 1ULL, claim_id, 1ULL, 0ULL,
                                    (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, body, wire) == LLB_PDAG_OK,
          "build 232B correct frame");

    /* Exhaustive 1,856-bit tamper sweep on n = 8 frame BEFORE valid ingestion */
    if (n == 8u) {
      int tampered_rej = 0;
      for (size_t byte_i = 0u; byte_i < LLB_PWIT_DEFAULT_WIRE_BYTES; byte_i++) {
        for (unsigned bit_i = 0u; bit_i < 8u; bit_i++) {
          uint8_t bad[LLB_PWIT_DEFAULT_WIRE_BYTES];
          memcpy(bad, wire, sizeof(bad));
          bad[byte_i] ^= (uint8_t)(1u << bit_i);
          if (llb_pwit_verify_and_ingest(dag, 0u, bad, sizeof(bad), NULL) != LLB_PDAG_OK) {
            tampered_rej++;
          }
        }
      }
      CHECK(tampered_rej == 1856, "1856/1856 1-bit wire tampers rejected on 232B network frame");
      CHECK(g->status == (uint32_t)LLB_GOAL_OPEN, "goal still open after 1856 tampered frames");
    }

    uint32_t out_gid = UINT32_MAX;
    CHECK(llb_pwit_verify_and_ingest(dag, 0u, wire, sizeof(wire), &out_gid) == LLB_PDAG_OK,
          "valid 232B network witness ingested");
    CHECK(g->status == (uint32_t)LLB_GOAL_DISCHARGED && g->discharged_claim == claim_id,
          "goal discharged with exact claim_id");

    /* Cross-problem replay: mutate problem_cid -> goal_cid mismatch rejected! */
    spec.problem_cid.bytes[0] ^= 0xffu;
    llb_network_goal_compute_cid(&spec, &g->goal_cid);
    CHECK(llb_pwit_verify_and_ingest(dag, 0u, wire, sizeof(wire), NULL) == LLB_PDAG_ERR_GOAL_CID,
          "cross-problem replay rejected");

    free(dag);
  }

  /* 2. Broken network: rejected by CORRECT (4u), accepted by COUNTEREXAMPLE (5u), forged rejected! */
  {
    LlbProofDag* dag = (LlbProofDag*)calloc(1u, sizeof(*dag));
    if (!dag) abort();
    llb_pdag_init(dag);

    LlbNetworkGoalSpec spec;
    memset(&spec, 0, sizeof(spec));
    llb_cid_from_domain("c6_arena.problem", "broken_n8", 9u, &spec.problem_cid);
    spec.width         = 8u;
    spec.req_rank_mask = 0x00ffu;
    spec.target_comps  = 23u;
    spec.max_comps     = 96u;
    spec.family_id     = 1u;
    spec.n_comps       = (uint16_t)(build_odd_even(8u, spec.comps_ij) - 1u); /* drop last comp! */

    uint16_t dep = llb_network_depth_c11(8u, spec.comps_ij, spec.n_comps);
    LlbCid gcid, cc_ok, cc_cex, cand_cid;
    llb_network_goal_compute_cid(&spec, &gcid);
    llb_checker_compute_cid((uint32_t)LLB_CHK_NETWORK_CORRECT, 1u, &cc_ok);
    llb_checker_compute_cid((uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE, 1u, &cc_cex);
    CHECK(llb_network_candidate_compute_cid(8u, spec.comps_ij, spec.n_comps, &cand_cid) == LLB_PDAG_OK,
          "broken candidate cid");
    uint64_t claim_id = oecp2_get_u64_le(cand_cid.bytes);

    /* Find true failing binary input */
    uint16_t fail_m = 0u, exp_m = 0u, obs_m = 0u;
    int found_fail = 0;
    for (uint16_t m = 0u; m < 256u; m++) {
      llb_network_eval_single_c11(8u, 0x00ffu, spec.comps_ij, spec.n_comps, m, &exp_m, &obs_m);
      if (exp_m != obs_m) { fail_m = m; found_fail = 1; break; }
    }
    CHECK(found_fail == 1, "found true counterexample on broken n=8 net");

    /* Goal 0: CORRECT must REJECT broken network */
    dag->n_goals = 2u;
    LlbProofGoal* g0 = &dag->goals[0];
    g0->goal_id = 0u; g0->goal_cid = gcid; g0->world_cid = world_cid; g0->checker_cid = cc_ok;
    g0->expected_world_id = 1ULL; g0->checker_kind = (uint32_t)LLB_CHK_NETWORK_CORRECT;
    g0->dep_head = UINT32_MAX; g0->net_spec = spec; llb_ev_store_init(&g0->evidence);

    uint8_t body[LLB_PWIT_BODY_WIRE_BYTES], wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_network_pack_witness_body(&cand_cid, 0u, 0u, 0u, 0x00ffu, spec.n_comps, dep, (1u << 8) | 8u, body);
    CHECK(llb_pwit_build_232b_frame(&gcid, &world_cid, (uint32_t)LLB_CHK_NETWORK_CORRECT,
                                    200ULL, 1ULL, claim_id, 1ULL, 0ULL,
                                    (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, body, wire) == LLB_PDAG_OK,
          "build broken-as-correct frame");
    CHECK(llb_pwit_verify_and_ingest(dag, 0u, wire, sizeof(wire), NULL) == LLB_PDAG_ERR_CHECK_FAILED,
          "broken net rejected by LLB_CHK_NETWORK_CORRECT");

    /* Goal 1: COUNTEREXAMPLE rejects forged obs_m, rejects non-failing input 0, accepts true cex! */
    LlbProofGoal* g1 = &dag->goals[1];
    g1->goal_id = 1u; g1->goal_cid = gcid; g1->world_cid = world_cid; g1->checker_cid = cc_cex;
    g1->expected_world_id = 1ULL; g1->checker_kind = (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE;
    g1->dep_head = UINT32_MAX; g1->net_spec = spec; llb_ev_store_init(&g1->evidence);

    llb_network_pack_witness_body(&cand_cid, fail_m, exp_m, (uint16_t)(obs_m ^ 1u),
                                  0x00ffu, spec.n_comps, dep, (1u << 8) | 8u, body);
    (void)llb_pwit_build_232b_frame(&gcid, &world_cid, (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE,
                                    201ULL, 1ULL, claim_id, 2ULL, 0ULL,
                                    (uint32_t)LLB_EV_MATH_REFUTATION, 65536u, body, wire);
    CHECK(llb_pwit_verify_and_ingest(dag, 1u, wire, sizeof(wire), NULL) == LLB_PDAG_ERR_CHECK_FAILED,
          "forged obs_mask counterexample rejected");

    llb_network_pack_witness_body(&cand_cid, 0u, 0u, 0u, 0x00ffu, spec.n_comps, dep, (1u << 8) | 8u, body);
    (void)llb_pwit_build_232b_frame(&gcid, &world_cid, (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE,
                                    202ULL, 1ULL, claim_id, 3ULL, 0ULL,
                                    (uint32_t)LLB_EV_MATH_REFUTATION, 65536u, body, wire);
    CHECK(llb_pwit_verify_and_ingest(dag, 1u, wire, sizeof(wire), NULL) == LLB_PDAG_ERR_CHECK_FAILED,
          "non-failing input 0 counterexample rejected");

    llb_network_pack_witness_body(&cand_cid, fail_m, exp_m, obs_m, 0x00ffu, spec.n_comps, dep, (1u << 8) | 8u, body);
    (void)llb_pwit_build_232b_frame(&gcid, &world_cid, (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE,
                                    203ULL, 1ULL, claim_id, 4ULL, 0ULL,
                                    (uint32_t)LLB_EV_MATH_REFUTATION, 65536u, body, wire);
    CHECK(llb_pwit_verify_and_ingest(dag, 1u, wire, sizeof(wire), NULL) == LLB_PDAG_OK,
          "true counterexample accepted");
    CHECK(g1->status == (uint32_t)LLB_GOAL_REFUTED, "goal marked LLB_GOAL_REFUTED");

    free(dag);
  }

  printf("C11 Network Witness Suite: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
