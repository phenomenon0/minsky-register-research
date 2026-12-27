"""Parity & Torture Tests for C11AuthoritativeEvidenceStore (`ctypes` -> C11 `LlbEvidenceStore`).

Verifies complete resolution of Astra Round 2 §§10.2, 12.3 & Astra Round 3A §5.3:
  1. Single `CONFLICTED` claim returns `(False, None)` (`NO_WINNER`) identically in Python & C11.
  2. `print(x)` self-assertion cannot mint `VERIFIED_SUPPORT`: direct tier escalation is blocked,
     fake `print(x)` 232 B envelopes fail C11 `Check(...) == 0`, and genuine 232 B certificates pass.
  3. `witness_id >= 64` fails closed without `& 63` bit-aliasing (`1` vs `65`).
  4. `EXEC_ERROR` never enters `refute_set` or displaces a `SUPPORTED` incumbent.
  5. Distinct witness count outranks correlated single-witness spam.
  6. Premise-tagged DDB nogood invalidation deactivates dependent claims while preserving siblings.
  7. 100-permutation CvRDT arrival & batch-merge order invariance produces bit-for-bit identical
     C11 `LlbEvidenceStore` memory (`raw_bytes()`) and SHA-256 `store_cid_hex()`.
  8. `(problem_cid, world_cid, world_epoch)` partition isolation blocks cross-problem merges.
  9. Bounded capacity exhaustion (`>64` claims) fails closed leaving C11 memory untouched.
 10. C11-side unverified-event allowlist rejects `LLB_EV_VERIFIED_SUPPORT` (`2`) directly at C ABI
     AND Python rejects out-of-range integers (`(1 << 32) + 1`, `(1 << 32) + 2`, `-1`) pre-narrowing.
 11. C11-side `spec.problem_cid == store.problem_cid` binding rejects replaying a verified 232 B
     recurrence witness across two distinct `problem_cid`s sharing the same `world_cid` & `epoch`.
 12. Shared `CanonicalWitnessRegistry` assigns distinct witness bits across shards of the same
     problem, while conflicting manual witness registries fail closed with `WitnessAliasConflictError`.
 13. Shared library `libllb_evidence.so` SHA-256 verification helper validates pinned binary digest.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import random
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from c11_evidence_bridge import (  # noqa: E402
    C11AuthoritativeEvidenceStore,
    C11BelnapState,
    C11EvidenceKind,
    C11RecurrenceGoalSpec,
    CanonicalWitnessRegistry,
    DEFAULT_SO_PATH,
    EvidenceCapacityError,
    LlbContStatus,
    LlbPdagStatus,
    PartitionMismatchError,
    UnverifiedEscalationError,
    WitnessAliasConflictError,
    build_c11_recurrence_witness_232b,
    c11_cid_from_domain,
    ensure_c11_shared_lib,
    load_c11_evidence_lib,
    shared_lib_sha256,
    verify_shared_lib_sha256,
)


def make_fixture_recurrence_spec(
    problem_id: str | bytes = "aime_rec",
) -> tuple[C11RecurrenceGoalSpec, tuple[int, ...], int]:
    if isinstance(problem_id, bytes) and len(problem_id) == 32:
        pcid = problem_id
    else:
        pcid = c11_cid_from_domain("oecp2.problem.v1", problem_id)

    true_x = (17, 43, 89, 131, 257, 509)
    spec = C11RecurrenceGoalSpec(
        modulus=1000003,
        seed_a=314159,
        mul_b=73,
        mul_c=997,
        target_sum=sum(true_x),
        target_sum_sq=sum(v * v for v in true_x),
        target_prod=17 * 43 * 89 * 131 * 257 * 509,
        n_steps=64,
    )
    spec.set_problem_cid(pcid)
    r = spec.seed_a % spec.modulus
    for t in range(spec.n_steps):
        r = (spec.mul_b * (r * r) + spec.mul_c * true_x[t % 6] + (t + 1)) % spec.modulus
    claim_id = int(r % 1000)
    return spec, true_x, claim_id


class TestC11EvidenceBridgeParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_c11_shared_lib(DEFAULT_SO_PATH)

    def test_01_astra_s10_2_conflicted_single_claim_returns_no_winner(self) -> None:
        """A single CONFLICTED claim MUST return (False, None) — never selected as winner."""
        st = C11AuthoritativeEvidenceStore(problem_id="aime_2025_p12", world_epoch=1)
        st.ingest_raw(claim_id=610, witness_id=0, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(st.claim_state(610), C11BelnapState.SUPPORTED)
        self.assertEqual(st.select_winner(), (True, 610))

        st.ingest_raw(claim_id=610, witness_id=1, kind=C11EvidenceKind.MATH_REFUTATION)
        self.assertEqual(st.claim_state(610), C11BelnapState.CONFLICTED)
        self.assertEqual(st.select_winner(), (False, None))
        self.assertEqual(st.select_winner(incumbent_claim_id=610), (False, None))

    def test_02_astra_s10_2_print_self_assertion_blocked_only_232b_witness_verifies(self) -> None:
        """Direct VERIFIED_SUPPORT & fake print(x) witnesses fail closed; genuine 232 B cert passes."""
        spec, true_x, true_claim = make_fixture_recurrence_spec("aime_rec")
        wcid = c11_cid_from_domain("oecp2.world_snapshot.v1", b"pinned_aime_world_v1")
        st = C11AuthoritativeEvidenceStore(problem_id="aime_rec", world_cid=wcid, world_epoch=5)

        with self.assertRaises(UnverifiedEscalationError):
            st.ingest_raw(claim_id=true_claim, witness_id=0, kind=C11EvidenceKind.VERIFIED_SUPPORT)

        fake_wire = build_c11_recurrence_witness_232b(
            spec=spec,
            world_cid=wcid,
            claim_id=true_claim,
            witness_id=0,
            x6=(true_claim, true_claim + 1, true_claim + 2, true_claim + 3, true_claim + 4, true_claim + 5),
            world_epoch=5,
        )
        self.assertEqual(len(fake_wire), 232)
        snap_before = st.raw_bytes()
        with self.assertRaises(ValueError):
            st.verify_and_ingest_recurrence_witness(spec, fake_wire)
        self.assertEqual(st.raw_bytes(), snap_before)

        for wid in range(1, 5):
            st.ingest_raw(claim_id=999, witness_id=wid, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(st.select_winner(), (True, 999))

        valid_wire = build_c11_recurrence_witness_232b(
            spec=spec,
            world_cid=wcid,
            claim_id=true_claim,
            witness_id=0,
            x6=true_x,
            world_epoch=5,
        )
        tampered = bytearray(valid_wire)
        tampered[180] ^= 0x01
        with self.assertRaises(ValueError):
            st.verify_and_ingest_recurrence_witness(spec, bytes(tampered))

        st.verify_and_ingest_recurrence_witness(spec, valid_wire)
        cell = st.get_claim_cell(true_claim)
        assert cell is not None
        self.assertEqual(cell.verified_support_count, 1)
        self.assertEqual(st.select_winner(incumbent_claim_id=999), (True, true_claim))

    def test_03_witness_id_64_and_65_fail_closed_zero_bit_aliasing(self) -> None:
        """witness_id >= 64 fails closed without aliasing witness 0 or 1."""
        st = C11AuthoritativeEvidenceStore(problem_id="wid_bounds")
        st.ingest_raw(claim_id=42, witness_id=1, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        snap = st.raw_bytes()

        for bad_wid in (64, 65, 129, 1024):
            with self.assertRaises(ValueError):
                st.ingest_raw(claim_id=42, witness_id=bad_wid, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
            self.assertEqual(st.raw_bytes(), snap)

    def test_04_exec_error_isolation_never_refutes_supported_incumbent(self) -> None:
        """EXEC_ERROR records telemetry only and NEVER enters refute_set."""
        st = C11AuthoritativeEvidenceStore(problem_id="exec_err")
        st.ingest_raw(claim_id=840, witness_id=0, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        for wid in range(1, 12):
            st.ingest_raw(claim_id=840, witness_id=wid, kind=C11EvidenceKind.EXEC_ERROR)

        cell = st.get_claim_cell(840)
        assert cell is not None
        self.assertEqual(cell.state, C11BelnapState.SUPPORTED)
        self.assertEqual(cell.refute_count, 0)
        self.assertEqual(cell.exec_error_count, 11)
        self.assertEqual(st.select_winner(), (True, 840))

    def test_05_distinct_witness_count_beats_correlated_single_witness_spam(self) -> None:
        """2 distinct witnesses on claim 840 beat 6 correlated emissions from 1 witness on 999."""
        st = C11AuthoritativeEvidenceStore(problem_id="anti_spam")
        for pmask in range(1, 7):
            st.ingest_raw(
                claim_id=999,
                witness_id=0,
                kind=C11EvidenceKind.CANDIDATE_SUPPORT,
                premise_mask=pmask,
            )
        st.ingest_raw(claim_id=840, witness_id=1, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        st.ingest_raw(claim_id=840, witness_id=2, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(st.select_winner(incumbent_claim_id=999), (True, 840))

    def test_06_ddb_nogood_invalidates_dependent_branch_preserves_sibling(self) -> None:
        """Recording DDB nogood 0b0010 invalidates 0b0110 claim while preserving 0b0100 sibling."""
        st = C11AuthoritativeEvidenceStore(problem_id="ddb_nogood")
        st.ingest_raw(claim_id=111, witness_id=0, kind=C11EvidenceKind.CANDIDATE_SUPPORT, premise_mask=0b0110)
        st.ingest_raw(claim_id=111, witness_id=1, kind=C11EvidenceKind.CANDIDATE_SUPPORT, premise_mask=0b0010)
        st.ingest_raw(claim_id=222, witness_id=2, kind=C11EvidenceKind.CANDIDATE_SUPPORT, premise_mask=0b0100)
        self.assertEqual(st.select_winner(), (True, 111))

        st.record_nogood(0b0010)
        self.assertFalse(st.is_premise_valid(0b0110))
        self.assertTrue(st.is_premise_valid(0b0100))
        self.assertEqual(st.claim_state(111), C11BelnapState.UNKNOWN)
        self.assertEqual(st.claim_state(222), C11BelnapState.SUPPORTED)
        self.assertEqual(st.select_winner(), (True, 222))

    def test_07_100_permutation_cvrdt_byte_exact_convergence(self) -> None:
        """100 random arrival & merge-tree permutations yield bit-identical C11 memory & CID."""
        spec, true_x, true_claim = make_fixture_recurrence_spec("cvrdt_prob")
        wcid = c11_cid_from_domain("oecp2.world_snapshot.v1", b"cvrdt_world")
        valid_wire = build_c11_recurrence_witness_232b(
            spec=spec,
            world_cid=wcid,
            claim_id=true_claim,
            witness_id=7,
            x6=true_x,
            premise_mask=0b1000,
            world_epoch=3,
        )

        ops: list[tuple] = [
            ("ev", 101, 0, C11EvidenceKind.CANDIDATE_SUPPORT, 0b0001),
            ("ev", 101, 1, C11EvidenceKind.CANDIDATE_SUPPORT, 0b0011),
            ("ev", 202, 2, C11EvidenceKind.CANDIDATE_SUPPORT, 0b0100),
            ("ev", 202, 3, C11EvidenceKind.MATH_REFUTATION, 0b0000),
            ("ev", 303, 4, C11EvidenceKind.CANDIDATE_SUPPORT, 0b0100),
            ("ev", 303, 5, C11EvidenceKind.EXEC_ERROR, 0b0100),
            ("ev", 404, 6, C11EvidenceKind.CANDIDATE_SUPPORT, 0b0010),
            ("pwit", valid_wire),
            ("ng", 0b0010),
            ("ng", 0b0110),
        ]

        rng = random.Random(20261226)
        ref_bytes: bytes | None = None
        ref_cid: str | None = None
        ref_winner: tuple[bool, int | None] | None = None

        for perm_idx in range(100):
            shuffled = list(ops)
            rng.shuffle(shuffled)

            if perm_idx % 2 == 0:
                st = C11AuthoritativeEvidenceStore("cvrdt_prob", world_cid=wcid, world_epoch=3)
                for item in shuffled:
                    if item[0] == "ev":
                        st.ingest_raw(item[1], item[2], item[3], premise_mask=item[4])
                    elif item[0] == "pwit":
                        st.verify_and_ingest_recurrence_witness(spec, item[1])
                    else:
                        st.record_nogood(item[1])
            else:
                shards = [
                    C11AuthoritativeEvidenceStore("cvrdt_prob", world_cid=wcid, world_epoch=3)
                    for _ in range(3)
                ]
                for idx, item in enumerate(shuffled):
                    target = shards[idx % 3]
                    if item[0] == "ev":
                        target.ingest_raw(item[1], item[2], item[3], premise_mask=item[4])
                    elif item[0] == "pwit":
                        target.verify_and_ingest_recurrence_witness(spec, item[1])
                    else:
                        target.record_nogood(item[1])
                st = C11AuthoritativeEvidenceStore.merge_batch(shards)

            cur_bytes = st.raw_bytes()
            cur_cid = st.store_cid_hex()
            cur_win = st.select_winner()
            if ref_bytes is None:
                ref_bytes = cur_bytes
                ref_cid = cur_cid
                ref_winner = cur_win
            else:
                self.assertEqual(cur_bytes, ref_bytes, f"C11 byte mismatch on perm {perm_idx}")
                self.assertEqual(cur_cid, ref_cid)
                self.assertEqual(cur_win, ref_winner)

        self.assertEqual(ref_winner, (True, true_claim))

    def test_08_partition_isolation_blocks_cross_problem_and_cross_world_merges(self) -> None:
        """Merging across distinct problem_cid, world_cid, or world_epoch fails closed."""
        w1 = c11_cid_from_domain("oecp2.world_snapshot.v1", b"world_A")
        w2 = c11_cid_from_domain("oecp2.world_snapshot.v1", b"world_B")
        s_base = C11AuthoritativeEvidenceStore("prob_1", world_cid=w1, world_epoch=1)
        s_diff_prob = C11AuthoritativeEvidenceStore("prob_2", world_cid=w1, world_epoch=1)
        s_diff_world = C11AuthoritativeEvidenceStore("prob_1", world_cid=w2, world_epoch=1)
        s_diff_epoch = C11AuthoritativeEvidenceStore("prob_1", world_cid=w1, world_epoch=2)

        for bad_peer in (s_diff_prob, s_diff_world, s_diff_epoch):
            with self.assertRaises(PartitionMismatchError):
                s_base.merge_in_place(bad_peer)

    def test_09_capacity_exhaustion_is_atomic_and_leaves_store_untouched(self) -> None:
        """65th distinct claim hits LLB_CONT_ERR_CAPACITY (-15) and leaves C11 bytes unchanged."""
        st = C11AuthoritativeEvidenceStore("cap_test")
        for cid in range(64):
            st.ingest_raw(claim_id=1000 + cid, witness_id=cid % 64, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(st.n_claims, 64)
        snap64 = st.raw_bytes()

        with self.assertRaises(EvidenceCapacityError):
            st.ingest_raw(claim_id=9999, witness_id=0, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(st.raw_bytes(), snap64)
        self.assertEqual(st.n_claims, 64)

    def test_10_astra_s5_3_c11_side_unverified_allowlist_and_u32_narrowing_guard(self) -> None:
        """Both Python pre-narrowing checks AND direct C11 ABI calls reject VERIFIED_SUPPORT (2)."""
        st = C11AuthoritativeEvidenceStore("allowlist_prob")
        snap = st.raw_bytes()

        # Python pre-narrowing guard blocks >32-bit values that would wrap mod 2^32 to 1 or 2!
        for bad_kind in (-1, 0, 5, (1 << 32) + 1, (1 << 32) + 2):
            with self.assertRaises(ValueError):
                st.ingest_raw(claim_id=42, witness_id=0, kind=bad_kind)
            self.assertEqual(st.raw_bytes(), snap)

        # Bypassing Python and calling C11 `llb_c11_ev_ingest_fields` directly with kind=2
        # MUST ALSO fail closed with LLB_CONT_ERR_ARG (-1) inside C11!
        lib = load_c11_evidence_lib(DEFAULT_SO_PATH)
        rc = lib.llb_c11_ev_ingest_fields(
            st._ptr,
            ctypes.c_uint64(42),
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
            ctypes.c_uint64(st.world_epoch),
            ctypes.c_uint32(int(C11EvidenceKind.VERIFIED_SUPPORT)),
            ctypes.c_uint32(65536),
        )
        self.assertEqual(rc, int(LlbContStatus.ERR_ARG))
        self.assertEqual(st.raw_bytes(), snap)

    def test_11_astra_s5_3_c11_problem_cid_binding_blocks_cross_problem_witness_replay(self) -> None:
        """Astra §5.3 reproducer: verified witness for prob_A cannot enter prob_B sharing world & epoch."""
        wcid = c11_cid_from_domain("oecp2.world_snapshot.v1", b"shared_world")
        store_a = C11AuthoritativeEvidenceStore("prob_A", world_cid=wcid, world_epoch=5)
        store_b = C11AuthoritativeEvidenceStore("prob_B", world_cid=wcid, world_epoch=5)

        spec_a, true_x, true_claim = make_fixture_recurrence_spec("prob_A")
        wire_a = build_c11_recurrence_witness_232b(
            spec=spec_a,
            world_cid=wcid,
            claim_id=true_claim,
            witness_id=0,
            x6=true_x,
            world_epoch=5,
        )
        store_a.verify_and_ingest_recurrence_witness(spec_a, wire_a)
        self.assertEqual(store_a.select_winner(), (True, true_claim))

        # 1) Passing spec_a into store_b fails inside C11 with LLB_PDAG_ERR_PROBLEM_CID (-14)!
        snap_b = store_b.raw_bytes()
        with self.assertRaises(PartitionMismatchError):
            store_b.verify_and_ingest_recurrence_witness(spec_a, wire_a)
        self.assertEqual(store_b.raw_bytes(), snap_b)

        lib = load_c11_evidence_lib(DEFAULT_SO_PATH)
        rc_c11 = lib.llb_c11_verify_and_ingest_recurrence_232b(
            store_b._ptr,
            store_b.problem_cid,
            ctypes.byref(spec_a),
            wcid,
            ctypes.c_uint64(5),
            wire_a,
            len(wire_a),
        )
        self.assertEqual(rc_c11, int(LlbPdagStatus.ERR_PROBLEM_CID))

        # 2) Forging spec_b with prob_B's problem_cid while replaying wire_a fails inside C11
        #    with LLB_PDAG_ERR_GOAL_CID (-6) because goal_cid hashes spec.problem_cid!
        spec_b_forged, _, _ = make_fixture_recurrence_spec("prob_B")
        rc_forged = lib.llb_c11_verify_and_ingest_recurrence_232b(
            store_b._ptr,
            store_b.problem_cid,
            ctypes.byref(spec_b_forged),
            wcid,
            ctypes.c_uint64(5),
            wire_a,
            len(wire_a),
        )
        self.assertEqual(rc_forged, int(LlbPdagStatus.ERR_GOAL_CID))
        self.assertEqual(store_b.raw_bytes(), snap_b)

    def test_12_astra_s5_3_shared_canonical_witness_registry_and_conflict_rejection(self) -> None:
        """Shards of the same problem share canonical witness IDs; conflicting registries fail closed."""
        wcid = c11_cid_from_domain("oecp2.world_snapshot.v1", b"reg_world")
        shard1 = C11AuthoritativeEvidenceStore("shared_reg_prob", world_cid=wcid, world_epoch=1)
        shard2 = C11AuthoritativeEvidenceStore("shared_reg_prob", world_cid=wcid, world_epoch=1)

        wid1 = shard1.ingest_branch_event(840, "branch_alpha", C11EvidenceKind.CANDIDATE_SUPPORT)
        wid2 = shard2.ingest_branch_event(840, "branch_beta", C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertNotEqual(wid1, wid2)

        merged = C11AuthoritativeEvidenceStore.merge_batch([shard1, shard2])
        cell = merged.get_claim_cell(840)
        assert cell is not None
        self.assertEqual(bin(cell.support_set).count("1"), 2)

        # Two isolated custom registries binding wid=0 to DIFFERENT branch names MUST fail closed!
        pcid = c11_cid_from_domain("oecp2.problem.v1", "custom_conflict_prob")
        iso_a = C11AuthoritativeEvidenceStore(
            pcid, world_cid=wcid, world_epoch=1, witness_registry=CanonicalWitnessRegistry(pcid)
        )
        iso_b = C11AuthoritativeEvidenceStore(
            pcid, world_cid=wcid, world_epoch=1, witness_registry=CanonicalWitnessRegistry(pcid)
        )
        iso_a.ingest_branch_event(840, "worker_X", C11EvidenceKind.CANDIDATE_SUPPORT)
        iso_b.ingest_branch_event(840, "worker_Y", C11EvidenceKind.CANDIDATE_SUPPORT)
        with self.assertRaises(WitnessAliasConflictError):
            iso_a.merge_in_place(iso_b)

    def test_13_astra_s5_3_shared_library_sha256_verification(self) -> None:
        """Shared library SHA-256 helper returns 64-hex digest and rejects mismatched hashes."""
        digest = shared_lib_sha256(DEFAULT_SO_PATH)
        self.assertEqual(len(digest), 64)
        self.assertEqual(verify_shared_lib_sha256(digest, DEFAULT_SO_PATH), digest)
        with self.assertRaises(ValueError):
            verify_shared_lib_sha256("0" * 64, DEFAULT_SO_PATH)

    def test_14_astra_r3b_s7_sparse_merge_allocates_first_unused_id_zero_collision(self) -> None:
        """Astra Round 3B §7 reproducer 1: sparse in-place merge {1: 'B'} + register('C') never aliases ID 1."""
        wcid = c11_cid_from_domain("oecp2.world_snapshot.v1", b"r3b_sparse_world")
        pcid = c11_cid_from_domain("oecp2.problem.v1", "r3b_sparse_prob")

        # Exact sparse {1: 'B'} source registry merged into empty destination
        src_reg = CanonicalWitnessRegistry(pcid)
        src_reg.bind_explicit(1, "B")
        src = C11AuthoritativeEvidenceStore(pcid, world_cid=wcid, world_epoch=1, witness_registry=src_reg)
        self.assertEqual(src.ingest_branch_event(840, "B", C11EvidenceKind.CANDIDATE_SUPPORT), 1)

        dst = C11AuthoritativeEvidenceStore(
            pcid, world_cid=wcid, world_epoch=1, witness_registry=CanonicalWitnessRegistry(pcid)
        )
        dst.merge_in_place(src)
        self.assertEqual(dst.witness_registry.snapshot_wid_map(), {1: "B"})

        wid_c = dst.ingest_branch_event(840, "C", C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(wid_c, 0)
        self.assertEqual(dst.register_branch_witness("B"), 1)
        self.assertEqual(dst.witness_registry.snapshot_wid_map(), {0: "C", 1: "B"})
        cell = dst.get_claim_cell(840)
        assert cell is not None
        self.assertEqual(cell.support_count, 2)

        # Also verify when source registry registered 'A'->0, 'B'->1 and only ingested 'B'
        src_reg2 = CanonicalWitnessRegistry(pcid)
        self.assertEqual(src_reg2.register("A"), 0)
        self.assertEqual(src_reg2.register("B"), 1)
        src2 = C11AuthoritativeEvidenceStore(pcid, world_cid=wcid, world_epoch=1, witness_registry=src_reg2)
        self.assertEqual(src2.ingest_branch_event(840, "B", C11EvidenceKind.CANDIDATE_SUPPORT), 1)

        dst2 = C11AuthoritativeEvidenceStore(
            pcid, world_cid=wcid, world_epoch=1, witness_registry=CanonicalWitnessRegistry(pcid)
        )
        dst2.merge_in_place(src2)
        wid_c2 = dst2.ingest_branch_event(840, "C", C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(wid_c2, 2)
        self.assertEqual(dst2.register_branch_witness("B"), 1)
        cell2 = dst2.get_claim_cell(840)
        assert cell2 is not None
        self.assertEqual(cell2.support_count, 2)

    def test_15_astra_r3b_s7_raw_and_232b_envelope_ingestion_reserve_witness_ids(self) -> None:
        """Astra Round 3B §7 reproducer 2: raw & 232 B envelope ingestion reserve witness IDs."""
        st = C11AuthoritativeEvidenceStore("r3b_raw_reserve_prob")
        st.ingest_raw(claim_id=840, witness_id=0, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        wid_fresh = st.ingest_branch_event(840, "fresh_branch", C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(wid_fresh, 1)
        cell = st.get_claim_cell(840)
        assert cell is not None
        self.assertEqual(cell.support_count, 2)

        # Same invariant for 232 B OECP-2 proof-witness envelope carrying witness_id=0
        wcid = c11_cid_from_domain("oecp2.world_snapshot.v1", b"r3b_cert_reserve_world")
        spec, true_x, true_claim = make_fixture_recurrence_spec("r3b_cert_reserve_prob")
        wire0 = build_c11_recurrence_witness_232b(
            spec=spec,
            world_cid=wcid,
            claim_id=true_claim,
            witness_id=0,
            x6=true_x,
            world_epoch=2,
        )
        st2 = C11AuthoritativeEvidenceStore("r3b_cert_reserve_prob", world_cid=wcid, world_epoch=2)
        st2.verify_and_ingest_recurrence_witness(spec, wire0)
        wid_post = st2.ingest_branch_event(true_claim, "post_cert_branch", C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(wid_post, 1)
        cell2 = st2.get_claim_cell(true_claim)
        assert cell2 is not None
        self.assertEqual(cell2.support_count, 2)

    def test_16_astra_r3b_s7_bidirectional_and_raw_vs_named_conflict_leaves_c11_unmutated(self) -> None:
        """Bidirectional branch->wid and raw-vs-named conflicts fail closed BEFORE mutating C11 store."""
        wcid = c11_cid_from_domain("oecp2.world_snapshot.v1", b"r3b_bidir_world")
        pcid = c11_cid_from_domain("oecp2.problem.v1", "r3b_bidir_prob")

        # 1) Reverse conflict: same branch name bound to wid=0 in store_1 and wid=1 in store_2
        s1 = C11AuthoritativeEvidenceStore(
            pcid, world_cid=wcid, world_epoch=1, witness_registry=CanonicalWitnessRegistry(pcid)
        )
        s2_reg = CanonicalWitnessRegistry(pcid)
        s2_reg.bind_explicit(1, "same_branch")
        s2 = C11AuthoritativeEvidenceStore(pcid, world_cid=wcid, world_epoch=1, witness_registry=s2_reg)
        self.assertEqual(s1.ingest_branch_event(555, "same_branch", C11EvidenceKind.CANDIDATE_SUPPORT), 0)
        self.assertEqual(s2.ingest_branch_event(555, "same_branch", C11EvidenceKind.CANDIDATE_SUPPORT), 1)

        snap1 = s1.raw_bytes()
        with self.assertRaises(WitnessAliasConflictError):
            s1.merge_in_place(s2)
        self.assertEqual(s1.raw_bytes(), snap1)
        with self.assertRaises(WitnessAliasConflictError):
            C11AuthoritativeEvidenceStore.merge_batch([s1, s2])

        # 2) Raw-vs-named conflict across isolated registries
        s_raw = C11AuthoritativeEvidenceStore(
            pcid, world_cid=wcid, world_epoch=1, witness_registry=CanonicalWitnessRegistry(pcid)
        )
        s_named = C11AuthoritativeEvidenceStore(
            pcid, world_cid=wcid, world_epoch=1, witness_registry=CanonicalWitnessRegistry(pcid)
        )
        s_raw.ingest_raw(claim_id=555, witness_id=0, kind=C11EvidenceKind.CANDIDATE_SUPPORT)
        self.assertEqual(s_named.ingest_branch_event(555, "named_0", C11EvidenceKind.CANDIDATE_SUPPORT), 0)
        snap_raw = s_raw.raw_bytes()
        with self.assertRaises(WitnessAliasConflictError):
            s_raw.merge_in_place(s_named)
        self.assertEqual(s_raw.raw_bytes(), snap_raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
