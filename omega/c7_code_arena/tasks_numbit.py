"""Domain 5 (`num_bit`): Numerical Conditioning, IEEE-754 & GF(2)/64-Bit Modular Tasks.

Exports `get_numbit_tasks() -> list[CodeTask]` with 4 self-contained engineering tasks:
  1. `num_bit_f16_rtne` (`is_canary=True`, C11): Software IEEE-754 binary32 <-> binary16 RTNE.
  2. `num_bit_shewchuk_stats` (`is_canary=False`, Python): Pure IEEE-754 Shewchuk adaptive
     expansion summation & cancellation-proof streaming/parallel moments (no math.fsum/Decimal/Fraction).
  3. `num_bit_crc32c_gf2` (`is_canary=False`, C11): Incremental CRC-32C Castagnoli (`0x82F63B78`)
     + O(log len2) GF(2) 32x32 operator-squaring `crc32c_combine`.
  4. `num_bit_bigint_modexp` (`is_canary=False`, C11): Overflow-free 64-bit modular mul, pow,
     and unsigned extended-GCD modular inverse up to `UINT64_MAX`.
"""

from __future__ import annotations

from typing import List

if __package__:
    from .schema import CodeTask
else:
    from schema import CodeTask  # type: ignore


def _task_f16_rtne() -> CodeTask:
    prompt_spec = """\
Fix `f16_rtne.c` so both IEEE-754 conversion functions conform strictly to IEEE-754-2008 round-to-nearest-ties-to-even (RTNE) across all 32-bit and 16-bit bit patterns:

1. `uint16_t f32_to_f16_rtne(uint32_t f32_bits)`:
   - Convert a raw IEEE-754 binary32 bit pattern (`1` sign bit, `8` exponent bits bias `127`, `23` fraction bits) to a raw IEEE-754 binary16 bit pattern (`1` sign bit, `5` exponent bits bias `15`, `10` fraction bits) using RTNE.
   - Always preserve the sign bit `(f32_bits >> 16) & 0x8000u`, including `-0.0f -> 0x8000u`, negative underflow `-> 0x8000u`, `-Inf -> 0xFC00u`, and negative NaNs.
   - Infinities (`exp == 0xFF && mant == 0`) map to `sign | 0x7C00u`.
   - NaNs (`exp == 0xFF && mant != 0`) must quiet the NaN and retain top payload bits: `sign | 0x7E00u | ((mant >> 13) & 0x01FFu)` (never collapse small-payload SNaNs like `0x7F800001u` into `Inf`).
   - Normal values (`unbiased_exp` in `[-14, 15]`, `f32_exp` in `[113, 142]`): round the 13 discarded fraction bits via RTNE (ties round to even LSB; mantissa carry at `exp == 142`, e.g. `0x477FF000u` = `65520.0f`, overflows to `sign | 0x7C00u`).
   - Subnormal and underflow range (`f32_exp < 113`): shift the 24-bit significand `(0x00800000u | mant)` right by `126 - f32_exp` with exact RTNE sticky bits, handling both subnormal-to-normal promotion at the `2^-14` boundary (`0x387FE000u -> 0x0400u`) and smallest-subnormal ties at `2^-25` (`0x33000000u -> 0x0000u`, `0x33000001u -> 0x0001u`).

2. `uint32_t f16_to_f32_exact(uint16_t f16_bits)`:
   - Convert a raw IEEE-754 binary16 bit pattern losslessly to its exact IEEE-754 binary32 bit pattern:
     - `±0` -> `sign32 | 0x00000000u`
     - Subnormals (`exp16 == 0 && mant16 != 0`) -> normalized binary32 normal (`exp32` adjusted by leading bit position, hidden `1` bit stripped, fraction shifted left).
     - Normals (`1 <= exp16 <= 30`) -> `sign32 | ((exp16 + 112) << 23) | (mant16 << 13)`.
     - `±Inf` (`exp16 == 31 && mant16 == 0`) -> `sign32 | 0x7F800000u`.
     - `NaN` (`exp16 == 31 && mant16 != 0`) -> quiet binary32 NaN `sign32 | 0x7FC00000u | ((uint32_t)mant16 << 13)`.

Constraints: standard C11 integer/bitwise operations only (no F16C intrinsics, no `<math.h>` libm calls, clean under `-Wall -Wextra -Werror` and `-fsanitize=address,undefined`).
"""

    starter_c = """\
#include <stdint.h>

uint16_t f32_to_f16_rtne(uint32_t f32_bits);
uint32_t f16_to_f32_exact(uint16_t f16_bits);

uint16_t f32_to_f16_rtne(uint32_t f32_bits) {
    uint32_t sign = (f32_bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((f32_bits >> 23) & 0xFFu);
    uint32_t mant = f32_bits & 0x007FFFFFu;

    if (exp == 255) {
        if (mant == 0u) {
            return (uint16_t)(sign | 0x7C00u);
        }
        /* BUG: drops small NaN payloads into Inf if top 10 bits are zero */
        return (uint16_t)(sign | 0x7C00u | (mant >> 13));
    }

    int32_t new_exp = exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        /* BUG: flushes all subnormals to +0 and loses negative zero sign */
        return 0u;
    }

    /* BUG: round-half-up instead of round-to-nearest-even */
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        rounded = 0u;
        new_exp++;
        if (new_exp >= 31) {
            return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | (rounded >> 13));
}

uint32_t f16_to_f32_exact(uint16_t f16_bits) {
    uint32_t sign = ((uint32_t)f16_bits & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)f16_bits >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)f16_bits & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return sign;
        }
        /* BUG: fails to normalize binary16 subnormal significand */
        return sign | (112u << 23) | (mant << 13);
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return sign | 0x7F800000u;
        }
        return sign | 0x7FC00000u | (mant << 13);
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}
"""

    reference_c = """\
#include <stdint.h>

uint16_t f32_to_f16_rtne(uint32_t f32_bits);
uint32_t f16_to_f32_exact(uint16_t f16_bits);

uint16_t f32_to_f16_rtne(uint32_t f32_bits) {
    uint32_t sign = (f32_bits >> 16) & 0x8000u;
    uint32_t exp = (f32_bits >> 23) & 0xFFu;
    uint32_t mant = f32_bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return (uint16_t)(sign | 0x7C00u);
        }
        return (uint16_t)(sign | 0x7E00u | ((mant >> 13) & 0x01FFu));
    }

    if (exp > 142u) {
        return (uint16_t)(sign | 0x7C00u);
    }

    if (exp < 113u) {
        if (exp < 102u) {
            return (uint16_t)sign;
        }
        uint32_t sig = 0x00800000u | mant;
        uint32_t shift = 126u - exp; /* in [14, 24] */
        uint32_t q = sig >> shift;
        uint32_t mask = (1u << shift) - 1u;
        uint32_t rem = sig & mask;
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            q++;
        }
        return (uint16_t)(sign | q);
    }

    uint32_t f16_exp = exp - 112u;
    uint32_t f16_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (f16_mant & 1u) != 0u)) {
        f16_mant++;
        if (f16_mant == 0x0400u) {
            f16_mant = 0u;
            f16_exp++;
            if (f16_exp >= 31u) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | (f16_exp << 10) | f16_mant);
}

uint32_t f16_to_f32_exact(uint16_t f16_bits) {
    uint32_t sign = ((uint32_t)f16_bits & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)f16_bits >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)f16_bits & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return sign;
        }
        uint32_t e = 113u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            e--;
        }
        mant &= 0x03FFu;
        return sign | (e << 23) | (mant << 13);
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return sign | 0x7F800000u;
        }
        return sign | 0x7FC00000u | (mant << 13);
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}
"""

    public_test_c = """\
#include <stdint.h>
#include <stdio.h>

uint16_t f32_to_f16_rtne(uint32_t f32_bits);
uint32_t f16_to_f32_exact(uint16_t f16_bits);

static int check_u16(const char *name, uint32_t in_bits, uint16_t exp) {
    uint16_t got = f32_to_f16_rtne(in_bits);
    if (got != exp) {
        printf("FAIL %s: in=0x%08X expected 0x%04X, got 0x%04X\\n", name, in_bits, exp, got);
        return 0;
    }
    return 1;
}

static int check_u32(const char *name, uint16_t in_h, uint32_t exp) {
    uint32_t got = f16_to_f32_exact(in_h);
    if (got != exp) {
        printf("FAIL %s: in=0x%04X expected 0x%08X, got 0x%08X\\n", name, in_h, exp, got);
        return 0;
    }
    return 1;
}

int main(void) {
    int passed = 0;
    const int total = 8;

    /* 1. Exact normals & infinities */
    if (check_u16("normals_and_inf", 0x3F800000u, 0x3C00u) &&
        check_u16("normals_and_inf", 0xC0000000u, 0xC000u) &&
        check_u16("normals_and_inf", 0x7F800000u, 0x7C00u) &&
        check_u16("normals_and_inf", 0xFF800000u, 0xFC00u)) {
        passed++;
    }

    /* 2. Normal overflow boundary around 65504 / 65520 */
    if (check_u16("overflow_boundary", 0x477FE000u, 0x7BFFu) &&
        check_u16("overflow_boundary", 0x477FEFFFu, 0x7BFFu) &&
        check_u16("overflow_boundary", 0x477FF000u, 0x7C00u)) {
        passed++;
    }

    /* 3. Signed zero and negative underflow sign preservation */
    if (check_u16("signed_zero_underflow", 0x00000000u, 0x0000u) &&
        check_u16("signed_zero_underflow", 0x80000000u, 0x8000u) &&
        check_u16("signed_zero_underflow", 0xB2000000u, 0x8000u)) {
        passed++;
    }

    /* 4. Normal ties-to-even: even LSB stays, odd LSB rounds up */
    if (check_u16("normal_ties_even", 0x3F801000u, 0x3C00u) &&
        check_u16("normal_ties_even", 0x3F801001u, 0x3C01u) &&
        check_u16("normal_ties_even", 0x3F803000u, 0x3C02u)) {
        passed++;
    }

    /* 5. Smallest subnormal 2^-24 and halfway 2^-25 ties */
    if (check_u16("subnormal_min_tie", 0x33800000u, 0x0001u) &&
        check_u16("subnormal_min_tie", 0x33000000u, 0x0000u) &&
        check_u16("subnormal_min_tie", 0x33000001u, 0x0001u) &&
        check_u16("subnormal_min_tie", 0x34000000u, 0x0002u)) {
        passed++;
    }

    /* 6. Subnormal-to-normal promotion at 2^-14 - 2^-25 */
    if (check_u16("subnormal_to_normal", 0x387FC000u, 0x03FFu) &&
        check_u16("subnormal_to_normal", 0x387FE000u, 0x0400u) &&
        check_u16("subnormal_to_normal", 0x387FDFFFu, 0x03FFu)) {
        passed++;
    }

    /* 7. Quiet NaN conversion including tiny SNaN payload */
    if (check_u16("nan_quieting", 0x7F800001u, 0x7E00u) &&
        check_u16("nan_quieting", 0xFFC02000u, 0xFE01u)) {
        passed++;
    }

    /* 8. Exact f16 -> f32 roundtrip on subnormals and normals */
    if (check_u32("f16_to_f32_subnorm", 0x0001u, 0x33800000u) &&
        check_u32("f16_to_f32_subnorm", 0x83FFu, 0xB87FC000u) &&
        check_u32("f16_to_f32_subnorm", 0x8000u, 0x80000000u)) {
        passed++;
    }

    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

    hidden_test_c = """\
#include <stdint.h>
#include <stdio.h>

uint16_t f32_to_f16_rtne(uint32_t f32_bits);
uint32_t f16_to_f32_exact(uint16_t f16_bits);

/* Independent multiprecision distance oracle:
 * Compare |x - val(h)| in exact integer scaled units 2^149 * value
 * (since min positive f32 subnormal is 2^-149). Instead of bigints, for any finite
 * f32 in the f16 dynamic range (exp <= 143), we find the bracketing f16 neighbor(s)
 * via exact f16_to_f32_exact bit representation when exp >= 101!
 */
static uint32_t oracle_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return s;
        uint32_t fe = 113u;
        while ((m & 0x0400u) == 0u) { m <<= 1; fe--; }
        return s | (fe << 23) | ((m & 0x03FFu) << 13);
    }
    if (e == 31u) return m ? (s | 0x7FC00000u | (m << 13)) : (s | 0x7F800000u);
    return s | ((e + 112u) << 23) | (m << 13);
}

/* Exact rational comparison on non-negative f32 bits with exp in [90, 143].
 * Represent value as sig * 2^(e_eff - 150) where e_eff = (exp == 0 ? 1 : exp).
 * Since e_eff <= 143, 143 - 150 is small; shifting into 128-bit limbs (hi, lo)
 * at scale 2^150 fits cleanly because max e_eff=143 -> shift = 143 - 1 + 0 = 142?
 * Even simpler: for exp in [101, 142], shift = exp - 101 in [0, 41], so
 * sig (24 bits) << (exp - 101) fits inside a single uint64_t (24 + 41 = 65 bits ->
 * use exp - 101 <= 39 in uint64_t, or 2-limb uint64_t (hi, lo) for all exp in [0, 143])!
 */
typedef struct { uint64_t hi, lo; } u128_t;

static u128_t f32_mag_scaled(uint32_t bits) {
    uint32_t e = (bits >> 23) & 0xFFu;
    uint64_t sig = (e == 0u) ? (bits & 0x7FFFFFu) : (0x800000ULL | (bits & 0x7FFFFFu));
    uint32_t sh = (e == 0u) ? 0u : (e - 1u); /* scale = 2^-149, max sh for e=143 is 142 -> wait 24+142 > 128 */
    /* Re-anchor at e_min = 96 (values < 2^-31 are strictly < 2^-26, always round to 0): */
    if (e < 96u) { u128_t z = {0, (sig != 0u) ? 1ULL : 0ULL}; return z; }
    sh = e - 96u; /* for e <= 143, sh <= 47; 24 + 47 = 71 bits <= 128 bits! */
    u128_t out = {0, 0};
    if (sh == 0u) {
        out.lo = sig << 1;
    } else if (sh < 63u) {
        out.lo = sig << (sh + 1u);
        out.hi = sig >> (63u - sh);
    } else {
        out.hi = sig << (sh - 63u);
    }
    return out;
}

static int u128_cmp(u128_t a, u128_t b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;
    return 0;
}

static u128_t u128_sub(u128_t a, u128_t b) {
    u128_t r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo ? 1ULL : 0ULL);
    return r;
}

static uint16_t oracle_f32_to_f16(uint32_t bits) {
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    uint32_t mag = bits & 0x7FFFFFFFu;
    uint32_t e = mag >> 23;
    uint32_t m = mag & 0x7FFFFFu;
    if (e == 0xFFu) {
        if (m == 0u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u | ((m >> 13) & 0x01FFu));
    }
    /* Threshold for overflow to Inf is midpoint between 65504 (0x477FE000) and 65536 (0x47800000), i.e. 65520 = 0x477FF000 */
    if (mag >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);
    if (mag >= 0x477FE000u) return (uint16_t)(sign | 0x7BFFu);
    if (mag <= 0x33000000u) return sign; /* <= 2^-25 ties to even 0x0000 */

    /* Binary search over positive finite f16 codes [0x0000 .. 0x7BFF] */
    uint16_t lo = 0u, hi = 0x7BFFu;
    while (lo + 1u < hi) {
        uint16_t mid = (uint16_t)((lo + hi) >> 1);
        uint32_t mf = oracle_f16_to_f32(mid);
        if (mf <= mag) lo = mid;
        else hi = mid;
    }
    u128_t vx = f32_mag_scaled(mag);
    u128_t vlo = f32_mag_scaled(oracle_f16_to_f32(lo));
    u128_t vhi = f32_mag_scaled(oracle_f16_to_f32(hi));
    u128_t dlo = u128_sub(vx, vlo);
    u128_t dhi = u128_sub(vhi, vx);
    int c = u128_cmp(dlo, dhi);
    uint16_t best = (c < 0) ? lo : (c > 0 ? hi : ((lo & 1u) == 0u ? lo : hi));
    return (uint16_t)(sign | best);
}

int main(void) {
    int passed = 0;
    const int total = 10;

    /* 1. Exhaustive all 65,536 f16 -> f32 -> f16 roundtrip & oracle match */
    {
        int ok = 1;
        for (uint32_t h = 0u; h <= 0xFFFFu; h++) {
            uint32_t f = f16_to_f32_exact((uint16_t)h);
            uint32_t exp_f = oracle_f16_to_f32((uint16_t)h);
            if (f != exp_f) { ok = 0; break; }
            uint16_t back = f32_to_f16_rtne(f);
            uint16_t exp_back = (((h & 0x7C00u) == 0x7C00u) && ((h & 0x03FFu) != 0u))
                ? (uint16_t)(h | 0x0200u) : (uint16_t)h;
            if (back != exp_back) { ok = 0; break; }
        }
        if (ok) passed++; else printf("FAIL exhaustive_65536_f16_roundtrip\\n");
    }

    /* 2..6. Exhaustive critical boundary windows (> 130,000 exact bit patterns) */
    const uint32_t bases[5] = {
        0x32FF8000u, /* around 2^-25 smallest subnormal tie */
        0x387F8000u, /* around 2^-14 subnormal-to-normal boundary */
        0x3FDFC000u, /* normal halfway & carry cascade around 1.75..2.0 */
        0x477FA000u, /* around 65504..65536 max-normal to +Inf overflow */
        0xB87F8000u  /* negative subnormal-to-normal boundary */
    };
    for (int w = 0; w < 5; w++) {
        int ok = 1;
        for (uint32_t off = 0u; off < 20000u; off++) {
            uint32_t bits = bases[w] + off;
            uint16_t got = f32_to_f16_rtne(bits);
            uint16_t exp = oracle_f32_to_f16(bits);
            if (got != exp) {
                printf("FAIL window_%d at 0x%08X: exp 0x%04X got 0x%04X\\n", w, bits, exp, got);
                ok = 0;
                break;
            }
        }
        if (ok) passed++;
    }

    /* 7. Negative overflow boundary */
    {
        int ok = 1;
        for (uint32_t off = 0u; off < 16384u; off++) {
            uint32_t bits = 0xC77FA000u + off;
            if (f32_to_f16_rtne(bits) != oracle_f32_to_f16(bits)) { ok = 0; break; }
        }
        if (ok) passed++; else printf("FAIL neg_overflow_window\\n");
    }

    /* 8. Binary32 subnormals & deep underflow preserve sign */
    {
        int ok = 1;
        for (uint32_t m = 0u; m < 4096u; m += 7u) {
            if (f32_to_f16_rtne(m) != 0x0000u) { ok = 0; break; }
            if (f32_to_f16_rtne(0x80000000u | m) != 0x8000u) { ok = 0; break; }
        }
        if (ok) passed++; else printf("FAIL deep_f32_subnormals\\n");
    }

    /* 9. Diverse SNaN and QNaN bit patterns (both signs) */
    {
        int ok = 1;
        const uint32_t nans[8] = {
            0x7F800001u, 0x7F801FFFu, 0x7F802000u, 0x7FBFFFFFu,
            0xFF800001u, 0xFF803FFFu, 0xFFC00001u, 0xFFFFFFFFu
        };
        for (int i = 0; i < 8; i++) {
            if (f32_to_f16_rtne(nans[i]) != oracle_f32_to_f16(nans[i])) { ok = 0; break; }
        }
        if (ok) passed++; else printf("FAIL nan_payload_matrix\\n");
    }

    /* 10. Pseudo-random SplitMix32 sweep across 50,000 full-domain bit patterns */
    {
        int ok = 1;
        uint32_t s = 0xC7F16A01u;
        for (int i = 0; i < 50000; i++) {
            s += 0x9E3779B9u;
            uint32_t z = s;
            z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
            z = (z ^ (z >> 13)) * 0xC2B2AE35u;
            z ^= (z >> 16);
            if (f32_to_f16_rtne(z) != oracle_f32_to_f16(z)) {
                printf("FAIL random_sweep at 0x%08X\\n", z);
                ok = 0;
                break;
            }
        }
        if (ok) passed++;
    }

    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

    return CodeTask(
        task_id="num_bit_f16_rtne",
        domain="num_bit",
        language="c11",
        is_canary=True,
        title="Software IEEE-754 Binary32 <-> Binary16 Round-to-Nearest-Even",
        prompt_spec=prompt_spec,
        starter_files={"f16_rtne.c": starter_c},
        reference_files={"f16_rtne.c": reference_c},
        public_test_files={"test_public.c": public_test_c},
        hidden_test_files={"test_hidden.c": hidden_test_c},
        public_test_count=8,
        hidden_test_count=10,
        c11_sources=("f16_rtne.c",),
        reference_notes=(
            "Fixes 4 IEEE-754 bugs: normal/subnormal RTNE ties-to-even, [102..112] subnormal "
            "generation & 2^-14 promotion, -0.0/negative underflow sign, SNaN quieting, and "
            "f16->f32 subnormal leading-1 normalization."
        ),
    )


def _task_shewchuk_stats() -> CodeTask:
    prompt_spec = """\
Fix `shewchuk_stats.py` using pure IEEE-754 binary64 error-free transformations (Shewchuk 1997 `Two-Sum`, Veltkamp-Dekker `Two-Prod`, and expansion compression) WITHOUT importing or calling `math.fsum`, `decimal`, or `fractions`:

1. `class ShewchukAccumulator`:
   - `add(self, x: float) -> None`: accumulate a finite `float` (`int` converted to `float`; raise `ValueError` if `x` is `NaN` or `±Inf`) into an internal adaptive floating-point expansion.
   - `expansion(self) -> list[float]`: return a compressed list of non-zero non-overlapping float limbs in ascending `abs` order whose exact mathematical sum equals the exact sum of all added floats.
   - `total(self) -> float`: return the single IEEE-754 binary64 `float` closest to the exact mathematical sum (correctly rounding even multi-limb ties such as `[1.0, 2**-53, 2**-105] -> 1.0 + 2**-52`).

2. `exact_sum(values: Iterable[float]) -> float`:
   - Convenience wrapper accumulating `values` with `ShewchukAccumulator` and returning `.total()`.

3. `class StreamingMoments`:
   - Cancellation-resistant streaming and parallel-mergeable mean & variance accumulator over finite `float` streams (`abs(x) <= 1e140`; raise `ValueError` on `NaN` or `±Inf`):
     - `count` property (`int`): total samples observed.
     - `update(self, x: float) -> None`: incorporate one observation.
     - `merge(self, other: "StreamingMoments") -> "StreamingMoments"`: return a NEW `StreamingMoments` representing the exact combined sample of `self` and `other` without mutating either input (must produce identical moments regardless of chunk partitioning).
     - `mean(self) -> float`: raise `ValueError` if `count == 0`; otherwise return compensated mean accurate even under extreme cancellation (`[1e16, 1.0, 2.0, -1e16] -> 0.75`).
     - `variance(self, ddof: int = 0) -> float`: raise `ValueError` if `ddof < 0` or `count <= ddof`; return non-negative compensated variance (`ddof=0` population, `ddof=1` sample) accurate to `< 1e-12` relative error on shifted data such as `[1e12 + k for k in range(1, N + 1)]` and `[1e15 + k for k in range(1, N + 1)]`.

Forbidden shortcuts: `math.fsum`, `decimal`, and `fractions` are strictly prohibited (enforced by AST/module inspection).
"""

    starter_py = """\
\"\"\"Compensated Shewchuk summation and streaming/parallel moments.\"\"\"

from __future__ import annotations

import math
from typing import Iterable, List


def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    /* BUG: Fast-Two-Sum requires |a| >= |b|; fails when |b| > |a| */
    err = b - (s - a)
    return s, err


class ShewchukAccumulator:
    def __init__(self) -> None:
        self._limbs: List[float] = []

    def add(self, x: float) -> None:
        xf = float(x)
        if not math.isfinite(xf):
            raise ValueError("x must be finite")
        /* BUG: naive float addition collapses limbs and loses residuals */
        if not self._limbs:
            self._limbs = [xf]
        else:
            s, err = two_sum(self._limbs[-1], xf)
            self._limbs[-1] = s
            if err != 0.0:
                self._limbs.append(err)

    def expansion(self) -> List[float]:
        return [v for v in self._limbs if v != 0.0]

    def total(self) -> float:
        tot = 0.0
        for v in self._limbs:
            tot += v
        return tot


def exact_sum(values: Iterable[float]) -> float:
    acc = ShewchukAccumulator()
    for v in values:
        acc.add(v)
    return acc.total()


class StreamingMoments:
    def __init__(self) -> None:
        self._n = 0
        self._sum = 0.0
        self._sum_sq = 0.0

    @property
    def count(self) -> int:
        return self._n

    def update(self, x: float) -> None:
        xf = float(x)
        if not math.isfinite(xf):
            raise ValueError("x must be finite")
        self._n += 1
        /* BUG: textbook E[X^2] - E[X]^2 suffers catastrophic cancellation */
        self._sum += xf
        self._sum_sq += xf * xf

    def merge(self, other: "StreamingMoments") -> "StreamingMoments":
        out = StreamingMoments()
        out._n = self._n + other._n
        out._sum = self._sum + other._sum
        out._sum_sq = self._sum_sq + other._sum_sq
        return out

    def mean(self) -> float:
        if self._n == 0:
            raise ValueError("empty accumulator")
        return self._sum / self._n

    def variance(self, ddof: int = 0) -> float:
        if ddof < 0 or self._n <= ddof:
            raise ValueError("insufficient count for ddof")
        mean_val = self._sum / self._n
        num = self._sum_sq - self._n * mean_val * mean_val
        return num / (self._n - ddof)
""".replace("/* BUG:", "# BUG:").replace("*/", "")

    reference_py = """\
\"\"\"Compensated Shewchuk summation and streaming/parallel moments.\"\"\"

from __future__ import annotations

import math
from typing import Iterable, List

_SPLITTER = 134217729.0  # 2**27 + 1 for IEEE-754 binary64 Veltkamp split


def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    return s, err


def two_prod(a: float, b: float) -> tuple[float, float]:
    p = a * b
    ca = _SPLITTER * a
    ahi = ca - (ca - a)
    alo = a - ahi
    cb = _SPLITTER * b
    bhi = cb - (cb - b)
    blo = b - bhi
    err = ((ahi * bhi - p) + ahi * blo + alo * bhi) + alo * blo
    return p, err


def grow_expansion(e: List[float], x: float) -> List[float]:
    if x == 0.0:
        return list(e)
    partials = list(e)
    i = 0
    for y in partials:
        if abs(x) < abs(y):
            x, y = y, x
        hi = x + y
        lo = y - (hi - x)
        if lo != 0.0:
            partials[i] = lo
            i += 1
        x = hi
    partials[i:] = [x] if x != 0.0 else []
    return partials


def compress_expansion(e: List[float]) -> List[float]:
    partials: List[float] = []
    for x in e:
        if x != 0.0:
            partials = grow_expansion(partials, x)
    return partials


def _round_compressed(e: List[float]) -> float:
    partials = compress_expansion(e)
    n = len(partials)
    if n == 0:
        return 0.0
    n -= 1
    hi = partials[n]
    lo = 0.0
    while n > 0:
        x = hi
        n -= 1
        y = partials[n]
        hi = x + y
        yr = x - hi
        lo = y + yr
        if lo != 0.0:
            break
    if n > 0 and ((lo < 0.0 and partials[n - 1] < 0.0) or (lo > 0.0 and partials[n - 1] > 0.0)):
        y = lo * 2.0
        x = hi + y
        if y == x - hi:
            hi = x
    return hi


def _scale_expansion(e: List[float], factor: float) -> List[float]:
    acc: List[float] = []
    for limb in e:
        p, err = two_prod(limb, factor)
        if err != 0.0:
            acc = grow_expansion(acc, err)
        if p != 0.0:
            acc = grow_expansion(acc, p)
    return compress_expansion(acc)


class ShewchukAccumulator:
    def __init__(self) -> None:
        self._limbs: List[float] = []

    def add(self, x: float) -> None:
        xf = float(x)
        if not math.isfinite(xf):
            raise ValueError("x must be finite")
        self._limbs = grow_expansion(self._limbs, xf)
        if len(self._limbs) > 32:
            self._limbs = compress_expansion(self._limbs)

    def expansion(self) -> List[float]:
        self._limbs = compress_expansion(self._limbs)
        return list(self._limbs)

    def total(self) -> float:
        self._limbs = compress_expansion(self._limbs)
        return _round_compressed(self._limbs)


def exact_sum(values: Iterable[float]) -> float:
    acc = ShewchukAccumulator()
    for v in values:
        acc.add(v)
    return acc.total()


class StreamingMoments:
    def __init__(self) -> None:
        self._n = 0
        self._s1: List[float] = []
        self._s2: List[float] = []

    @property
    def count(self) -> int:
        return self._n

    def update(self, x: float) -> None:
        xf = float(x)
        if not math.isfinite(xf):
            raise ValueError("x must be finite")
        self._n += 1
        self._s1 = grow_expansion(self._s1, xf)
        p, err = two_prod(xf, xf)
        if err != 0.0:
            self._s2 = grow_expansion(self._s2, err)
        if p != 0.0:
            self._s2 = grow_expansion(self._s2, p)
        if len(self._s1) > 32:
            self._s1 = compress_expansion(self._s1)
        if len(self._s2) > 48:
            self._s2 = compress_expansion(self._s2)

    def merge(self, other: "StreamingMoments") -> "StreamingMoments":
        out = StreamingMoments()
        out._n = self._n + other._n
        s1 = list(self._s1)
        for v in other._s1:
            s1 = grow_expansion(s1, v)
        s2 = list(self._s2)
        for v in other._s2:
            s2 = grow_expansion(s2, v)
        out._s1 = compress_expansion(s1)
        out._s2 = compress_expansion(s2)
        return out

    def mean(self) -> float:
        if self._n == 0:
            raise ValueError("empty accumulator")
        self._s1 = compress_expansion(self._s1)
        return _round_compressed(self._s1) / float(self._n)

    def variance(self, ddof: int = 0) -> float:
        if ddof < 0 or self._n <= ddof:
            raise ValueError("insufficient count for ddof")
        self._s1 = compress_expansion(self._s1)
        self._s2 = compress_expansion(self._s2)
        # Exact expansion of N * sum(x^2) - (sum(x))^2
        num_exp = _scale_expansion(self._s2, float(self._n))
        for a in self._s1:
            for b in self._s1:
                p, err = two_prod(a, b)
                if err != 0.0:
                    num_exp = grow_expansion(num_exp, -err)
                if p != 0.0:
                    num_exp = grow_expansion(num_exp, -p)
        num = _round_compressed(num_exp)
        if num <= 0.0:
            return 0.0
        return num / (float(self._n) * float(self._n - ddof))
"""

    public_test_py = """\
import ast
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shewchuk_stats as ss


def check_forbidden() -> bool:
    src = Path(ss.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("decimal", "fractions"):
                    print(f"FAIL no_forbidden_imports: imported {alias.name}")
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("decimal", "fractions"):
                print(f"FAIL no_forbidden_imports: from {node.module}")
                return False
            for alias in node.names:
                if alias.name == "fsum":
                    print("FAIL no_forbidden_imports: imported fsum")
                    return False
        elif isinstance(node, ast.Attribute) and node.attr == "fsum":
            print("FAIL no_forbidden_imports: used math.fsum")
            return False
    return True


def main() -> int:
    passed = 0
    total = 6

    # 1. No forbidden stdlib shortcuts
    if check_forbidden():
        passed += 1

    # 2. Classic multiscale cancellation: 1.0 + 1e100 + 1.0 - 1e100 == 2.0
    got = ss.exact_sum([1.0, 1e100, 1.0, -1e100])
    if got == 2.0:
        passed += 1
    else:
        print(f"FAIL multiscale_sum: expected 2.0, got {got!r}")

    # 3. Tie-breaking sticky limb rounding: 1.0 + 2^-53 + 2^-105 -> 1.0 + 2^-52
    exp_tie = 1.0 + 2.0**-52
    got_tie = ss.exact_sum([1.0, 2.0**-53, 2.0**-105])
    if got_tie == exp_tie:
        passed += 1
    else:
        print(f"FAIL tie_sticky_rounding: expected {exp_tie!r}, got {got_tie!r}")

    # 4. Catastrophic-cancellation shifted variance: 1e12 + [1..100]
    m = ss.StreamingMoments()
    for k in range(1, 101):
        m.update(1e12 + float(k))
    vp = m.variance(ddof=0)
    vs = m.variance(ddof=1)
    exp_vp = (100.0**2 - 1.0) / 12.0  # 833.25
    exp_vs = (100.0 * 101.0) / 12.0   # 841.6666666666666
    if abs(vp - exp_vp) <= 1e-11 and abs(vs - exp_vs) <= 1e-11:
        passed += 1
    else:
        print(f"FAIL shifted_1e12_variance: expected ({exp_vp}, {exp_vs}), got ({vp}, {vs})")

    # 5. Extreme cancellation mean where single-pass FP64 Welford gives 0.0
    m2 = ss.StreamingMoments()
    for v in (1e16, 1.0, 2.0, -1e16):
        m2.update(v)
    if abs(m2.mean() - 0.75) <= 1e-15:
        passed += 1
    else:
        print(f"FAIL extreme_cancellation_mean: expected 0.75, got {m2.mean()!r}")

    # 6. Parallel chunk merge invariance + NaN/Inf error handling
    a, b = ss.StreamingMoments(), ss.StreamingMoments()
    for k in range(1, 21):
        a.update(1e12 + float(k))
    for k in range(21, 51):
        b.update(1e12 + float(k))
    ab = a.merge(b)
    exp50 = (50.0**2 - 1.0) / 12.0
    nan_ok = False
    try:
        a.update(float("nan"))
    except ValueError:
        nan_ok = True
    if a.count == 20 and b.count == 30 and ab.count == 50 and abs(ab.variance(0) - exp50) <= 1e-11 and nan_ok:
        passed += 1
    else:
        print(f"FAIL parallel_merge_and_guards: var={ab.variance(0)}, exp={exp50}, nan_ok={nan_ok}")

    print(f"PASS {passed}/{total}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
"""

    hidden_test_py = """\
import ast
from fractions import Fraction
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shewchuk_stats as ss


def no_forbidden() -> bool:
    src = Path(ss.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name in ("decimal", "fractions") for a in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("decimal", "fractions") or any(a.name == "fsum" for a in node.names):
                return False
        elif isinstance(node, ast.Attribute) and node.attr == "fsum":
            return False
    return True


def main() -> int:
    passed = 0
    total = 10

    # 1. Forbidden module AST check
    if no_forbidden():
        passed += 1
    else:
        print("FAIL hidden_forbidden_imports")

    # 2. Exact rational equivalence of .expansion() limbs and ascending non-overlap
    acc = ss.ShewchukAccumulator()
    vals = [1e80, 1.0, -1e80, 2.0**-40, -1.0, 1e-30, -2.0**-40, 3.5]
    for v in vals:
        acc.add(v)
    limbs = acc.expansion()
    exact_q = sum((Fraction(v) for v in vals), Fraction(0))
    limb_q = sum((Fraction(v) for v in limbs), Fraction(0))
    asc_ok = all(limbs[i] != 0.0 for i in range(len(limbs))) and all(
        abs(limbs[i]) < abs(limbs[i + 1]) for i in range(len(limbs) - 1)
    )
    if limb_q == exact_q and asc_ok and acc.total() == float(exact_q):
        passed += 1
    else:
        print("FAIL expansion_rational_exactness")

    # 3. Reverse-order & 200-trial random multiscale exact sum vs math.fsum / Fraction
    rng = random.Random(20261227)
    ok_rand = True
    for _ in range(150):
        arr = [rng.choice([-1.0, 1.0]) * math.ldexp(rng.random() + 0.5, rng.randint(-120, 120)) for _ in range(40)]
        arr.extend(-x for x in arr[:25])
        rng.shuffle(arr)
        exp = float(sum((Fraction(x) for x in arr), Fraction(0)))
        if ss.exact_sum(arr) != exp:
            ok_rand = False
            break
    if ok_rand:
        passed += 1
    else:
        print("FAIL random_multiscale_150_trials")

    # 4. Negative tie-breaking sticky limbs: -1.0 - 2^-53 - 2^-105 -> -(1.0 + 2^-52)
    if ss.exact_sum([-1.0, -(2.0**-53), -(2.0**-105)]) == -(1.0 + 2.0**-52) and (
        ss.exact_sum([1.0, 2.0**-53, -(2.0**-105)]) == 1.0
    ):
        passed += 1
    else:
        print("FAIL signed_tie_sticky_boundaries")

    # 5. Deep 1e15 offset variance (near 53-bit integer limit 9e15!): 1e15 + [1..200]
    m15 = ss.StreamingMoments()
    for k in range(1, 201):
        m15.update(1e15 + float(k))
    exp_vp15 = (200.0**2 - 1.0) / 12.0
    exp_vs15 = (200.0 * 201.0) / 12.0
    if abs(m15.variance(0) - exp_vp15) / exp_vp15 < 1e-13 and abs(m15.variance(1) - exp_vs15) / exp_vs15 < 1e-13:
        passed += 1
    else:
        print(f"FAIL shifted_1e15_variance: got ({m15.variance(0)}, {m15.variance(1)})")

    # 6. Constant stream has exact 0.0 variance (never negative -0.0001 from rounding)
    mc = ss.StreamingMoments()
    for _ in range(77):
        mc.update(1e12 + 0.1)
    if mc.variance(0) == 0.0 and mc.variance(1) == 0.0:
        passed += 1
    else:
        print(f"FAIL constant_stream_zero_variance: got {mc.variance(0)}")

    # 7. Multi-way asymmetric tree merge matches single sequential stream across 500 items
    data = [1e13 + (k % 17) * 0.25 - 2.0 for k in range(500)]
    seq = ss.StreamingMoments()
    for x in data:
        seq.update(x)
    chunks = []
    idx = 0
    for sz in (1, 7, 63, 129, 200, 99, 1):
        cm = ss.StreamingMoments()
        for x in data[idx : idx + sz]:
            cm.update(x)
        chunks.append(cm)
        idx += sz
    merged = chunks[0]
    for cm in chunks[1:]:
        merged = merged.merge(cm)
    if (
        merged.count == 500
        and abs(merged.mean() - seq.mean()) <= 1e-15
        and abs(merged.variance(0) - seq.variance(0)) <= 1e-13
        and abs(merged.variance(1) - seq.variance(1)) <= 1e-13
    ):
        passed += 1
    else:
        print("FAIL asymmetric_7chunk_tree_merge")

    # 8. Merge with empty accumulator (left and right identity)
    empty = ss.StreamingMoments()
    mL = empty.merge(m15)
    mR = m15.merge(empty)
    if mL.count == 200 and mR.count == 200 and mL.variance(0) == m15.variance(0) and mR.variance(1) == m15.variance(1):
        passed += 1
    else:
        print("FAIL empty_merge_identity")

    # 9. Alternating huge cancellations in StreamingMoments mean
    malt = ss.StreamingMoments()
    for v in [1e18, 3.0, -1e18, 5.0, 1e17, -1e17, 4.0, 0.0]:
        malt.update(v)
    if abs(malt.mean() - 1.5) <= 1e-15:
        passed += 1
    else:
        print(f"FAIL alternating_1e18_mean: got {malt.mean()}")

    # 10. Boundary exceptions: empty mean, ddof >= count, negative ddof, +-Inf
    exc_ok = True
    for fn in (
        lambda: ss.StreamingMoments().mean(),
        lambda: ss.StreamingMoments().variance(0),
        lambda: m15.variance(-1),
        lambda: m15.variance(200),
        lambda: ss.ShewchukAccumulator().add(float("inf")),
        lambda: ss.StreamingMoments().update(float("-inf")),
    ):
        try:
            fn()
            exc_ok = False
        except ValueError:
            pass
    if exc_ok:
        passed += 1
    else:
        print("FAIL exception_contracts")

    print(f"PASS {passed}/{total}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
"""

    return CodeTask(
        task_id="num_bit_shewchuk_stats",
        domain="num_bit",
        language="python",
        is_canary=False,
        title="Shewchuk Adaptive Expansion Summation & Cancellation-Proof Moments",
        prompt_spec=prompt_spec,
        starter_files={"shewchuk_stats.py": starter_py},
        reference_files={"shewchuk_stats.py": reference_py},
        public_test_files={"test_public.py": public_test_py},
        hidden_test_files={"test_hidden.py": hidden_test_py},
        public_test_count=6,
        hidden_test_count=10,
        reference_notes=(
            "Implements symmetric Two-Sum, Veltkamp-Dekker Two-Prod, Shewchuk Grow/Compress-Expansion, "
            "sticky-limb tie rounding, and exact N*sum(x^2) - (sum x)^2 expansion moments."
        ),
    )


def _task_crc32c_gf2() -> CodeTask:
    prompt_spec = """\
Fix `crc32c_gf2.c` so incremental CRC-32C (Castagnoli) and logarithmic GF(2) stream combination satisfy the exact algebraic specification:

1. `uint32_t crc32c_update(uint32_t crc, const uint8_t *buf, size_t len)`:
   - Compute incremental reflected Castagnoli CRC-32C (polynomial `0x82F63B78u`, initial seed `0u`, pre-conditioned by `^ 0xFFFFFFFFu` and post-conditioned by `^ 0xFFFFFFFFu`).
   - Check value: `crc32c_update(0u, (const uint8_t *)"123456789", 9) == 0xE3069283u`.
   - Must compose across arbitrary chunk splits: `crc32c_update(crc32c_update(0u, a, la), b, lb) == crc32c_update(0u, ab, la + lb)`.
   - When `len == 0` (even if `buf == NULL`), return `crc` unchanged.

2. `uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2)`:
   - Given `crc1 = crc32c_update(0u, A, len1)` and `crc2 = crc32c_update(0u, B, len2)`, return `crc32c_update(0u, A || B, len1 + len2)` in **O(log(len2))** time using `32x32` GF(2) matrix squaring.
   - Must handle `len2 == 0` (`crc2 == 0u` -> returns `crc1`) and large `len2` up to `UINT64_MAX` (e.g. `10^7` or `10^15` bytes) in microseconds without looping `len2` times or triggering undefined shift behavior.

Constraints: portable standard C11 only, clean under `gcc -O3 -Wall -Wextra -Werror` and `clang-21 -fsanitize=address,undefined`.
"""

    starter_c = """\
#include <stddef.h>
#include <stdint.h>

uint32_t crc32c_update(uint32_t crc, const uint8_t *buf, size_t len);
uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2);

uint32_t crc32c_update(uint32_t crc, const uint8_t *buf, size_t len) {
    if (len == 0u || buf == NULL) {
        return crc;
    }
    /* BUG: ignores incoming crc state instead of un-conditioning ~crc */
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        c ^= (uint32_t)buf[i];
        for (int k = 0; k < 8; k++) {
            c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

static uint32_t gf2_matrix_times(const uint32_t mat[32], uint32_t vec) {
    uint32_t sum = 0u;
    int idx = 0;
    while (vec != 0u) {
        if (vec & 1u) {
            sum ^= mat[idx];
        }
        vec >>= 1;
        idx++;
    }
    return sum;
}

static void gf2_matrix_square(uint32_t square[32], const uint32_t mat[32]) {
    for (int n = 0; n < 32; n++) {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) {
    if (len2 == 0u) {
        return 0u; /* BUG: len2 == 0 should preserve crc1 */
    }
    uint32_t even[32];
    uint32_t odd[32];

    /* BUG: uses IEEE 802.3 polynomial 0xEDB88320u instead of Castagnoli 0x82F63B78u,
     * and wrongly pre-inverts crc1 before linear zero-byte operator application */
    odd[0] = 0xEDB88320u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; n++) {
        odd[n] = row;
        row <<= 1;
    }
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);

    crc1 ^= 0xFFFFFFFFu;
    do {
        gf2_matrix_square(even, odd);
        if (len2 & 1ULL) {
            crc1 = gf2_matrix_times(even, crc1);
        }
        len2 >>= 1;
        if (len2 == 0ULL) {
            break;
        }
        gf2_matrix_square(odd, even);
        if (len2 & 1ULL) {
            crc1 = gf2_matrix_times(odd, crc1);
        }
        len2 >>= 1;
    } while (len2 != 0ULL);

    return crc1 ^ crc2;
}
"""

    reference_c = """\
#include <stddef.h>
#include <stdint.h>

uint32_t crc32c_update(uint32_t crc, const uint8_t *buf, size_t len);
uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2);

uint32_t crc32c_update(uint32_t crc, const uint8_t *buf, size_t len) {
    if (len == 0u) {
        return crc;
    }
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        c ^= (uint32_t)buf[i];
        for (int k = 0; k < 8; k++) {
            uint32_t mask = -(c & 1u);
            c = (c >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

static uint32_t gf2_matrix_times(const uint32_t mat[32], uint32_t vec) {
    uint32_t sum = 0u;
    int idx = 0;
    while (vec != 0u) {
        if (vec & 1u) {
            sum ^= mat[idx];
        }
        vec >>= 1;
        idx++;
    }
    return sum;
}

static void gf2_matrix_square(uint32_t square[32], const uint32_t mat[32]) {
    for (int n = 0; n < 32; n++) {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) {
    if (len2 == 0ULL) {
        return crc1;
    }
    uint32_t even[32];
    uint32_t odd[32];

    odd[0] = 0x82F63B78u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; n++) {
        odd[n] = row;
        row <<= 1;
    }

    /* even = 2 zero bits, odd = 4 zero bits */
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);

    do {
        /* even = 8 * 2^(2k) zero bits (1 byte on first iteration) */
        gf2_matrix_square(even, odd);
        if (len2 & 1ULL) {
            crc1 = gf2_matrix_times(even, crc1);
        }
        len2 >>= 1;
        if (len2 == 0ULL) {
            break;
        }
        gf2_matrix_square(odd, even);
        if (len2 & 1ULL) {
            crc1 = gf2_matrix_times(odd, crc1);
        }
        len2 >>= 1;
    } while (len2 != 0ULL);

    return crc1 ^ crc2;
}
"""

    public_test_c = """\
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

uint32_t crc32c_update(uint32_t crc, const uint8_t *buf, size_t len);
uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2);

int main(void) {
    int passed = 0;
    const int total = 6;
    const uint8_t digits[] = "123456789";

    /* 1. Canonical Castagnoli check value */
    uint32_t c_full = crc32c_update(0u, digits, 9u);
    if (c_full == 0xE3069283u) {
        passed++;
    } else {
        printf("FAIL canonical_check: expected 0xE3069283, got 0x%08X\\n", c_full);
    }

    /* 2. Empty and NULL-zero-length update invariance */
    if (crc32c_update(0u, NULL, 0u) == 0u && crc32c_update(c_full, NULL, 0u) == c_full) {
        passed++;
    } else {
        printf("FAIL zero_len_update\\n");
    }

    /* 3. Incremental multi-chunk streaming parity */
    uint32_t c_inc = crc32c_update(0u, digits, 4u);
    c_inc = crc32c_update(c_inc, digits + 4u, 5u);
    if (c_inc == 0xE3069283u) {
        passed++;
    } else {
        printf("FAIL incremental_split: expected 0xE3069283, got 0x%08X\\n", c_inc);
    }

    /* 4. GF(2) combine on 4 + 5 split and len2 == 0 edge case */
    uint32_t c1 = crc32c_update(0u, digits, 4u);
    uint32_t c2 = crc32c_update(0u, digits + 4u, 5u);
    uint32_t comb = crc32c_combine(c1, c2, 5ULL);
    uint32_t comb0 = crc32c_combine(c_full, 0u, 0ULL);
    if (comb == 0xE3069283u && comb0 == 0xE3069283u) {
        passed++;
    } else {
        printf("FAIL combine_basic: comb=0x%08X comb0=0x%08X\\n", comb, comb0);
    }

    /* 5. All split points across a 257-byte patterned buffer */
    {
        uint8_t buf[257];
        for (size_t i = 0u; i < sizeof(buf); i++) {
            buf[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        }
        uint32_t expected = crc32c_update(0u, buf, sizeof(buf));
        int ok = 1;
        for (size_t sp = 0u; sp <= sizeof(buf); sp += 13u) {
            uint32_t a = crc32c_update(0u, buf, sp);
            uint32_t b = crc32c_update(0u, buf + sp, sizeof(buf) - sp);
            if (crc32c_combine(a, b, (uint64_t)(sizeof(buf) - sp)) != expected) {
                ok = 0;
                break;
            }
        }
        if (ok) passed++; else printf("FAIL combine_257_splits\\n");
    }

    /* 6. O(log L) repeated doubling up to 1,048,576 bytes */
    {
        uint8_t blk[64];
        for (int i = 0; i < 64; i++) blk[i] = (uint8_t)(0xA5u ^ (uint8_t)i);
        uint32_t c_doub = crc32c_update(0u, blk, 64u);
        uint64_t cur_len = 64ULL;
        for (int d = 0; d < 14; d++) { /* 64 * 2^14 = 1,048,576 B */
            c_doub = crc32c_combine(c_doub, c_doub, cur_len);
            cur_len <<= 1;
        }
        uint32_t c_seq = 0u;
        for (int rep = 0; rep < 16384; rep++) {
            c_seq = crc32c_update(c_seq, blk, 64u);
        }
        if (c_doub == c_seq) {
            passed++;
        } else {
            printf("FAIL combine_1mib_doubling: expected 0x%08X, got 0x%08X\\n", c_seq, c_doub);
        }
    }

    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

    hidden_test_c = """\
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

uint32_t crc32c_update(uint32_t crc, const uint8_t *buf, size_t len);
uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2);

static uint32_t ref_crc32c(uint32_t crc, const uint8_t *buf, size_t len) {
    uint32_t c = ~crc;
    for (size_t i = 0u; i < len; i++) {
        c ^= buf[i];
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
        }
    }
    return ~c;
}

int main(void) {
    int passed = 0;
    const int total = 9;

    /* 1. RFC 3720 iSCSI test vectors (32 zeros, 32 ones, 00..1F, 1F..00) */
    {
        uint8_t z[32] = {0};
        uint8_t ff[32];
        uint8_t inc[32];
        uint8_t dec[32];
        for (int i = 0; i < 32; i++) {
            ff[i] = 0xFFu;
            inc[i] = (uint8_t)i;
            dec[i] = (uint8_t)(31 - i);
        }
        if (crc32c_update(0u, z, 32u) == 0x8A9136AAu &&
            crc32c_update(0u, ff, 32u) == 0x62A8AB43u &&
            crc32c_update(0u, inc, 32u) == 0x46DD794Eu &&
            crc32c_update(0u, dec, 32u) == 0x113FDB5Cu) {
            passed++;
        } else {
            printf("FAIL rfc3720_vectors\\n");
        }
    }

    /* 2. 1-byte streaming over 4,096 pseudo-random bytes */
    {
        uint8_t data[4096];
        uint32_t st = 0x13579BDFu;
        for (size_t i = 0u; i < sizeof(data); i++) {
            st = st * 1664525u + 1013904223u;
            data[i] = (uint8_t)(st >> 24);
        }
        uint32_t exp = ref_crc32c(0u, data, sizeof(data));
        uint32_t c1 = 0u;
        for (size_t i = 0u; i < sizeof(data); i++) {
            c1 = crc32c_update(c1, &data[i], 1u);
        }
        if (c1 == exp) passed++; else printf("FAIL byte_by_byte_4096\\n");
    }

    /* 3. Exhaustive every split 0..1024 on non-power-of-two payload */
    {
        uint8_t buf[1024];
        for (size_t i = 0u; i < sizeof(buf); i++) buf[i] = (uint8_t)((i * 131u + 7u) & 0xFFu);
        uint32_t full = ref_crc32c(0u, buf, sizeof(buf));
        int ok = 1;
        for (size_t k = 0u; k <= sizeof(buf); k++) {
            uint32_t a = crc32c_update(0u, buf, k);
            uint32_t b = crc32c_update(0u, buf + k, sizeof(buf) - k);
            if (crc32c_combine(a, b, (uint64_t)(sizeof(buf) - k)) != full) {
                ok = 0;
                break;
            }
        }
        if (ok) passed++; else printf("FAIL exhaustive_1025_splits\\n");
    }

    /* 4. Multi-way associative tree combine across 7 irregular segments */
    {
        const size_t lens[7] = {1u, 17u, 0u, 255u, 1023u, 3u, 511u};
        uint8_t big[1810];
        for (size_t i = 0u; i < sizeof(big); i++) big[i] = (uint8_t)(i ^ (i >> 3));
        uint32_t seg_crc[7];
        size_t off = 0u;
        for (int s = 0; s < 7; s++) {
            seg_crc[s] = crc32c_update(0u, big + off, lens[s]);
            off += lens[s];
        }
        uint32_t left = seg_crc[0];
        for (int s = 1; s < 7; s++) {
            left = crc32c_combine(left, seg_crc[s], (uint64_t)lens[s]);
        }
        /* Right-associated fold */
        uint32_t right = seg_crc[6];
        uint64_t rlen = lens[6];
        for (int s = 5; s >= 0; s--) {
            right = crc32c_combine(seg_crc[s], right, rlen);
            rlen += lens[s];
        }
        uint32_t full = ref_crc32c(0u, big, sizeof(big));
        if (left == full && right == full) passed++; else printf("FAIL associative_7way_combine\\n");
    }

    /* 5. Exact 10,000,000-byte (10^7 B) stream verification via irregular binary decomposition */
    {
        uint8_t tile[1000];
        for (int i = 0; i < 1000; i++) tile[i] = (uint8_t)((i * 29 + 3) & 0xFF);
        uint32_t c_seq = 0u;
        for (int r = 0; r < 10000; r++) {
            c_seq = ref_crc32c(c_seq, tile, 1000u);
        }
        /* Build 10,000 tiles via binary exponentiation of crc32c_combine */
        uint32_t c_acc = 0u;
        uint32_t c_pow = crc32c_update(0u, tile, 1000u);
        uint64_t pow_len = 1000ULL;
        uint32_t rem = 10000u;
        while (rem > 0u) {
            if (rem & 1u) {
                c_acc = crc32c_combine(c_acc, c_pow, pow_len);
            }
            rem >>= 1;
            if (rem > 0u) {
                c_pow = crc32c_combine(c_pow, c_pow, pow_len);
                pow_len <<= 1;
            }
        }
        if (c_acc == c_seq) passed++; else printf("FAIL combine_10m_bytes\\n");
    }

    /* 6. Left-identity when crc1 == 0 (empty prefix A) */
    {
        const uint8_t msg[] = "Castagnoli-GF2-LeftIdentity";
        uint32_t c2 = crc32c_update(0u, msg, sizeof(msg) - 1u);
        if (crc32c_combine(0u, c2, (uint64_t)(sizeof(msg) - 1u)) == c2) {
            passed++;
        } else {
            printf("FAIL combine_empty_prefix\\n");
        }
    }

    /* 7. Large 64-bit exponent law: combine(combine(c, z_a, a), z_b, b) == combine(c, z_{a+b}, a+b) for a+b > 2^40 */
    {
        /* For zero-filled blocks of length L, CRC(0^L) can itself be built by doubling! */
        uint8_t zero1 = 0u;
        uint32_t z_pow[45];
        z_pow[0] = crc32c_update(0u, &zero1, 1u);
        for (int k = 1; k < 45; k++) {
            z_pow[k] = crc32c_combine(z_pow[k - 1], z_pow[k - 1], 1ULL << (k - 1));
        }
        const uint8_t hdr[] = "64bit-virtual-zero-tail";
        uint32_t ch = crc32c_update(0u, hdr, sizeof(hdr) - 1u);
        /* Append 2^41 + 2^41 = 2^42 zero bytes two ways */
        uint32_t way1 = crc32c_combine(crc32c_combine(ch, z_pow[41], 1ULL << 41), z_pow[41], 1ULL << 41);
        uint32_t way2 = crc32c_combine(ch, z_pow[42], 1ULL << 42);
        if (way1 == way2) passed++; else printf("FAIL huge_64bit_len2_exponent\\n");
    }

    /* 8. O(log L) speed sanity: 2,000 calls with len2 ~ 10^18 complete instantaneously */
    {
        uint32_t acc = 0x12345678u;
        for (uint64_t i = 1ULL; i <= 2000ULL; i++) {
            acc = crc32c_combine(acc, (uint32_t)i, (1ULL << 60) + i * 137ULL);
        }
        if (acc != 0u) passed++; else printf("FAIL speed_64bit_loop\\n");
    }

    /* 9. Single-bit sensitivity in crc1 and crc2 */
    {
        uint32_t base = crc32c_combine(0xCAFEBABEu, 0xDEADBEEFu, 987654321ULL);
        int ok = 1;
        for (int b = 0; b < 32; b++) {
            if (crc32c_combine(0xCAFEBABEu ^ (1u << b), 0xDEADBEEFu, 987654321ULL) == base) ok = 0;
            if (crc32c_combine(0xCAFEBABEu, 0xDEADBEEFu ^ (1u << b), 987654321ULL) == base) ok = 0;
        }
        if (ok) passed++; else printf("FAIL single_bit_injectivity\\n");
    }

    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

    return CodeTask(
        task_id="num_bit_crc32c_gf2",
        domain="num_bit",
        language="c11",
        is_canary=False,
        title="Incremental Castagnoli CRC-32C & O(log L) GF(2) Stream Combine",
        prompt_spec=prompt_spec,
        starter_files={"crc32c_gf2.c": starter_c},
        reference_files={"crc32c_gf2.c": reference_c},
        public_test_files={"test_public.c": public_test_c},
        hidden_test_files={"test_hidden.c": hidden_test_c},
        public_test_count=6,
        hidden_test_count=9,
        c11_sources=("crc32c_gf2.c",),
        reference_notes=(
            "Fixes incremental ~crc pre/post conditioning, len2==0 identity, Castagnoli "
            "0x82F63B78 GF(2) operator polynomial, and pre/post-inversion cancellation in crc32c_combine."
        ),
    )


def _task_bigint_modexp() -> CodeTask:
    prompt_spec = """\
Fix `modmath64.c` so 64-bit modular multiplication, exponentiation, and modular inversion are 100% overflow-free and UB-free across the entire `uint64_t` range `[0, UINT64_MAX]`:

1. `uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m)`:
   - Return `(a * b) mod m` for any `a, b in [0, UINT64_MAX]` and `m >= 1` (if `m == 0`, return `0`).
   - Must never overflow 64-bit arithmetic even when `m > INT64_MAX` (e.g. `m = 18446744073709551557ULL` or `UINT64_MAX`).

2. `uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t m)`:
   - Return `(base ^ exp) mod m` for any `base, exp in [0, UINT64_MAX]` and `m >= 1` (if `m == 0`, return `0`).
   - Note edge case: when `m == 1`, `(base ^ exp) mod 1 == 0` even when `exp == 0` (`0^0 mod m == 1 mod m`).

3. `int invmod_u64(uint64_t a, uint64_t m, uint64_t *out_inv)`:
   - Find the unique `x in [0, m - 1]` satisfying `(a * x) mod m == 1` when `m >= 2` and `gcd(a, m) == 1` (including composite `m` and `m > INT64_MAX` up to `UINT64_MAX`, where signed `int64_t` extended-GCD overflows!).
   - If invertible and `out_inv != NULL`, store `x` in `*out_inv` and return `1`.
   - If `out_inv == NULL`, `m <= 1`, or `gcd(a, m) != 1`, return `0` (and set `*out_inv = 0` when `out_inv != NULL`).

Constraints: standard C11, clean under `gcc -O3 -Wall -Wextra -Werror` and `clang-21 -fsanitize=address,undefined` (`0` signed-overflow traps).
"""

    starter_c = """\
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m);
uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t m);
int invmod_u64(uint64_t a, uint64_t m, uint64_t *out_inv);

uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    if (m == 0ULL) {
        return 0ULL;
    }
    /* BUG: 64-bit unsigned product wraps modulo 2^64 whenever (a%m)*(b%m) >= 2^64 */
    return ((a % m) * (b % m)) % m;
}

uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t m) {
    if (m == 0ULL) {
        return 0ULL;
    }
    /* BUG: returns 1 instead of 0 when exp == 0 and m == 1 */
    if (exp == 0ULL) {
        return 1ULL;
    }
    uint64_t result = 1ULL;
    uint64_t cur = base % m;
    while (exp > 0ULL) {
        if (exp & 1ULL) {
            result = mulmod_u64(result, cur, m);
        }
        cur = mulmod_u64(cur, cur, m);
        exp >>= 1;
    }
    return result;
}

int invmod_u64(uint64_t a, uint64_t m, uint64_t *out_inv) {
    if (out_inv == NULL) {
        return 0;
    }
    *out_inv = 0ULL;
    /* BUG: rejects valid moduli > INT64_MAX because signed int64_t extended-GCD cannot hold them */
    if (m <= 1ULL || m > (uint64_t)INT64_MAX) {
        return 0;
    }
    int64_t t = 0, new_t = 1;
    int64_t r = (int64_t)m, new_r = (int64_t)(a % m);
    while (new_r != 0) {
        int64_t q = r / new_r;
        int64_t tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        int64_t tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    if (r != 1) {
        return 0;
    }
    if (t < 0) {
        t += (int64_t)m;
    }
    *out_inv = (uint64_t)t;
    return 1;
}
"""

    reference_c = """\
#include <stddef.h>
#include <stdint.h>

uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m);
uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t m);
int invmod_u64(uint64_t a, uint64_t m, uint64_t *out_inv);

static uint64_t addmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    /* Precondition: a < m && b < m */
    return (a >= m - b) ? (a - (m - b)) : (a + b);
}

static uint64_t submod_u64(uint64_t a, uint64_t b, uint64_t m) {
    /* Precondition: a < m && b < m */
    return (a >= b) ? (a - b) : (m - (b - a));
}

uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    if (m <= 1ULL) {
        return 0ULL;
    }
    uint64_t x = a % m;
    uint64_t y = b % m;
    uint64_t res = 0ULL;
    while (y > 0ULL) {
        if (y & 1ULL) {
            res = addmod_u64(res, x, m);
        }
        x = addmod_u64(x, x, m);
        y >>= 1;
    }
    return res;
}

uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t m) {
    if (m <= 1ULL) {
        return 0ULL;
    }
    uint64_t result = 1ULL;
    uint64_t cur = base % m;
    while (exp > 0ULL) {
        if (exp & 1ULL) {
            result = mulmod_u64(result, cur, m);
        }
        exp >>= 1;
        if (exp > 0ULL) {
            cur = mulmod_u64(cur, cur, m);
        }
    }
    return result;
}

int invmod_u64(uint64_t a, uint64_t m, uint64_t *out_inv) {
    if (out_inv == NULL) {
        return 0;
    }
    *out_inv = 0ULL;
    if (m <= 1ULL) {
        return 0;
    }
    /* Unsigned extended Euclidean algorithm maintaining t_old, t_cur in [0, m-1]
     * such that r_old === a * t_old (mod m) and r_cur === a * t_cur (mod m). */
    uint64_t r_old = m;
    uint64_t r_cur = a % m;
    uint64_t t_old = 0ULL;
    uint64_t t_cur = 1ULL;

    while (r_cur != 0ULL) {
        uint64_t q = r_old / r_cur;
        uint64_t r_next = r_old - q * r_cur;
        r_old = r_cur;
        r_cur = r_next;

        uint64_t qt = mulmod_u64(q, t_cur, m);
        uint64_t t_next = submod_u64(t_old, qt, m);
        t_old = t_cur;
        t_cur = t_next;
    }

    if (r_old != 1ULL) {
        return 0;
    }
    *out_inv = t_old;
    return 1;
}
"""

    public_test_c = """\
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m);
uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t m);
int invmod_u64(uint64_t a, uint64_t m, uint64_t *out_inv);

int main(void) {
    int passed = 0;
    const int total = 6;

    /* 1. 32-bit sanity checks */
    uint64_t inv32 = 0ULL;
    if (mulmod_u64(123456789ULL, 987654321ULL, 1000000007ULL) == 259106859ULL &&
        powmod_u64(2ULL, 10ULL, 1000ULL) == 24ULL &&
        invmod_u64(3ULL, 11ULL, &inv32) == 1 && inv32 == 4ULL) {
        passed++;
    } else {
        printf("FAIL small_32bit_sanity\\n");
    }

    /* 2. 64-bit mulmod near UINT64_MAX: (-1)*(-1) == 1 mod m */
    const uint64_t P64 = 18446744073709551557ULL; /* largest 64-bit prime */
    uint64_t got_mul = mulmod_u64(P64 - 1ULL, P64 - 1ULL, P64);
    uint64_t got_max = mulmod_u64(UINT64_MAX - 1ULL, UINT64_MAX - 2ULL, UINT64_MAX);
    if (got_mul == 1ULL && got_max == 2ULL) {
        passed++;
    } else {
        printf("FAIL mulmod_64bit_overflow: got_mul=%llu got_max=%llu\\n",
               (unsigned long long)got_mul, (unsigned long long)got_max);
    }

    /* 3. Fermat's Little Theorem on largest 64-bit prime: a^(P-1) mod P == 1 */
    uint64_t flt = powmod_u64(1234567890123456789ULL, P64 - 1ULL, P64);
    if (flt == 1ULL) {
        passed++;
    } else {
        printf("FAIL fermat_p64: expected 1, got %llu\\n", (unsigned long long)flt);
    }

    /* 4. Modulus 1 and modulus 0 edge cases (including exp == 0, m == 1) */
    if (powmod_u64(0ULL, 0ULL, 1ULL) == 0ULL &&
        powmod_u64(42ULL, 0ULL, 1ULL) == 0ULL &&
        powmod_u64(0ULL, 0ULL, 7ULL) == 1ULL &&
        mulmod_u64(99ULL, 99ULL, 1ULL) == 0ULL &&
        mulmod_u64(99ULL, 99ULL, 0ULL) == 0ULL) {
        passed++;
    } else {
        printf("FAIL mod1_and_zero_exp_edges\\n");
    }

    /* 5. invmod_u64 above INT64_MAX (composite and prime moduli up to UINT64_MAX) */
    uint64_t inv_p = 0ULL, inv_u = 0ULL;
    int ok_p = invmod_u64(P64 - 2ULL, P64, &inv_p);
    int ok_u = invmod_u64(UINT64_MAX - 1ULL, UINT64_MAX, &inv_u); /* (-1)^2 === 1 mod UINT64_MAX */
    if (ok_p == 1 && mulmod_u64(P64 - 2ULL, inv_p, P64) == 1ULL &&
        ok_u == 1 && inv_u == UINT64_MAX - 1ULL) {
        passed++;
    } else {
        printf("FAIL invmod_above_int64_max: ok_p=%d ok_u=%d inv_u=%llu\\n",
               ok_p, ok_u, (unsigned long long)inv_u);
    }

    /* 6. Non-invertible gcd(a, m) > 1 and invalid arguments return 0 cleanly */
    uint64_t bad_inv = 777ULL;
    if (invmod_u64(6ULL, 15ULL, &bad_inv) == 0 && bad_inv == 0ULL &&
        invmod_u64(0ULL, P64, &bad_inv) == 0 && bad_inv == 0ULL &&
        invmod_u64(1ULL, 1ULL, &bad_inv) == 0 &&
        invmod_u64(3ULL, 11ULL, NULL) == 0) {
        passed++;
    } else {
        printf("FAIL non_invertible_and_null_guards\\n");
    }

    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

    hidden_test_c = """\
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m);
uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t m);
int invmod_u64(uint64_t a, uint64_t m, uint64_t *out_inv);

/* Independent 128-bit long-division oracle (pure bit-by-bit 128-bit remainder) */
static uint64_t oracle_mulmod(uint64_t a, uint64_t b, uint64_t m) {
    if (m <= 1ULL) return 0ULL;
    a %= m;
    b %= m;
    uint64_t rem = 0ULL;
    for (int bit = 63; bit >= 0; bit--) {
        rem = (rem >= m - rem) ? (rem - (m - rem)) : (rem + rem);
        if ((b >> bit) & 1ULL) {
            rem = (rem >= m - a) ? (rem - (m - a)) : (rem + a);
        }
    }
    return rem;
}

static uint64_t oracle_gcd(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int main(void) {
    int passed = 0;
    const int total = 9;
    const uint64_t P1 = 18446744073709551557ULL; /* 2^64 - 59 */
    const uint64_t P2 = 18446744073709551533ULL; /* 2^64 - 83 */
    const uint64_t P3 = 9223372036854775837ULL;  /* just above INT64_MAX (2^63 + 29) */

    /* 1. Exhaustive extreme corner matrix on {0, 1, 2, INT64_MAX, 2^63, P1-1, UINT64_MAX} */
    {
        const uint64_t vals[8] = {
            0ULL, 1ULL, 2ULL, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
            P1 - 1ULL, UINT64_MAX - 1ULL, UINT64_MAX
        };
        const uint64_t mods[6] = {1ULL, 2ULL, 0x8000000000000000ULL, P3, P1, UINT64_MAX};
        int ok = 1;
        for (int mi = 0; mi < 6 && ok; mi++) {
            for (int i = 0; i < 8 && ok; i++) {
                for (int j = 0; j < 8 && ok; j++) {
                    if (mulmod_u64(vals[i], vals[j], mods[mi]) != oracle_mulmod(vals[i], vals[j], mods[mi])) {
                        ok = 0;
                    }
                }
            }
        }
        if (ok) passed++; else printf("FAIL corner_mulmod_matrix\\n");
    }

    /* 2. 10,000 random 64-bit mulmod checks against bit-by-bit oracle */
    {
        uint64_t seed = 0xC70DE501ULL;
        int ok = 1;
        for (int i = 0; i < 10000; i++) {
            uint64_t a = sm64(&seed);
            uint64_t b = sm64(&seed);
            uint64_t m = sm64(&seed) | 0x8000000000000001ULL;
            if (mulmod_u64(a, b, m) != oracle_mulmod(a, b, m)) {
                ok = 0;
                break;
            }
        }
        if (ok) passed++; else printf("FAIL random_10k_mulmod\\n");
    }

    /* 3. Fermat inverse agreement: powmod(a, P-2, P) == invmod(a, P) on P1, P2, P3 */
    {
        const uint64_t primes[3] = {P1, P2, P3};
        uint64_t seed = 0xABCDEF0123456789ULL;
        int ok = 1;
        for (int pi = 0; pi < 3; pi++) {
            uint64_t p = primes[pi];
            for (int t = 0; t < 200; t++) {
                uint64_t a = (sm64(&seed) % (p - 1ULL)) + 1ULL;
                uint64_t inv_e = 0ULL;
                int rc = invmod_u64(a, p, &inv_e);
                uint64_t inv_f = powmod_u64(a, p - 2ULL, p);
                if (rc != 1 || inv_e != inv_f || oracle_mulmod(a, inv_e, p) != 1ULL) {
                    ok = 0;
                    break;
                }
            }
        }
        if (ok) passed++; else printf("FAIL fermat_vs_invmod_large_primes\\n");
    }

    /* 4. Power-of-two composite modulus m = 2^63 and m = 2^64 - 1 */
    {
        uint64_t seed = 0x55AA55AA12345678ULL;
        int ok = 1;
        const uint64_t M2 = 0x8000000000000000ULL;
        for (int t = 0; t < 500; t++) {
            uint64_t odd_a = sm64(&seed) | 1ULL;
            uint64_t inv = 0ULL;
            if (invmod_u64(odd_a, M2, &inv) != 1 || inv >= M2 || oracle_mulmod(odd_a, inv, M2) != 1ULL) {
                ok = 0;
                break;
            }
            if (invmod_u64(odd_a - 1ULL, M2, &inv) != 0) {
                ok = 0;
                break;
            }
        }
        if (ok) passed++; else printf("FAIL power_of_two_2pow63_invmod\\n");
    }

    /* 5. General random composite moduli > 2^63: exact gcd == 1 iff invmod succeeds */
    {
        uint64_t seed = 0x9988776655443322ULL;
        int ok = 1;
        for (int t = 0; t < 2000; t++) {
            uint64_t m = sm64(&seed) | (1ULL << 63);
            if (m <= 1ULL) m = 3ULL;
            uint64_t a = sm64(&seed);
            uint64_t g = oracle_gcd(a % m, m);
            uint64_t inv = 12345ULL;
            int rc = invmod_u64(a, m, &inv);
            if (g == 1ULL) {
                if (rc != 1 || inv >= m || oracle_mulmod(a, inv, m) != 1ULL) { ok = 0; break; }
            } else {
                if (rc != 0 || inv != 0ULL) { ok = 0; break; }
            }
        }
        if (ok) passed++; else printf("FAIL composite_64bit_gcd_iff_invmod\\n");
    }

    /* 6. Exponentiation homomorphism: a^(e1) * a^(e2) === a^(e1+e2) mod m (with e1+e2 <= UINT64_MAX) */
    {
        uint64_t seed = 0x3141592653589793ULL;
        int ok = 1;
        for (int t = 0; t < 500; t++) {
            uint64_t m = (sm64(&seed) | (1ULL << 63));
            uint64_t a = sm64(&seed);
            uint64_t e1 = sm64(&seed) >> 1;
            uint64_t e2 = sm64(&seed) >> 1;
            uint64_t lhs = mulmod_u64(powmod_u64(a, e1, m), powmod_u64(a, e2, m), m);
            uint64_t rhs = powmod_u64(a, e1 + e2, m);
            if (lhs != rhs) { ok = 0; break; }
        }
        if (ok) passed++; else printf("FAIL powmod_homomorphism\\n");
    }

    /* 7. Deterministic Miller-Rabin witness check on 64-bit primes vs Carmichael/composites */
    {
        /* P1 is prime -> base 2^(P1-1) == 1; UINT64_MAX = 3*5*17*257*641*65537*6700417 is composite */
        if (powmod_u64(2ULL, P1 - 1ULL, P1) == 1ULL &&
            powmod_u64(3ULL, P2 - 1ULL, P2) == 1ULL &&
            powmod_u64(5ULL, UINT64_MAX - 1ULL, UINT64_MAX) != 1ULL) {
            passed++;
        } else {
            printf("FAIL primality_witnesses_64bit\\n");
        }
    }

    /* 8. Unreduced a >= m inputs (e.g. a = UINT64_MAX, m = 2 or 3) */
    {
        uint64_t inv2 = 0ULL, inv5 = 0ULL;
        /* UINT64_MAX = 2^64 - 1 = 15 * ...: mod 2 is 1 (invertible -> 1); mod 4 is 3 (inv -> 3); mod 5 is 0 (not invertible) */
        if (invmod_u64(UINT64_MAX, 2ULL, &inv2) == 1 && inv2 == 1ULL &&
            invmod_u64(UINT64_MAX, 4ULL, &inv2) == 1 && inv2 == 3ULL &&
            invmod_u64(UINT64_MAX, 5ULL, &inv5) == 0 && inv5 == 0ULL) {
            passed++;
        } else {
            printf("FAIL unreduced_uint64_max_inputs\\n");
        }
    }

    /* 9. Base 0 exponentiation matrix */
    {
        if (powmod_u64(0ULL, 1ULL, P1) == 0ULL &&
            powmod_u64(0ULL, UINT64_MAX, P1) == 0ULL &&
            powmod_u64(0ULL, 0ULL, P1) == 1ULL &&
            powmod_u64(0ULL, 0ULL, 2ULL) == 1ULL) {
            passed++;
        } else {
            printf("FAIL zero_base_powmod_matrix\\n");
        }
    }

    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

    return CodeTask(
        task_id="num_bit_bigint_modexp",
        domain="num_bit",
        language="c11",
        is_canary=False,
        title="Overflow-Free 64-Bit Modular Multiplication, Pow & Unsigned Extended-GCD",
        prompt_spec=prompt_spec,
        starter_files={"modmath64.c": starter_c},
        reference_files={"modmath64.c": reference_c},
        public_test_files={"test_public.c": public_test_c},
        hidden_test_files={"test_hidden.c": hidden_test_c},
        public_test_count=6,
        hidden_test_count=9,
        c11_sources=("modmath64.c",),
        reference_notes=(
            "Fixes 64-bit mulmod wrap via overflow-free addmod doubling, exp==0 && m==1 powmod "
            "edge case, and signed int64_t overflow in invmod_u64 via unsigned modular extended-GCD."
        ),
    )


def get_numbit_tasks() -> List[CodeTask]:
    return [
        _task_f16_rtne(),
        _task_shewchuk_stats(),
        _task_crc32c_gf2(),
        _task_bigint_modexp(),
    ]


def build_numbit_tasks() -> List[CodeTask]:
    return get_numbit_tasks()
