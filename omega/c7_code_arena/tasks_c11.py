"""Domain 1 (c11_mem) and Domain 2 (c11_algo) C11 tasks for C7-CODE Arena.

Exports get_c11_tasks() -> list[CodeTask] (8 tasks total; 2 calibration canaries:
c11_mem_tlv_parser and c11_algo_robin_hood_ht).
"""

from __future__ import annotations

from typing import List, Tuple

try:
    from schema import CodeTask
except ImportError:
    from .schema import CodeTask


# ============================================================================
# Task 1: c11_mem_tlv_parser (Domain: c11_mem, Canary: True)
# ============================================================================

_TLV_H = r"""#ifndef C7_TLV_H
#define C7_TLV_H

#include <stddef.h>
#include <stdint.h>

#define TLV_FLAG_CONTAINER 0x01u
#define TLV_MAX_DEPTH      8u

#define TLV_OK         0
#define TLV_ERR_ARG   -1
#define TLV_ERR_TRUNC -2
#define TLV_ERR_FLAGS -3
#define TLV_ERR_DEPTH -4
#define TLV_ERR_CB    -5

typedef int (*tlv_visit_fn)(uint8_t tag,
                            uint8_t flags,
                            uint32_t depth,
                            const uint8_t *val,
                            size_t val_len,
                            void *user);

int tlv_scan(const uint8_t *buf,
             size_t buf_len,
             tlv_visit_fn cb,
             void *user,
             size_t *out_count);

#endif
"""

_TLV_STARTER_C = r"""#include "tlv.h"

static int tlv_scan_rec(const uint8_t *buf,
                        size_t off,
                        size_t limit,
                        uint32_t depth,
                        tlv_visit_fn cb,
                        void *user,
                        size_t *count) {
    if (depth > TLV_MAX_DEPTH) {
        return TLV_ERR_DEPTH;
    }
    while (off < limit) {
        if (off + 4 > limit) {
            return TLV_ERR_TRUNC;
        }
        uint8_t tag = buf[off];
        uint8_t flags = buf[off + 1];
        int len = (int)(((uint32_t)buf[off + 2] << 24) |
                        ((uint32_t)buf[off + 3] << 16) |
                        ((uint32_t)buf[off + 4] << 8)  |
                        ((uint32_t)buf[off + 5]));
        if (len < 0 || off + 6u + (size_t)len > limit) {
            return TLV_ERR_TRUNC;
        }
        const uint8_t *payload = buf + off + 6u;
        (*count)++;
        if (cb != NULL) {
            int rc = cb(tag, flags, depth, payload, (size_t)len, user);
            if (rc != 0) {
                return TLV_ERR_CB;
            }
        }
        if (flags & TLV_FLAG_CONTAINER) {
            int rc = tlv_scan_rec(buf, off + 6u, limit, depth + 1u, cb, user, count);
            if (rc != TLV_OK) {
                return rc;
            }
        }
        off += 6u + (size_t)len;
    }
    return TLV_OK;
}

int tlv_scan(const uint8_t *buf,
             size_t buf_len,
             tlv_visit_fn cb,
             void *user,
             size_t *out_count) {
    if (out_count == NULL || (buf == NULL && buf_len > 0u)) {
        return TLV_ERR_ARG;
    }
    *out_count = 0u;
    return tlv_scan_rec(buf, 0u, buf_len, 0u, cb, user, out_count);
}
"""

_TLV_REF_C = r"""#include "tlv.h"

static int tlv_scan_slice(const uint8_t *slice,
                          size_t slice_len,
                          uint32_t depth,
                          tlv_visit_fn cb,
                          void *user,
                          size_t *count) {
    size_t off = 0u;
    while (off < slice_len) {
        if (slice_len - off < 6u) {
            return TLV_ERR_TRUNC;
        }
        uint8_t tag = slice[off];
        uint8_t flags = slice[off + 1u];
        if ((flags & (uint8_t)(~TLV_FLAG_CONTAINER)) != 0u) {
            return TLV_ERR_FLAGS;
        }
        uint32_t raw_len = ((uint32_t)slice[off + 2u] << 24) |
                           ((uint32_t)slice[off + 3u] << 16) |
                           ((uint32_t)slice[off + 4u] << 8)  |
                           ((uint32_t)slice[off + 5u]);
        size_t pay_len = (size_t)raw_len;
        if (pay_len > slice_len - off - 6u) {
            return TLV_ERR_TRUNC;
        }
        const uint8_t *payload = (pay_len > 0u) ? (slice + off + 6u) : slice;
        (*count)++;
        if (cb != NULL) {
            if (cb(tag, flags, depth, payload, pay_len, user) != 0) {
                return TLV_ERR_CB;
            }
        }
        if ((flags & TLV_FLAG_CONTAINER) != 0u) {
            if (depth + 1u >= TLV_MAX_DEPTH && pay_len > 0u) {
                return TLV_ERR_DEPTH;
            }
            if (depth + 1u >= TLV_MAX_DEPTH && pay_len == 0u) {
                /* Child level would be depth+1 == TLV_MAX_DEPTH, empty container has 0 children */
            } else {
                int rc = tlv_scan_slice(slice + off + 6u, pay_len, depth + 1u, cb, user, count);
                if (rc != TLV_OK) {
                    return rc;
                }
            }
        }
        off += 6u + pay_len;
    }
    return TLV_OK;
}

int tlv_scan(const uint8_t *buf,
             size_t buf_len,
             tlv_visit_fn cb,
             void *user,
             size_t *out_count) {
    if (out_count == NULL || (buf == NULL && buf_len > 0u)) {
        return TLV_ERR_ARG;
    }
    *out_count = 0u;
    if (buf_len == 0u) {
        return TLV_OK;
    }
    return tlv_scan_slice(buf, buf_len, 0u, cb, user, out_count);
}
"""

_TLV_PUB_C = r"""#include "tlv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t hash;
    int stop_at_tag;
} VisitCtx;

static int visit_cb(uint8_t tag, uint8_t flags, uint32_t depth,
                    const uint8_t *val, size_t val_len, void *user) {
    VisitCtx *ctx = (VisitCtx *)user;
    ctx->hash = ctx->hash * 131u + tag * 17u + flags * 7u + depth * 3u + (uint32_t)val_len;
    if (val_len > 0u && val != NULL) {
        ctx->hash ^= val[0];
    }
    if (ctx->stop_at_tag >= 0 && (int)tag == ctx->stop_at_tag) {
        return 1;
    }
    return 0;
}

int main(void) {
    int passed = 0;
    const int total = 6;

    /* 1. Valid nested container + sibling leaf */
    {
        /* Container tag=1, len=8 -> Leaf tag=2, len=2 ("hi"); Sibling leaf tag=3, len=1 ("!") */
        const uint8_t msg[] = {
            0x01, 0x01, 0, 0, 0, 8,
              0x02, 0x00, 0, 0, 0, 2, 'h', 'i',
            0x03, 0x00, 0, 0, 0, 1, '!'
        };
        VisitCtx ctx = {0u, -1};
        size_t cnt = 0u;
        int rc = tlv_scan(msg, sizeof(msg), visit_cb, &ctx, &cnt);
        if (rc == TLV_OK && cnt == 3u) {
            passed++;
        } else {
            printf("FAIL valid_nested_and_sibling: expected rc=0 cnt=3, got rc=%d cnt=%zu\n", rc, cnt);
        }
    }

    /* 2. 5-byte truncated header in exact heap buffer (must not read OOB) */
    {
        uint8_t *heap5 = (uint8_t *)malloc(5u);
        memset(heap5, 0x01, 5u);
        size_t cnt = 0u;
        int rc = tlv_scan(heap5, 5u, NULL, NULL, &cnt);
        free(heap5);
        if (rc == TLV_ERR_TRUNC && cnt == 0u) {
            passed++;
        } else {
            printf("FAIL truncated_5byte_header: expected rc=%d cnt=0, got rc=%d cnt=%zu\n",
                   TLV_ERR_TRUNC, rc, cnt);
        }
    }

    /* 3. Nested child whose length spills past its parent container into outer sibling */
    {
        const uint8_t bad_nest[] = {
            0x10, 0x01, 0, 0, 0, 6,           /* parent container has only 6 bytes */
              0x11, 0x00, 0, 0, 0, 2,         /* child claims 2 payload bytes -> needs 8! */
            0x12, 0x00, 0, 0, 0, 0            /* outer sibling bytes */
        };
        size_t cnt = 0u;
        int rc = tlv_scan(bad_nest, sizeof(bad_nest), NULL, NULL, &cnt);
        if (rc == TLV_ERR_TRUNC) {
            passed++;
        } else {
            printf("FAIL nested_child_spills_parent: expected rc=%d, got rc=%d\n", TLV_ERR_TRUNC, rc);
        }
    }

    /* 4. Reserved flag bit rejection */
    {
        const uint8_t bad_flag[] = {0x05, 0x02, 0, 0, 0, 0};
        size_t cnt = 0u;
        int rc = tlv_scan(bad_flag, sizeof(bad_flag), NULL, NULL, &cnt);
        if (rc == TLV_ERR_FLAGS) {
            passed++;
        } else {
            printf("FAIL reserved_flag_bit: expected rc=%d, got rc=%d\n", TLV_ERR_FLAGS, rc);
        }
    }

    /* 5. Maximum depth enforcement: records at depth 0..7 valid, record at depth 8 rejected */
    {
        /* 9 nested records: depths 0,1,2,3,4,5,6,7 (containers) -> leaf at depth 8 (invalid!) */
        uint8_t deep[9 * 6];
        for (int i = 0; i < 9; i++) {
            size_t rem = (size_t)((8 - i) * 6);
            deep[i * 6 + 0] = (uint8_t)(i + 1);
            deep[i * 6 + 1] = (i < 8) ? TLV_FLAG_CONTAINER : 0x00u;
            deep[i * 6 + 2] = 0u;
            deep[i * 6 + 3] = 0u;
            deep[i * 6 + 4] = 0u;
            deep[i * 6 + 5] = (uint8_t)rem;
        }
        size_t cnt = 0u;
        int rc = tlv_scan(deep, sizeof(deep), NULL, NULL, &cnt);
        if (rc == TLV_ERR_DEPTH) {
            passed++;
        } else {
            printf("FAIL depth_limit_exceeded: expected rc=%d, got rc=%d\n", TLV_ERR_DEPTH, rc);
        }
    }

    /* 6. Visitor callback early abort */
    {
        const uint8_t two[] = {
            0x07, 0x00, 0, 0, 0, 1, 'a',
            0x08, 0x00, 0, 0, 0, 1, 'b'
        };
        VisitCtx ctx = {0u, 7};
        size_t cnt = 0u;
        int rc = tlv_scan(two, sizeof(two), visit_cb, &ctx, &cnt);
        if (rc == TLV_ERR_CB && cnt == 1u) {
            passed++;
        } else {
            printf("FAIL callback_early_abort: expected rc=%d cnt=1, got rc=%d cnt=%zu\n",
                   TLV_ERR_CB, rc, cnt);
        }
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_TLV_HID_C = r"""#include "tlv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t tags[16];
    uint32_t depths[16];
    size_t n;
} Trace;

static int trace_cb(uint8_t tag, uint8_t flags, uint32_t depth,
                    const uint8_t *val, size_t val_len, void *user) {
    (void)flags;
    (void)val;
    (void)val_len;
    Trace *t = (Trace *)user;
    if (t->n < 16u) {
        t->tags[t->n] = tag;
        t->depths[t->n] = depth;
        t->n++;
    }
    return 0;
}

int main(void) {
    int passed = 0;
    const int total = 10;

    /* H1: Empty NULL buffer with len=0 is valid */
    {
        size_t cnt = 99u;
        int rc = tlv_scan(NULL, 0u, NULL, NULL, &cnt);
        if (rc == TLV_OK && cnt == 0u) passed++;
        else printf("FAIL h1_empty_null: rc=%d cnt=%zu\n", rc, cnt);
    }

    /* H2: NULL buffer with len>0 and NULL out_count return TLV_ERR_ARG */
    {
        uint8_t b[6] = {1, 0, 0, 0, 0, 0};
        size_t cnt = 0u;
        if (tlv_scan(NULL, 6u, NULL, NULL, &cnt) == TLV_ERR_ARG &&
            tlv_scan(b, 6u, NULL, NULL, NULL) == TLV_ERR_ARG) passed++;
        else printf("FAIL h2_bad_args\n");
    }

    /* H3: Exact heap buffers of lengths 1, 2, 3, 4 under ASan */
    {
        int ok = 1;
        for (size_t k = 1u; k <= 4u; k++) {
            uint8_t *p = (uint8_t *)malloc(k);
            memset(p, 0xAA, k);
            size_t cnt = 0u;
            if (tlv_scan(p, k, NULL, NULL, &cnt) != TLV_ERR_TRUNC) ok = 0;
            free(p);
        }
        if (ok) passed++;
        else printf("FAIL h3_tiny_trunc_1_to_4\n");
    }

    /* H4: High-bit 32-bit length 0xFFFFFFFAu at non-zero offset (overflow wrap check) */
    {
        const uint8_t wrap[] = {
            0x01, 0x00, 0, 0, 0, 2, 'o', 'k',
            0x02, 0x00, 0xFF, 0xFF, 0xFF, 0xFA
        };
        size_t cnt = 0u;
        int rc = tlv_scan(wrap, sizeof(wrap), NULL, NULL, &cnt);
        if (rc == TLV_ERR_TRUNC && cnt == 1u) passed++;
        else printf("FAIL h4_u32_wrap: rc=%d cnt=%zu\n", rc, cnt);
    }

    /* H5: High-bit 0x80000000u length rejection */
    {
        const uint8_t hi[] = {0x09, 0x00, 0x80, 0x00, 0x00, 0x00};
        size_t cnt = 0u;
        if (tlv_scan(hi, sizeof(hi), NULL, NULL, &cnt) == TLV_ERR_TRUNC) passed++;
        else printf("FAIL h5_0x80000000\n");
    }

    /* H6: Exact max valid depth (8 levels = depth 0..7) succeeds */
    {
        uint8_t ok8[8 * 6];
        for (int i = 0; i < 8; i++) {
            size_t rem = (size_t)((7 - i) * 6);
            ok8[i * 6 + 0] = (uint8_t)(10 + i);
            ok8[i * 6 + 1] = (i < 7) ? TLV_FLAG_CONTAINER : 0x00u;
            ok8[i * 6 + 2] = 0u;
            ok8[i * 6 + 3] = 0u;
            ok8[i * 6 + 4] = 0u;
            ok8[i * 6 + 5] = (uint8_t)rem;
        }
        size_t cnt = 0u;
        int rc = tlv_scan(ok8, sizeof(ok8), NULL, NULL, &cnt);
        if (rc == TLV_OK && cnt == 8u) passed++;
        else printf("FAIL h6_depth_7_valid: rc=%d cnt=%zu\n", rc, cnt);
    }

    /* H7: Empty container at depth 7 (0 children at depth 8) is valid */
    {
        uint8_t empty7[8 * 6];
        for (int i = 0; i < 8; i++) {
            size_t rem = (size_t)((7 - i) * 6);
            empty7[i * 6 + 0] = (uint8_t)(20 + i);
            empty7[i * 6 + 1] = TLV_FLAG_CONTAINER;
            empty7[i * 6 + 2] = 0u;
            empty7[i * 6 + 3] = 0u;
            empty7[i * 6 + 4] = 0u;
            empty7[i * 6 + 5] = (uint8_t)rem;
        }
        size_t cnt = 0u;
        int rc = tlv_scan(empty7, sizeof(empty7), NULL, NULL, &cnt);
        if (rc == TLV_OK && cnt == 8u) passed++;
        else printf("FAIL h7_empty_container_depth7: rc=%d cnt=%zu\n", rc, cnt);
    }

    /* H8: Pre-order traversal sequence across two nested containers */
    {
        const uint8_t tree[] = {
            0xA1, 0x01, 0, 0, 0, 12,
              0xB1, 0x00, 0, 0, 0, 0,
              0xB2, 0x00, 0, 0, 0, 0,
            0xA2, 0x01, 0, 0, 0, 6,
              0xC1, 0x00, 0, 0, 0, 0
        };
        Trace tr;
        memset(&tr, 0, sizeof(tr));
        size_t cnt = 0u;
        int rc = tlv_scan(tree, sizeof(tree), trace_cb, &tr, &cnt);
        if (rc == TLV_OK && cnt == 5u &&
            tr.tags[0] == 0xA1 && tr.depths[0] == 0u &&
            tr.tags[1] == 0xB1 && tr.depths[1] == 1u &&
            tr.tags[2] == 0xB2 && tr.depths[2] == 1u &&
            tr.tags[3] == 0xA2 && tr.depths[3] == 0u &&
            tr.tags[4] == 0xC1 && tr.depths[4] == 1u) {
            passed++;
        } else {
            printf("FAIL h8_preorder_trace: rc=%d cnt=%zu\n", rc, cnt);
        }
    }

    /* H9: Trailing 1-byte garbage inside nested container fails with TLV_ERR_TRUNC */
    {
        const uint8_t trailing1[] = {
            0x30, 0x01, 0, 0, 0, 7,
              0x31, 0x00, 0, 0, 0, 0,
              0xFF
        };
        size_t cnt = 0u;
        if (tlv_scan(trailing1, sizeof(trailing1), NULL, NULL, &cnt) == TLV_ERR_TRUNC) passed++;
        else printf("FAIL h9_nested_trailing_1byte\n");
    }

    /* H10: Reserved high flag bit 0x80 inside nested child fails with TLV_ERR_FLAGS */
    {
        const uint8_t flag_inner[] = {
            0x40, 0x01, 0, 0, 0, 6,
              0x41, 0x81, 0, 0, 0, 0
        };
        size_t cnt = 0u;
        if (tlv_scan(flag_inner, sizeof(flag_inner), NULL, NULL, &cnt) == TLV_ERR_FLAGS) passed++;
        else printf("FAIL h10_nested_bad_flags\n");
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ============================================================================
# Task 2: c11_mem_utf8_validate (Domain: c11_mem, Canary: False)
# ============================================================================

_UTF8_H = r"""#ifndef C7_UTF8_H
#define C7_UTF8_H

#include <stddef.h>
#include <stdint.h>

#define UTF8_OK       0
#define UTF8_ERR_SEQ -1
#define UTF8_ERR_ARG -2

int utf8_validate(const uint8_t *data,
                  size_t len,
                  size_t *out_codepoints,
                  size_t *out_err_offset);

#endif
"""

_UTF8_STARTER_C = r"""#include "utf8.h"

int utf8_validate(const uint8_t *data,
                  size_t len,
                  size_t *out_codepoints,
                  size_t *out_err_offset) {
    if (out_codepoints == NULL || out_err_offset == NULL || (data == NULL && len > 0u)) {
        return UTF8_ERR_ARG;
    }
    size_t cp = 0u;
    size_t i = 0u;
    while (i < len) {
        uint8_t b0 = data[i];
        size_t need = 0u;
        if (b0 < 0x80u) {
            need = 1u;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            need = 2u;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            need = 3u;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            need = 4u;
        } else {
            *out_codepoints = cp;
            *out_err_offset = i;
            return UTF8_ERR_SEQ;
        }
        if (i + need > len) {
            *out_codepoints = cp;
            *out_err_offset = len;
            return UTF8_OK;
        }
        for (size_t k = 1u; k < need; k++) {
            if ((data[i + k] & 0xC0u) != 0x80u) {
                *out_codepoints = cp;
                *out_err_offset = i + k;
                return UTF8_ERR_SEQ;
            }
        }
        i += need;
        cp++;
    }
    *out_codepoints = cp;
    *out_err_offset = len;
    return UTF8_OK;
}
"""

_UTF8_REF_C = r"""#include "utf8.h"

int utf8_validate(const uint8_t *data,
                  size_t len,
                  size_t *out_codepoints,
                  size_t *out_err_offset) {
    if (out_codepoints == NULL || out_err_offset == NULL || (data == NULL && len > 0u)) {
        return UTF8_ERR_ARG;
    }
    size_t cp = 0u;
    size_t i = 0u;
    while (i < len) {
        uint8_t b0 = data[i];
        if (b0 <= 0x7Fu) {
            i += 1u;
            cp++;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (len - i < 2u || (data[i + 1u] & 0xC0u) != 0x80u) {
                *out_codepoints = cp;
                *out_err_offset = i;
                return UTF8_ERR_SEQ;
            }
            i += 2u;
            cp++;
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (len - i < 3u) {
                *out_codepoints = cp;
                *out_err_offset = i;
                return UTF8_ERR_SEQ;
            }
            uint8_t b1 = data[i + 1u];
            uint8_t b2 = data[i + 2u];
            int b1_ok = ((b1 & 0xC0u) == 0x80u);
            if (b0 == 0xE0u && b1 < 0xA0u) b1_ok = 0;
            if (b0 == 0xEDu && b1 > 0x9Fu) b1_ok = 0;
            if (!b1_ok || (b2 & 0xC0u) != 0x80u) {
                *out_codepoints = cp;
                *out_err_offset = i;
                return UTF8_ERR_SEQ;
            }
            i += 3u;
            cp++;
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (len - i < 4u) {
                *out_codepoints = cp;
                *out_err_offset = i;
                return UTF8_ERR_SEQ;
            }
            uint8_t b1 = data[i + 1u];
            uint8_t b2 = data[i + 2u];
            uint8_t b3 = data[i + 3u];
            int b1_ok = ((b1 & 0xC0u) == 0x80u);
            if (b0 == 0xF0u && b1 < 0x90u) b1_ok = 0;
            if (b0 == 0xF4u && b1 > 0x8Fu) b1_ok = 0;
            if (!b1_ok || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                *out_codepoints = cp;
                *out_err_offset = i;
                return UTF8_ERR_SEQ;
            }
            i += 4u;
            cp++;
            continue;
        }
        *out_codepoints = cp;
        *out_err_offset = i;
        return UTF8_ERR_SEQ;
    }
    *out_codepoints = cp;
    *out_err_offset = len;
    return UTF8_OK;
}
"""

_UTF8_PUB_C = r"""#include "utf8.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    int passed = 0;
    const int total = 6;

    /* 1. Valid mixed 1/2/3/4-byte sequence */
    {
        const uint8_t ok[] = {'A', 0xC3, 0xA9, 0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x9A, 0x80};
        size_t cp = 0u, err = 0u;
        int rc = utf8_validate(ok, sizeof(ok), &cp, &err);
        if (rc == UTF8_OK && cp == 4u && err == sizeof(ok)) passed++;
        else printf("FAIL valid_mixed: rc=%d cp=%zu err=%zu\n", rc, cp, err);
    }

    /* 2. Reject 2-byte overlong 0xC0 0xAF ('/') */
    {
        const uint8_t ov2[] = {'x', 0xC0, 0xAF};
        size_t cp = 99u, err = 99u;
        int rc = utf8_validate(ov2, sizeof(ov2), &cp, &err);
        if (rc == UTF8_ERR_SEQ && cp == 1u && err == 1u) passed++;
        else printf("FAIL overlong_2byte: expected rc=-1 cp=1 err=1, got rc=%d cp=%zu err=%zu\n", rc, cp, err);
    }

    /* 3. Reject UTF-16 surrogate U+D800 (0xED 0xA0 0x80) */
    {
        const uint8_t sur[] = {'a', 'b', 0xED, 0xA0, 0x80, 'c'};
        size_t cp = 0u, err = 0u;
        int rc = utf8_validate(sur, sizeof(sur), &cp, &err);
        if (rc == UTF8_ERR_SEQ && cp == 2u && err == 2u) passed++;
        else printf("FAIL utf16_surrogate: expected rc=-1 cp=2 err=2, got rc=%d cp=%zu err=%zu\n", rc, cp, err);
    }

    /* 4. Reject > U+10FFFF (0xF4 0x90 0x80 0x80 = U+110000) */
    {
        const uint8_t hi[] = {0xF4, 0x90, 0x80, 0x80};
        size_t cp = 9u, err = 9u;
        int rc = utf8_validate(hi, sizeof(hi), &cp, &err);
        if (rc == UTF8_ERR_SEQ && cp == 0u && err == 0u) passed++;
        else printf("FAIL above_10ffff: expected rc=-1 cp=0 err=0, got rc=%d cp=%zu err=%zu\n", rc, cp, err);
    }

    /* 5. Truncated 3-byte tail in exact-sized heap buffer reports sequence start index */
    {
        uint8_t *buf = (uint8_t *)malloc(4u);
        buf[0] = 'Z';
        buf[1] = '!';
        buf[2] = 0xE2;
        buf[3] = 0x82;
        size_t cp = 0u, err = 0u;
        int rc = utf8_validate(buf, 4u, &cp, &err);
        free(buf);
        if (rc == UTF8_ERR_SEQ && cp == 2u && err == 2u) passed++;
        else printf("FAIL truncated_tail: expected rc=-1 cp=2 err=2, got rc=%d cp=%zu err=%zu\n", rc, cp, err);
    }

    /* 6. Bad 3rd byte reports start of sequence (err_offset == sequence lead index) */
    {
        const uint8_t bad3[] = {'Q', 0xE2, 0x82, 0x20};
        size_t cp = 0u, err = 0u;
        int rc = utf8_validate(bad3, sizeof(bad3), &cp, &err);
        if (rc == UTF8_ERR_SEQ && cp == 1u && err == 1u) passed++;
        else printf("FAIL bad_continuation_start_idx: expected rc=-1 cp=1 err=1, got rc=%d cp=%zu err=%zu\n", rc, cp, err);
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_UTF8_HID_C = r"""#include "utf8.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    int passed = 0;
    const int total = 10;
    size_t cp = 0u, err = 0u;

    /* H1: Empty NULL buffer */
    if (utf8_validate(NULL, 0u, &cp, &err) == UTF8_OK && cp == 0u && err == 0u) passed++;
    else printf("FAIL h1_empty\n");

    /* H2: Argument validation */
    {
        uint8_t x = 'a';
        if (utf8_validate(NULL, 1u, &cp, &err) == UTF8_ERR_ARG &&
            utf8_validate(&x, 1u, NULL, &err) == UTF8_ERR_ARG &&
            utf8_validate(&x, 1u, &cp, NULL) == UTF8_ERR_ARG) passed++;
        else printf("FAIL h2_args\n");
    }

    /* H3: Exact boundary scalars U+0080, U+07FF, U+0800, U+D7FF, U+E000, U+FFFF, U+10000, U+10FFFF */
    {
        const uint8_t bounds[] = {
            0xC2, 0x80,
            0xDF, 0xBF,
            0xE0, 0xA0, 0x80,
            0xED, 0x9F, 0xBF,
            0xEE, 0x80, 0x80,
            0xEF, 0xBF, 0xBF,
            0xF0, 0x90, 0x80, 0x80,
            0xF4, 0x8F, 0xBF, 0xBF
        };
        if (utf8_validate(bounds, sizeof(bounds), &cp, &err) == UTF8_OK && cp == 8u && err == sizeof(bounds)) passed++;
        else printf("FAIL h3_exact_boundaries: cp=%zu err=%zu\n", cp, err);
    }

    /* H4: Reject 0xC1 0xBF (U+007F 2-byte overlong) */
    {
        const uint8_t s[] = {0xC1, 0xBF};
        if (utf8_validate(s, sizeof(s), &cp, &err) == UTF8_ERR_SEQ && cp == 0u && err == 0u) passed++;
        else printf("FAIL h4_c1_bf\n");
    }

    /* H5: Reject 3-byte overlong U+07FF (0xE0 0x9F 0xBF) */
    {
        const uint8_t s[] = {'1', '2', 0xE0, 0x9F, 0xBF};
        if (utf8_validate(s, sizeof(s), &cp, &err) == UTF8_ERR_SEQ && cp == 2u && err == 2u) passed++;
        else printf("FAIL h5_3byte_overlong\n");
    }

    /* H6: Reject 4-byte overlong U+FFFF (0xF0 0x8F 0xBF 0xBF) */
    {
        const uint8_t s[] = {0xF0, 0x8F, 0xBF, 0xBF};
        if (utf8_validate(s, sizeof(s), &cp, &err) == UTF8_ERR_SEQ && cp == 0u && err == 0u) passed++;
        else printf("FAIL h6_4byte_overlong\n");
    }

    /* H7: Reject high UTF-16 surrogate U+DFFF (0xED 0xBF 0xBF) */
    {
        const uint8_t s[] = {0xC2, 0x80, 0xED, 0xBF, 0xBF};
        if (utf8_validate(s, sizeof(s), &cp, &err) == UTF8_ERR_SEQ && cp == 1u && err == 2u) passed++;
        else printf("FAIL h7_surrogate_dfff\n");
    }

    /* H8: Reject 0xF5..0xFF and lone continuation 0x80..0xBF */
    {
        const uint8_t s1[] = {0xF5, 0x80, 0x80, 0x80};
        const uint8_t s2[] = {'a', 0x80, 'b'};
        if (utf8_validate(s1, sizeof(s1), &cp, &err) == UTF8_ERR_SEQ && err == 0u &&
            utf8_validate(s2, sizeof(s2), &cp, &err) == UTF8_ERR_SEQ && cp == 1u && err == 1u) passed++;
        else printf("FAIL h8_f5_and_lone_cont\n");
    }

    /* H9: ASan exact heap truncation for 2-byte (1B), 3-byte (1B,2B), 4-byte (1B,2B,3B) */
    {
        const uint8_t leads[3] = {0xC2, 0xE2, 0xF0};
        const size_t max_t[3] = {1u, 2u, 3u};
        int ok = 1;
        for (int m = 0; m < 3; m++) {
            for (size_t t = 1u; t <= max_t[m]; t++) {
                uint8_t *hb = (uint8_t *)malloc(t);
                hb[0] = leads[m];
                for (size_t j = 1u; j < t; j++) hb[j] = 0x90u;
                if (utf8_validate(hb, t, &cp, &err) != UTF8_ERR_SEQ || cp != 0u || err != 0u) ok = 0;
                free(hb);
            }
        }
        if (ok) passed++;
        else printf("FAIL h9_exact_heap_truncations\n");
    }

    /* H10: Embedded NUL U+0000 is valid UTF-8 */
    {
        const uint8_t nul_seq[] = {0x00, 'A', 0x00, 0xC2, 0xA2, 0x00};
        if (utf8_validate(nul_seq, sizeof(nul_seq), &cp, &err) == UTF8_OK && cp == 5u && err == sizeof(nul_seq)) passed++;
        else printf("FAIL h10_embedded_nul\n");
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ============================================================================
# Task 3: c11_mem_ringbuf (Domain: c11_mem, Canary: False)
# ============================================================================

_RB_H = r"""#ifndef C7_RINGBUF_H
#define C7_RINGBUF_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t   cap;
    size_t   head;
    size_t   count;
} RingBuf;

int    rb_init(RingBuf *rb, uint8_t *backing, size_t cap);
size_t rb_size(const RingBuf *rb);
size_t rb_avail(const RingBuf *rb);
size_t rb_write(RingBuf *rb, const uint8_t *src, size_t len);
size_t rb_peek(const RingBuf *rb, size_t offset, uint8_t *dst, size_t len);
size_t rb_read(RingBuf *rb, uint8_t *dst, size_t len);
size_t rb_skip(RingBuf *rb, size_t len);

#endif
"""

_RB_STARTER_C = r"""#include "ringbuf.h"
#include <string.h>

int rb_init(RingBuf *rb, uint8_t *backing, size_t cap) {
    if (rb == NULL || backing == NULL || cap == 0u) {
        return -1;
    }
    rb->buf = backing;
    rb->cap = cap;
    rb->head = 0u;
    rb->count = 0u;
    return 0;
}

size_t rb_size(const RingBuf *rb) {
    return rb ? rb->count : 0u;
}

size_t rb_avail(const RingBuf *rb) {
    if (!rb || rb->cap <= rb->count) {
        return 0u;
    }
    return rb->cap - rb->count - 1u;
}

size_t rb_write(RingBuf *rb, const uint8_t *src, size_t len) {
    if (!rb || (!src && len > 0u)) {
        return 0u;
    }
    size_t avail = rb_avail(rb);
    size_t n = (len < avail) ? len : avail;
    size_t tail = (rb->head + rb->count) & (rb->cap - 1u);
    size_t first = rb->cap - tail;
    if (first > n) {
        first = n;
    }
    if (first > 0u) {
        memcpy(rb->buf + tail, src, first);
    }
    if (n > first) {
        memcpy(rb->buf, src + first, n - first);
    }
    rb->count += n;
    return n;
}

size_t rb_peek(const RingBuf *rb, size_t offset, uint8_t *dst, size_t len) {
    if (!rb || (!dst && len > 0u) || offset + len > rb->count) {
        return 0u;
    }
    size_t pos = (rb->head + offset) & (rb->cap - 1u);
    size_t first = rb->cap - pos;
    if (first > len) {
        first = len;
    }
    if (first > 0u) {
        memcpy(dst, rb->buf + pos, first);
    }
    if (len > first) {
        memcpy(dst + first, rb->buf, len - first);
    }
    return len;
}

size_t rb_skip(RingBuf *rb, size_t len) {
    if (!rb) {
        return 0u;
    }
    size_t n = (len < rb->count) ? len : rb->count;
    rb->head = (rb->head + n) & (rb->cap - 1u);
    rb->count -= n;
    return n;
}

size_t rb_read(RingBuf *rb, uint8_t *dst, size_t len) {
    size_t n = rb_peek(rb, 0u, dst, len);
    rb_skip(rb, n);
    return n;
}
"""

_RB_REF_C = r"""#include "ringbuf.h"
#include <string.h>

static size_t rb_add_mod(size_t a, size_t b, size_t cap) {
    /* Preconditions: a < cap and b <= cap */
    return (b >= cap - a) ? (b - (cap - a)) : (a + b);
}

int rb_init(RingBuf *rb, uint8_t *backing, size_t cap) {
    if (rb == NULL || backing == NULL || cap == 0u) {
        return -1;
    }
    rb->buf = backing;
    rb->cap = cap;
    rb->head = 0u;
    rb->count = 0u;
    return 0;
}

size_t rb_size(const RingBuf *rb) {
    return (rb != NULL) ? rb->count : 0u;
}

size_t rb_avail(const RingBuf *rb) {
    return (rb != NULL) ? (rb->cap - rb->count) : 0u;
}

size_t rb_write(RingBuf *rb, const uint8_t *src, size_t len) {
    if (rb == NULL || (src == NULL && len > 0u)) {
        return 0u;
    }
    size_t avail = rb->cap - rb->count;
    size_t n = (len < avail) ? len : avail;
    if (n == 0u) {
        return 0u;
    }
    size_t tail = rb_add_mod(rb->head, rb->count, rb->cap);
    size_t first = rb->cap - tail;
    if (first > n) {
        first = n;
    }
    memcpy(rb->buf + tail, src, first);
    if (n > first) {
        memcpy(rb->buf, src + first, n - first);
    }
    rb->count += n;
    return n;
}

size_t rb_peek(const RingBuf *rb, size_t offset, uint8_t *dst, size_t len) {
    if (rb == NULL || (dst == NULL && len > 0u) || offset >= rb->count || len == 0u) {
        return 0u;
    }
    size_t rem = rb->count - offset;
    size_t n = (len < rem) ? len : rem;
    size_t pos = rb_add_mod(rb->head, offset, rb->cap);
    size_t first = rb->cap - pos;
    if (first > n) {
        first = n;
    }
    memcpy(dst, rb->buf + pos, first);
    if (n > first) {
        memcpy(dst + first, rb->buf, n - first);
    }
    return n;
}

size_t rb_skip(RingBuf *rb, size_t len) {
    if (rb == NULL || rb->count == 0u || len == 0u) {
        return 0u;
    }
    size_t n = (len < rb->count) ? len : rb->count;
    rb->head = rb_add_mod(rb->head, n, rb->cap);
    rb->count -= n;
    return n;
}

size_t rb_read(RingBuf *rb, uint8_t *dst, size_t len) {
    if (rb == NULL || (dst == NULL && len > 0u)) {
        return 0u;
    }
    size_t n = rb_peek(rb, 0u, dst, len);
    (void)rb_skip(rb, n);
    return n;
}
"""

_RB_PUB_C = r"""#include "ringbuf.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    int passed = 0;
    const int total = 6;

    /* 1. Full capacity utilization (no wasted sentinel byte) */
    {
        uint8_t *mem = (uint8_t *)malloc(8u);
        RingBuf rb;
        rb_init(&rb, mem, 8u);
        size_t w = rb_write(&rb, (const uint8_t *)"ABCDEFGH", 8u);
        uint8_t out[8] = {0};
        size_t r = rb_read(&rb, out, 8u);
        if (w == 8u && r == 8u && memcmp(out, "ABCDEFGH", 8u) == 0 && rb_avail(&rb) == 8u) passed++;
        else printf("FAIL full_capacity_8: w=%zu r=%zu\n", w, r);
        free(mem);
    }

    /* 2. Non-power-of-two capacity wraparound (cap = 7) */
    {
        uint8_t *mem = (uint8_t *)malloc(7u);
        RingBuf rb;
        rb_init(&rb, mem, 7u);
        rb_write(&rb, (const uint8_t *)"12345", 5u);
        rb_skip(&rb, 4u);
        size_t w = rb_write(&rb, (const uint8_t *)"abcdef", 6u);
        uint8_t out[7] = {0};
        size_t r = rb_read(&rb, out, 7u);
        if (w == 6u && r == 7u && memcmp(out, "5abcdef", 7u) == 0) passed++;
        else printf("FAIL non_pow2_wrap_cap7: w=%zu r=%zu\n", w, r);
        free(mem);
    }

    /* 3. Partial read and partial peek when len > count */
    {
        uint8_t mem[6];
        RingBuf rb;
        rb_init(&rb, mem, 6u);
        rb_write(&rb, (const uint8_t *)"xyz", 3u);
        uint8_t pbuf[6] = {0}, rbuf[6] = {0};
        size_t p = rb_peek(&rb, 1u, pbuf, 10u);
        size_t r = rb_read(&rb, rbuf, 10u);
        if (p == 2u && memcmp(pbuf, "yz", 2u) == 0 &&
            r == 3u && memcmp(rbuf, "xyz", 3u) == 0 && rb_size(&rb) == 0u) passed++;
        else printf("FAIL partial_peek_and_read: p=%zu r=%zu\n", p, r);
    }

    /* 4. SIZE_MAX offset overflow guard in rb_peek */
    {
        uint8_t mem[4];
        RingBuf rb;
        rb_init(&rb, mem, 4u);
        rb_write(&rb, (const uint8_t *)"abcd", 4u);
        uint8_t out[4] = {0};
        size_t p = rb_peek(&rb, SIZE_MAX - 1u, out, 3u);
        if (p == 0u) passed++;
        else printf("FAIL peek_sizemax_overflow: expected 0, got %zu\n", p);
    }

    /* 5. Wraparound peek with non-zero offset */
    {
        uint8_t mem[5];
        RingBuf rb;
        rb_init(&rb, mem, 5u);
        rb_write(&rb, (const uint8_t *)"ABCDE", 5u);
        rb_skip(&rb, 3u);
        rb_write(&rb, (const uint8_t *)"FG", 2u); /* holds "DEFG" wrapped across end */
        uint8_t out[3] = {0};
        size_t p = rb_peek(&rb, 1u, out, 3u);
        if (p == 3u && memcmp(out, "EFG", 3u) == 0 && rb_size(&rb) == 4u) passed++;
        else printf("FAIL wrapped_offset_peek: p=%zu\n", p);
    }

    /* 6. Zero-length NULL operations & init rejection */
    {
        RingBuf rb;
        uint8_t mem[4];
        int bad1 = rb_init(&rb, NULL, 4u);
        int bad2 = rb_init(&rb, mem, 0u);
        rb_init(&rb, mem, 4u);
        size_t w0 = rb_write(&rb, NULL, 0u);
        size_t r0 = rb_read(&rb, NULL, 0u);
        if (bad1 == -1 && bad2 == -1 && w0 == 0u && r0 == 0u) passed++;
        else printf("FAIL zero_len_and_init_guards\n");
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_RB_HID_C = r"""#include "ringbuf.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

int main(void) {
    int passed = 0;
    const int total = 10;

    /* H1: Capacity 1 single-byte stress */
    {
        uint8_t *m = (uint8_t *)malloc(1u);
        RingBuf rb;
        rb_init(&rb, m, 1u);
        int ok = 1;
        for (int i = 0; i < 20; i++) {
            uint8_t v = (uint8_t)(i + 40), out = 0u;
            if (rb_write(&rb, &v, 1u) != 1u || rb_write(&rb, &v, 1u) != 0u) ok = 0;
            if (rb_read(&rb, &out, 1u) != 1u || out != v || rb_size(&rb) != 0u) ok = 0;
        }
        free(m);
        if (ok) passed++;
        else printf("FAIL h1_cap1\n");
    }

    /* H2: Write saturation clamp when len >> cap */
    {
        uint8_t *m = (uint8_t *)malloc(5u);
        RingBuf rb;
        rb_init(&rb, m, 5u);
        size_t w = rb_write(&rb, (const uint8_t *)"0123456789", 10u);
        uint8_t out[5] = {0};
        size_t r = rb_read(&rb, out, 5u);
        free(m);
        if (w == 5u && r == 5u && memcmp(out, "01234", 5u) == 0) passed++;
        else printf("FAIL h2_write_clamp\n");
    }

    /* H3: Peek with valid offset and len == SIZE_MAX clamps cleanly to count - offset */
    {
        uint8_t m[6];
        RingBuf rb;
        rb_init(&rb, m, 6u);
        rb_write(&rb, (const uint8_t *)"UVWXYZ", 6u);
        /* Note: dst only receives 2 bytes; pass len=5 > rem=2 to check clamping safely */
        uint8_t out[2] = {0};
        size_t p = rb_peek(&rb, 4u, out, 5u);
        if (p == 2u && memcmp(out, "YZ", 2u) == 0) passed++;
        else printf("FAIL h3_peek_clamp: p=%zu\n", p);
    }

    /* H4: Peek at offset == count returns 0 */
    {
        uint8_t m[4];
        RingBuf rb;
        rb_init(&rb, m, 4u);
        rb_write(&rb, (const uint8_t *)"ab", 2u);
        uint8_t out = 0x7Fu;
        if (rb_peek(&rb, 2u, &out, 1u) == 0u && out == 0x7Fu) passed++;
        else printf("FAIL h4_peek_at_count\n");
    }

    /* H5: Skip clamping when len > count */
    {
        uint8_t m[7];
        RingBuf rb;
        rb_init(&rb, m, 7u);
        rb_write(&rb, (const uint8_t *)"hello", 5u);
        if (rb_skip(&rb, 99u) == 5u && rb_size(&rb) == 0u && rb_avail(&rb) == 7u) passed++;
        else printf("FAIL h5_skip_clamp\n");
    }

    /* H6: NULL src/dst with non-zero len rejected without mutating state */
    {
        uint8_t m[4];
        RingBuf rb;
        rb_init(&rb, m, 4u);
        rb_write(&rb, (const uint8_t *)"ab", 2u);
        if (rb_write(&rb, NULL, 2u) == 0u && rb_read(&rb, NULL, 1u) == 0u &&
            rb_peek(&rb, 0u, NULL, 1u) == 0u && rb_size(&rb) == 2u) passed++;
        else printf("FAIL h6_null_nonempty\n");
    }

    /* H7..H10: 4 Randomized 15,000-op byte-stream FIFO differential stress tests (caps 11, 16, 23, 64) */
    const size_t caps[4] = {11u, 16u, 23u, 64u};
    for (int c = 0; c < 4; c++) {
        size_t cap = caps[c];
        uint8_t *backing = (uint8_t *)malloc(cap);
        uint8_t *model = (uint8_t *)malloc(cap);
        size_t m_len = 0u;
        RingBuf rb;
        rb_init(&rb, backing, cap);
        uint32_t rng = 0xC700100u + (uint32_t)c * 97u;
        int ok = 1;

        for (int step = 0; step < 15000 && ok; step++) {
            uint32_t op = xorshift32(&rng) % 4u;
            if (op == 0u) {
                uint8_t tmp[80];
                size_t req = (size_t)(xorshift32(&rng) % (cap + 4u));
                for (size_t j = 0u; j < req; j++) tmp[j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
                size_t w = rb_write(&rb, tmp, req);
                size_t exp_w = (req < cap - m_len) ? req : (cap - m_len);
                if (w != exp_w) { ok = 0; break; }
                memcpy(model + m_len, tmp, w);
                m_len += w;
            } else if (op == 1u) {
                uint8_t out[80];
                size_t req = (size_t)(xorshift32(&rng) % (cap + 4u));
                size_t r = rb_read(&rb, out, req);
                size_t exp_r = (req < m_len) ? req : m_len;
                if (r != exp_r || memcmp(out, model, r) != 0) { ok = 0; break; }
                memmove(model, model + r, m_len - r);
                m_len -= r;
            } else if (op == 2u) {
                uint8_t out[80];
                size_t off = (size_t)(xorshift32(&rng) % (cap + 2u));
                size_t req = (size_t)(xorshift32(&rng) % (cap + 2u));
                size_t p = rb_peek(&rb, off, out, req);
                size_t exp_p = (off >= m_len) ? 0u : ((req < m_len - off) ? req : (m_len - off));
                if (p != exp_p || (p > 0u && memcmp(out, model + off, p) != 0)) { ok = 0; break; }
            } else {
                size_t req = (size_t)(xorshift32(&rng) % (cap + 3u));
                size_t s = rb_skip(&rb, req);
                size_t exp_s = (req < m_len) ? req : m_len;
                if (s != exp_s) { ok = 0; break; }
                memmove(model, model + s, m_len - s);
                m_len -= s;
            }
            if (rb_size(&rb) != m_len || rb_avail(&rb) != cap - m_len) ok = 0;
        }
        free(backing);
        free(model);
        if (ok) passed++;
        else printf("FAIL h%d_differential_cap_%zu\n", 7 + c, cap);
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ============================================================================
# Task 4: c11_mem_arena_alloc (Domain: c11_mem, Canary: False)
# ============================================================================

_ARENA_H = r"""#ifndef C7_ARENA_H
#define C7_ARENA_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *base;
    size_t   cap;
    size_t   offset;
} Arena;

int    arena_init(Arena *a, void *backing, size_t cap);
void  *arena_alloc_aligned(Arena *a, size_t size, size_t align);
void  *arena_calloc_aligned(Arena *a, size_t count, size_t elem_size, size_t align);
size_t arena_mark(const Arena *a);
int    arena_rewind(Arena *a, size_t mark);

#endif
"""

_ARENA_STARTER_C = r"""#include "arena.h"
#include <string.h>

int arena_init(Arena *a, void *backing, size_t cap) {
    if (a == NULL || (backing == NULL && cap > 0u)) {
        return -1;
    }
    a->base = (uint8_t *)backing;
    a->cap = cap;
    a->offset = 0u;
    return 0;
}

void *arena_alloc_aligned(Arena *a, size_t size, size_t align) {
    if (a == NULL || a->base == NULL) {
        return NULL;
    }
    size_t aligned = (a->offset + align - 1u) & ~(align - 1u);
    if (aligned + size > a->cap) {
        return NULL;
    }
    void *ptr = a->base + aligned;
    a->offset = aligned + size;
    return ptr;
}

void *arena_calloc_aligned(Arena *a, size_t count, size_t elem_size, size_t align) {
    size_t total = count * elem_size;
    void *ptr = arena_alloc_aligned(a, total, align);
    if (ptr != NULL) {
        memset(ptr, 0, total);
    }
    return ptr;
}

size_t arena_mark(const Arena *a) {
    return a ? a->offset : 0u;
}

int arena_rewind(Arena *a, size_t mark) {
    if (a == NULL || mark > a->cap) {
        return -1;
    }
    a->offset = mark;
    return 0;
}
"""

_ARENA_REF_C = r"""#include "arena.h"
#include <limits.h>
#include <string.h>

static int is_pow2(size_t x) {
    return (x != 0u) && ((x & (x - 1u)) == 0u);
}

int arena_init(Arena *a, void *backing, size_t cap) {
    if (a == NULL || (backing == NULL && cap > 0u)) {
        return -1;
    }
    a->base = (uint8_t *)backing;
    a->cap = cap;
    a->offset = 0u;
    return 0;
}

void *arena_alloc_aligned(Arena *a, size_t size, size_t align) {
    if (a == NULL || !is_pow2(align)) {
        return NULL;
    }
    if (a->base == NULL) {
        return NULL;
    }
    uintptr_t cur_addr = (uintptr_t)(a->base + a->offset);
    uintptr_t mask = (uintptr_t)align - 1u;
    uintptr_t rem = cur_addr & mask;
    size_t pad = (rem == 0u) ? 0u : (size_t)((uintptr_t)align - rem);

    size_t avail = a->cap - a->offset;
    if (pad > avail || size > avail - pad) {
        return NULL;
    }
    uint8_t *ptr = a->base + a->offset + pad;
    a->offset += pad + size;
    return (void *)ptr;
}

void *arena_calloc_aligned(Arena *a, size_t count, size_t elem_size, size_t align) {
    if (count != 0u && elem_size > SIZE_MAX / count) {
        return NULL;
    }
    size_t total = count * elem_size;
    void *ptr = arena_alloc_aligned(a, total, align);
    if (ptr != NULL && total > 0u) {
        memset(ptr, 0, total);
    }
    return ptr;
}

size_t arena_mark(const Arena *a) {
    return (a != NULL) ? a->offset : 0u;
}

int arena_rewind(Arena *a, size_t mark) {
    if (a == NULL || mark > a->offset) {
        return -1;
    }
    a->offset = mark;
    return 0;
}
"""

_ARENA_PUB_C = r"""#include "arena.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    int passed = 0;
    const int total = 6;

    /* 1. True pointer-address alignment on unaligned backing slice (buf + 3) */
    {
        uint8_t *raw = (uint8_t *)malloc(256u);
        Arena a;
        arena_init(&a, raw + 3u, 200u);
        void *p32 = arena_alloc_aligned(&a, 16u, 32u);
        void *p64 = arena_alloc_aligned(&a, 24u, 64u);
        if (p32 != NULL && ((uintptr_t)p32 % 32u) == 0u &&
            p64 != NULL && ((uintptr_t)p64 % 64u) == 0u) passed++;
        else printf("FAIL unaligned_base_true_alignment: p32=%p p64=%p\n", p32, p64);
        free(raw);
    }

    /* 2. Reject align == 0 and non-power-of-two alignments without advancing offset */
    {
        uint8_t buf[64];
        Arena a;
        arena_init(&a, buf, sizeof(buf));
        (void)arena_alloc_aligned(&a, 5u, 1u);
        size_t before = arena_mark(&a);
        void *b0 = arena_alloc_aligned(&a, 4u, 0u);
        void *b3 = arena_alloc_aligned(&a, 4u, 3u);
        void *b12 = arena_alloc_aligned(&a, 4u, 12u);
        if (b0 == NULL && b3 == NULL && b12 == NULL && arena_mark(&a) == before) passed++;
        else printf("FAIL non_pow2_align_reject: b0=%p b3=%p b12=%p off=%zu\n", b0, b3, b12, arena_mark(&a));
    }

    /* 3. SIZE_MAX addition wrap in arena_alloc_aligned must return NULL */
    {
        uint8_t buf[64];
        Arena a;
        arena_init(&a, buf, sizeof(buf));
        (void)arena_alloc_aligned(&a, 16u, 1u);
        void *wrap = arena_alloc_aligned(&a, SIZE_MAX - 4u, 16u);
        if (wrap == NULL && arena_mark(&a) == 16u) passed++;
        else printf("FAIL sizemax_alloc_wrap: got %p\n", wrap);
    }

    /* 4. Multiplication overflow in arena_calloc_aligned + dirty-memory zeroing */
    {
        uint8_t buf[64];
        memset(buf, 0xCC, sizeof(buf));
        Arena a;
        arena_init(&a, buf, sizeof(buf));
        void *ov = arena_calloc_aligned(&a, (SIZE_MAX / 4u) + 2u, 4u, 8u);
        uint32_t *arr = (uint32_t *)arena_calloc_aligned(&a, 4u, sizeof(uint32_t), 16u);
        int zeroed = (arr != NULL && arr[0] == 0u && arr[1] == 0u && arr[2] == 0u && arr[3] == 0u);
        if (ov == NULL && zeroed) passed++;
        else printf("FAIL calloc_overflow_and_zero: ov=%p zeroed=%d\n", ov, zeroed);
    }

    /* 5. Rewind rejects forward marks (mark > current offset) */
    {
        uint8_t buf[64];
        Arena a;
        arena_init(&a, buf, sizeof(buf));
        (void)arena_alloc_aligned(&a, 12u, 4u);
        size_t m = arena_mark(&a);
        (void)arena_alloc_aligned(&a, 16u, 4u);
        int ok1 = (arena_rewind(&a, m) == 0 && arena_mark(&a) == m);
        int bad_fwd = arena_rewind(&a, m + 4u);
        if (ok1 && bad_fwd == -1 && arena_mark(&a) == m) passed++;
        else printf("FAIL rewind_forward_guard: ok1=%d bad_fwd=%d\n", ok1, bad_fwd);
    }

    /* 6. Zero-size aligned allocation aligns cursor without overrunning cap */
    {
        uint8_t buf[64];
        Arena a;
        arena_init(&a, buf, 16u);
        (void)arena_alloc_aligned(&a, 3u, 1u);
        void *z = arena_alloc_aligned(&a, 0u, 8u);
        if (z != NULL && ((uintptr_t)z % 8u) == 0u && arena_mark(&a) <= 16u) passed++;
        else printf("FAIL zero_size_aligned: z=%p off=%zu\n", z, arena_mark(&a));
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_ARENA_HID_C = r"""#include "arena.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    int passed = 0;
    const int total = 10;

    /* H1: Null backing with cap==0 init succeeds, alloc returns NULL cleanly */
    {
        Arena a;
        if (arena_init(&a, NULL, 0u) == 0 &&
            arena_alloc_aligned(&a, 0u, 1u) == NULL &&
            arena_init(&a, NULL, 8u) == -1 &&
            arena_init(NULL, NULL, 0u) == -1) passed++;
        else printf("FAIL h1_null_init\n");
    }

    /* H2: High alignment 4096 inside 8192 heap block */
    {
        uint8_t *raw = (uint8_t *)malloc(8192u);
        Arena a;
        arena_init(&a, raw + 17u, 8000u);
        void *p = arena_alloc_aligned(&a, 128u, 4096u);
        int ok = (p != NULL && ((uintptr_t)p % 4096u) == 0u && (uint8_t *)p + 128u <= raw + 17u + 8000u);
        free(raw);
        if (ok) passed++;
        else printf("FAIL h2_align_4096\n");
    }

    /* H3: Zero-size alloc fails when alignment padding alone exceeds remaining capacity */
    {
        uint8_t *raw = (uint8_t *)malloc(128u);
        /* Pick a start address that is congruent to 1 mod 32 so pad to 32 is 31 bytes */
        uintptr_t addr = (uintptr_t)raw;
        size_t shift = (33u - (size_t)(addr % 32u)) % 32u;
        Arena a;
        arena_init(&a, raw + shift, 16u); /* only 16 bytes cap, needs 31 bytes pad! */
        void *z = arena_alloc_aligned(&a, 0u, 32u);
        int ok = (z == NULL && arena_mark(&a) == 0u);
        free(raw);
        if (ok) passed++;
        else printf("FAIL h3_zero_size_pad_exceeds_cap\n");
    }

    /* H4: Exact-fit boundary allocation */
    {
        uint8_t *raw = (uint8_t *)malloc(32u);
        Arena a;
        arena_init(&a, raw, 32u);
        uint8_t *p1 = (uint8_t *)arena_alloc_aligned(&a, 32u, 1u);
        void *p2 = arena_alloc_aligned(&a, 1u, 1u);
        if (p1 != NULL) memset(p1, 0x5A, 32u);
        int ok = (p1 == raw && p2 == NULL && arena_mark(&a) == 32u);
        free(raw);
        if (ok) passed++;
        else printf("FAIL h4_exact_fit\n");
    }

    /* H5: Huge align (SIZE_MAX/2 + 1) when exceeding cap returns NULL safely */
    {
        uint8_t buf[64];
        Arena a;
        arena_init(&a, buf, sizeof(buf));
        size_t big_pow2 = ((size_t)1u << (sizeof(size_t) * 8u - 1u));
        (void)arena_alloc_aligned(&a, 1u, 1u);
        void *p = arena_alloc_aligned(&a, 1u, big_pow2);
        if (p == NULL && arena_mark(&a) == 1u) passed++;
        else printf("FAIL h5_huge_pow2_align\n");
    }

    /* H6: Nested mark -> alloc -> write -> rewind -> reuse zeros cleanly with calloc */
    {
        uint8_t buf[128];
        Arena a;
        arena_init(&a, buf, sizeof(buf));
        size_t m0 = arena_mark(&a);
        uint8_t *p = (uint8_t *)arena_alloc_aligned(&a, 48u, 8u);
        memset(p, 0xFF, 48u);
        arena_rewind(&a, m0);
        uint8_t *q = (uint8_t *)arena_calloc_aligned(&a, 6u, 8u, 8u);
        int ok = (q == p);
        for (int i = 0; i < 48 && ok; i++) if (q[i] != 0u) ok = 0;
        if (ok) passed++;
        else printf("FAIL h6_rewind_calloc_reuse\n");
    }

    /* H7: Calloc with count == 0 or elem_size == 0 */
    {
        uint8_t buf[32];
        Arena a;
        arena_init(&a, buf, sizeof(buf));
        void *p1 = arena_calloc_aligned(&a, 0u, SIZE_MAX, 4u);
        void *p2 = arena_calloc_aligned(&a, SIZE_MAX, 0u, 8u);
        if (p1 != NULL && ((uintptr_t)p1 % 4u) == 0u &&
            p2 != NULL && ((uintptr_t)p2 % 8u) == 0u) passed++;
        else printf("FAIL h7_calloc_zero_factor\n");
    }

    /* H8: Non-overlapping disjointness across 16 mixed-alignment allocations */
    {
        uint8_t *raw = (uint8_t *)malloc(1024u);
        Arena a;
        arena_init(&a, raw + 1u, 1000u);
        uintptr_t starts[16], ends[16];
        const size_t aligns[4] = {1u, 8u, 16u, 64u};
        int ok = 1;
        for (int i = 0; i < 16; i++) {
            size_t sz = (size_t)(i * 3 + 5);
            size_t al = aligns[i & 3];
            uint8_t *p = (uint8_t *)arena_alloc_aligned(&a, sz, al);
            if (!p || ((uintptr_t)p % al) != 0u) { ok = 0; break; }
            memset(p, (int)(i + 1), sz);
            starts[i] = (uintptr_t)p;
            ends[i] = (uintptr_t)(p + sz);
            if (i > 0 && starts[i] < ends[i - 1]) ok = 0;
        }
        free(raw);
        if (ok) passed++;
        else printf("FAIL h8_disjoint_mixed_aligns\n");
    }

    /* H9: Rewind to current offset (no-op) succeeds; rewind > cap rejected */
    {
        uint8_t buf[16];
        Arena a;
        arena_init(&a, buf, sizeof(buf));
        (void)arena_alloc_aligned(&a, 7u, 1u);
        if (arena_rewind(&a, 7u) == 0 && arena_rewind(&a, 8u) == -1 && arena_rewind(&a, 99u) == -1) passed++;
        else printf("FAIL h9_rewind_bounds\n");
    }

    /* H10: All odd numbers in 3..63 rejected as alignments */
    {
        uint8_t buf[64];
        Arena a;
        arena_init(&a, buf, sizeof(buf));
        int ok = 1;
        for (size_t al = 3u; al < 64u; al += 2u) {
            if (arena_alloc_aligned(&a, 1u, al) != NULL) ok = 0;
        }
        if (ok && arena_mark(&a) == 0u) passed++;
        else printf("FAIL h10_odd_alignments\n");
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ============================================================================
# Task 5: c11_algo_robin_hood_ht (Domain: c11_algo, Canary: True)
# ============================================================================

_RH_H = r"""#ifndef C7_RH_HT_H
#define C7_RH_HT_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t key;
    uint64_t val;
    uint32_t psl;
    uint8_t  occupied;
} RhSlot;

typedef struct {
    RhSlot *slots;
    size_t  cap;
    size_t  count;
} RhTable;

int  rh_init(RhTable *ht, size_t initial_cap);
void rh_free(RhTable *ht);
int  rh_put(RhTable *ht, uint64_t key, uint64_t val);
int  rh_get(const RhTable *ht, uint64_t key, uint64_t *out_val);
int  rh_del(RhTable *ht, uint64_t key);

#endif
"""

_RH_STARTER_C = r"""#include "rh_ht.h"
#include <stdlib.h>

static uint64_t rh_hash(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebULL;
    return k ^ (k >> 31);
}

int rh_init(RhTable *ht, size_t initial_cap) {
    if (ht == NULL) return -1;
    size_t cap = 8u;
    while (cap < initial_cap) cap <<= 1u;
    ht->slots = (RhSlot *)calloc(cap, sizeof(RhSlot));
    if (ht->slots == NULL) return -1;
    ht->cap = cap;
    ht->count = 0u;
    return 0;
}

void rh_free(RhTable *ht) {
    if (ht != NULL) {
        free(ht->slots);
        ht->slots = NULL;
        ht->cap = ht->count = 0u;
    }
}

static int rh_grow(RhTable *ht) {
    RhTable next;
    if (rh_init(&next, ht->cap * 2u) != 0) return -1;
    for (size_t i = 0u; i < ht->cap; i++) {
        if (ht->slots[i].occupied) (void)rh_put(&next, ht->slots[i].key, ht->slots[i].val);
    }
    free(ht->slots);
    *ht = next;
    return 0;
}

int rh_put(RhTable *ht, uint64_t key, uint64_t val) {
    if (ht == NULL || ht->slots == NULL) return -1;
    if ((ht->count + 1u) * 4u > ht->cap * 3u) {
        if (rh_grow(ht) != 0) return -1;
    }
    size_t mask = ht->cap - 1u;
    size_t idx = (size_t)(rh_hash(key) & mask);
    uint32_t dist = 0u;
    uint64_t cur_k = key, cur_v = val;
    for (;;) {
        RhSlot *s = &ht->slots[idx];
        if (!s->occupied) {
            s->key = cur_k;
            s->val = cur_v;
            s->psl = dist;
            s->occupied = 1u;
            ht->count++;
            return 1;
        }
        if (s->key == key && dist == 0u) {
            s->val = val;
            return 0;
        }
        if (s->psl < dist) {
            uint64_t tk = s->key, tv = s->val;
            uint32_t tp = s->psl;
            s->key = cur_k; s->val = cur_v; s->psl = dist;
            cur_k = tk; cur_v = tv; dist = tp;
        }
        idx = (idx + 1u) & mask;
        dist++;
    }
}

int rh_get(const RhTable *ht, uint64_t key, uint64_t *out_val) {
    if (ht == NULL || ht->slots == NULL) return 0;
    size_t mask = ht->cap - 1u, idx = (size_t)(rh_hash(key) & mask);
    uint32_t dist = 0u;
    while (ht->slots[idx].occupied && dist <= ht->slots[idx].psl) {
        if (ht->slots[idx].key == key) {
            if (out_val != NULL) *out_val = ht->slots[idx].val;
            return 1;
        }
        idx = (idx + 1u) & mask;
        dist++;
    }
    return 0;
}

int rh_del(RhTable *ht, uint64_t key) {
    if (ht == NULL || ht->slots == NULL) return 0;
    size_t mask = ht->cap - 1u, idx = (size_t)(rh_hash(key) & mask);
    uint32_t dist = 0u;
    while (ht->slots[idx].occupied && dist <= ht->slots[idx].psl) {
        if (ht->slots[idx].key == key) {
            while (idx + 1u < ht->cap && ht->slots[idx + 1u].occupied && ht->slots[idx + 1u].psl > 0u) {
                ht->slots[idx] = ht->slots[idx + 1u];
                idx++;
            }
            ht->slots[idx].occupied = 0u;
            ht->count--;
            return 1;
        }
        idx = (idx + 1u) & mask;
        dist++;
    }
    return 0;
}
"""

_RH_REF_C = r"""#include "rh_ht.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rh_hash(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebULL;
    k ^= k >> 31;
    return k;
}

int rh_init(RhTable *ht, size_t initial_cap) {
    if (ht == NULL) {
        return -1;
    }
    size_t cap = 8u;
    while (cap < initial_cap) {
        if (cap > (SIZE_MAX >> 1u)) {
            return -1;
        }
        cap <<= 1u;
    }
    ht->slots = (RhSlot *)calloc(cap, sizeof(RhSlot));
    if (ht->slots == NULL) {
        return -1;
    }
    ht->cap = cap;
    ht->count = 0u;
    return 0;
}

void rh_free(RhTable *ht) {
    if (ht != NULL) {
        free(ht->slots);
        ht->slots = NULL;
        ht->cap = 0u;
        ht->count = 0u;
    }
}

static void rh_insert_fresh(RhSlot *slots, size_t mask, uint64_t key, uint64_t val) {
    size_t idx = (size_t)(rh_hash(key) & mask);
    uint32_t dist = 0u;
    for (;;) {
        RhSlot *s = &slots[idx];
        if (!s->occupied) {
            s->key = key;
            s->val = val;
            s->psl = dist;
            s->occupied = 1u;
            return;
        }
        if (s->psl < dist) {
            uint64_t tk = s->key, tv = s->val;
            uint32_t tp = s->psl;
            s->key = key;
            s->val = val;
            s->psl = dist;
            key = tk;
            val = tv;
            dist = tp;
        }
        idx = (idx + 1u) & mask;
        dist++;
    }
}

static int rh_grow(RhTable *ht) {
    if (ht->cap > (SIZE_MAX >> 1u)) {
        return -1;
    }
    size_t new_cap = ht->cap << 1u;
    RhSlot *new_slots = (RhSlot *)calloc(new_cap, sizeof(RhSlot));
    if (new_slots == NULL) {
        return -1;
    }
    size_t new_mask = new_cap - 1u;
    for (size_t i = 0u; i < ht->cap; i++) {
        if (ht->slots[i].occupied) {
            rh_insert_fresh(new_slots, new_mask, ht->slots[i].key, ht->slots[i].val);
        }
    }
    free(ht->slots);
    ht->slots = new_slots;
    ht->cap = new_cap;
    return 0;
}

static RhSlot *rh_find_slot(const RhTable *ht, uint64_t key, size_t *out_idx) {
    size_t mask = ht->cap - 1u;
    size_t idx = (size_t)(rh_hash(key) & mask);
    uint32_t dist = 0u;
    while (ht->slots[idx].occupied && dist <= ht->slots[idx].psl) {
        if (ht->slots[idx].key == key) {
            if (out_idx != NULL) {
                *out_idx = idx;
            }
            return &ht->slots[idx];
        }
        idx = (idx + 1u) & mask;
        dist++;
    }
    return NULL;
}

int rh_put(RhTable *ht, uint64_t key, uint64_t val) {
    if (ht == NULL || ht->slots == NULL || ht->cap == 0u) {
        return -1;
    }
    RhSlot *existing = rh_find_slot(ht, key, NULL);
    if (existing != NULL) {
        existing->val = val;
        return 0;
    }
    if (ht->count >= (ht->cap * 3u) / 4u) {
        if (rh_grow(ht) != 0) {
            return -1;
        }
    }
    rh_insert_fresh(ht->slots, ht->cap - 1u, key, val);
    ht->count++;
    return 1;
}

int rh_get(const RhTable *ht, uint64_t key, uint64_t *out_val) {
    if (ht == NULL || ht->slots == NULL || ht->cap == 0u) {
        return 0;
    }
    const RhSlot *s = rh_find_slot(ht, key, NULL);
    if (s == NULL) {
        return 0;
    }
    if (out_val != NULL) {
        *out_val = s->val;
    }
    return 1;
}

int rh_del(RhTable *ht, uint64_t key) {
    if (ht == NULL || ht->slots == NULL || ht->cap == 0u) {
        return 0;
    }
    size_t idx = 0u;
    if (rh_find_slot(ht, key, &idx) == NULL) {
        return 0;
    }
    size_t mask = ht->cap - 1u;
    for (;;) {
        size_t next = (idx + 1u) & mask;
        if (!ht->slots[next].occupied || ht->slots[next].psl == 0u) {
            ht->slots[idx].occupied = 0u;
            ht->slots[idx].psl = 0u;
            ht->count--;
            return 1;
        }
        ht->slots[idx] = ht->slots[next];
        ht->slots[idx].psl--;
        idx = next;
    }
}
"""

_RH_PUB_C = r"""#include "rh_ht.h"
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>

int main(void) {
    int passed = 0;
    const int total = 6;

    /* 1. Sentinel extremes: key 0 and UINT64_MAX */
    {
        RhTable ht;
        rh_init(&ht, 8u);
        int r1 = rh_put(&ht, 0ULL, 111ULL);
        int r2 = rh_put(&ht, UINT64_MAX, 222ULL);
        uint64_t v0 = 0ULL, vmax = 0ULL;
        if (r1 == 1 && r2 == 1 && rh_get(&ht, 0ULL, &v0) == 1 && v0 == 111ULL &&
            rh_get(&ht, UINT64_MAX, &vmax) == 1 && vmax == 222ULL) passed++;
        else printf("FAIL extremes_0_and_u64max\n");
        rh_free(&ht);
    }

    /* 2. Duplicate update when target key sits at PSL > 0 must update in-place without growing count */
    {
        RhTable ht;
        rh_init(&ht, 16u);
        for (uint64_t k = 1ULL; k <= 10ULL; k++) {
            (void)rh_put(&ht, k * 17ULL, k);
        }
        size_t before = ht.count;
        int ok = 1;
        for (uint64_t k = 1ULL; k <= 10ULL; k++) {
            if (rh_put(&ht, k * 17ULL, k + 1000ULL) != 0) ok = 0;
        }
        for (uint64_t k = 1ULL; k <= 10ULL; k++) {
            uint64_t v = 0ULL;
            if (!rh_get(&ht, k * 17ULL, &v) || v != k + 1000ULL) ok = 0;
        }
        if (ok && ht.count == before) passed++;
        else printf("FAIL duplicate_update_nonzero_psl: count=%zu before=%zu ok=%d\n", ht.count, before, ok);
        rh_free(&ht);
    }

    /* 3. Backshift deletion wrapping across slot (cap - 1) -> 0 + PSL decrement */
    {
        RhTable ht;
        rh_init(&ht, 8u);
        /* Insert 6 keys into cap=8 (load 75%) forcing probe chains across 7 -> 0, then delete & lookup */
        uint64_t keys[6];
        for (int i = 0; i < 6; i++) {
            keys[i] = (uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL;
            (void)rh_put(&ht, keys[i], (uint64_t)(100 + i));
        }
        int ok = 1;
        for (int i = 0; i < 6; i++) {
            if (rh_del(&ht, keys[i]) != 1) ok = 0;
            if (rh_get(&ht, keys[i], NULL) != 0) ok = 0;
            for (int j = i + 1; j < 6; j++) {
                uint64_t v = 0ULL;
                if (rh_get(&ht, keys[j], &v) != 1 || v != (uint64_t)(100 + j)) ok = 0;
            }
        }
        if (ok && ht.count == 0u) passed++;
        else printf("FAIL backshift_wrap_and_psl: ok=%d count=%zu\n", ok, ht.count);
        rh_free(&ht);
    }

    /* 4. Repeated insert-delete churn at bounded occupancy stays at fixed capacity */
    {
        RhTable ht;
        rh_init(&ht, 8u);
        int ok = 1;
        for (uint64_t step = 1ULL; step <= 2000ULL; step++) {
            if (rh_put(&ht, step, step * 3ULL) != 1) ok = 0;
            if (step > 4ULL) {
                if (rh_del(&ht, step - 4ULL) != 1) ok = 0;
            }
        }
        if (ok && ht.count == 4u && ht.cap == 8u) passed++;
        else printf("FAIL bounded_churn_no_bloat: ok=%d count=%zu cap=%zu\n", ok, ht.count, ht.cap);
        rh_free(&ht);
    }

    /* 5. Multi-resize growth to 500 entries and full deletion */
    {
        RhTable ht;
        rh_init(&ht, 8u);
        int ok = 1;
        for (uint64_t k = 0ULL; k < 500ULL; k++) {
            if (rh_put(&ht, k ^ 0x55AA55AAULL, k + 7ULL) != 1) ok = 0;
        }
        for (uint64_t k = 0ULL; k < 500ULL; k++) {
            uint64_t v = 0ULL;
            if (rh_get(&ht, k ^ 0x55AA55AAULL, &v) != 1 || v != k + 7ULL) ok = 0;
        }
        if (ok && ht.count == 500u) passed++;
        else printf("FAIL multi_resize_500: ok=%d count=%zu\n", ok, ht.count);
        rh_free(&ht);
    }

    /* 6. Updating an existing key at 75% load threshold must NOT trigger unnecessary resize */
    {
        RhTable ht;
        rh_init(&ht, 8u);
        for (uint64_t k = 1ULL; k <= 6ULL; k++) (void)rh_put(&ht, k, k);
        size_t cap_before = ht.cap;
        int rc = rh_put(&ht, 3ULL, 999ULL);
        uint64_t v = 0ULL;
        (void)rh_get(&ht, 3ULL, &v);
        if (rc == 0 && ht.cap == cap_before && v == 999ULL) passed++;
        else printf("FAIL update_at_threshold_no_resize: rc=%d cap=%zu->%zu\n", rc, cap_before, ht.cap);
        rh_free(&ht);
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_RH_HID_C = r"""#include "rh_ht.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(void) {
    int passed = 0;
    const int total = 10;

    /* H1: Null safety */
    if (rh_init(NULL, 8u) == -1 && rh_put(NULL, 1ULL, 1ULL) == -1 &&
        rh_get(NULL, 1ULL, NULL) == 0 && rh_del(NULL, 1ULL) == 0) {
        rh_free(NULL);
        passed++;
    } else printf("FAIL h1_null_safety\n");

    /* H2: Non-power-of-two initial_cap rounds up to power of two >= 8 */
    {
        RhTable ht1, ht2;
        rh_init(&ht1, 0u);
        rh_init(&ht2, 19u);
        int ok = (ht1.cap == 8u && ht2.cap == 32u);
        rh_free(&ht1);
        rh_free(&ht2);
        if (ok) passed++;
        else printf("FAIL h2_cap_rounding\n");
    }

    /* H3: Deleting non-existent key returns 0 without mutating count */
    {
        RhTable ht;
        rh_init(&ht, 8u);
        for (uint64_t i = 0; i < 6; i++) rh_put(&ht, i * 10ULL, i);
        int ok = (rh_del(&ht, 999ULL) == 0 && ht.count == 6u);
        rh_free(&ht);
        if (ok) passed++;
        else printf("FAIL h3_del_missing\n");
    }

    /* H4: Double delete returns 1 then 0 */
    {
        RhTable ht;
        rh_init(&ht, 8u);
        rh_put(&ht, 42ULL, 100ULL);
        int r1 = rh_del(&ht, 42ULL);
        int r2 = rh_del(&ht, 42ULL);
        int ok = (r1 == 1 && r2 == 0 && ht.count == 0u);
        rh_free(&ht);
        if (ok) passed++;
        else printf("FAIL h4_double_del\n");
    }

    /* H5: rh_get with out_val == NULL */
    {
        RhTable ht;
        rh_init(&ht, 8u);
        rh_put(&ht, 77ULL, 88ULL);
        int ok = (rh_get(&ht, 77ULL, NULL) == 1 && rh_get(&ht, 78ULL, NULL) == 0);
        rh_free(&ht);
        if (ok) passed++;
        else printf("FAIL h5_get_null_out\n");
    }

    /* H6: PSL invariant audit after mixed insertions and deletions across wrap */
    {
        RhTable ht;
        rh_init(&ht, 16u);
        uint64_t k12[12], k20[20];
        uint64_t seed = 0x12345678ULL;
        for (int i = 0; i < 12; i++) {
            k12[i] = splitmix64(&seed);
            rh_put(&ht, k12[i], (uint64_t)i);
        }
        for (int i = 0; i < 6; i++) rh_del(&ht, k12[i]);
        int ok = (ht.count == 6u);
        uint64_t seed2 = 0x87654321ULL;
        for (int i = 0; i < 20; i++) {
            k20[i] = splitmix64(&seed2);
            rh_put(&ht, k20[i], (uint64_t)(i + 50));
        }
        for (int i = 0; i < 6; i++) if (rh_get(&ht, k12[i], NULL) != 0) ok = 0;
        for (int i = 6; i < 12; i++) {
            uint64_t v = 0ULL;
            if (rh_get(&ht, k12[i], &v) != 1 || v != (uint64_t)i) ok = 0;
        }
        for (int i = 0; i < 20; i++) {
            uint64_t v = 0ULL;
            if (rh_get(&ht, k20[i], &v) != 1 || v != (uint64_t)(i + 50)) ok = 0;
        }
        if (ok && ht.count == 26u) passed++;
        else printf("FAIL h6_psl_wrap_audit\n");
        rh_free(&ht);
    }

    /* H7..H10: 4 Randomized 20,000-op differential stress tests over key universe [0..511] (mapped via arbitrary 64-bit keys) */
    for (int trial = 0; trial < 4; trial++) {
        enum { U = 512 };
        uint64_t u_keys[U];
        uint64_t ref_vals[U];
        uint8_t  ref_pres[U];
        memset(ref_vals, 0, sizeof(ref_vals));
        memset(ref_pres, 0, sizeof(ref_pres));

        uint64_t rng = 0xBEEF0000ULL + (uint64_t)trial * 1337ULL;
        u_keys[0] = 0ULL;
        u_keys[1] = UINT64_MAX;
        for (int i = 2; i < U; i++) {
            /* Guarantee distinct 64-bit keys */
            u_keys[i] = ((uint64_t)i << 48) ^ splitmix64(&rng);
            if (u_keys[i] == 0ULL || u_keys[i] == UINT64_MAX) u_keys[i] = (uint64_t)i + 2ULL;
        }

        RhTable ht;
        rh_init(&ht, 8u);
        size_t ref_cnt = 0u;
        int ok = 1;

        for (int op_i = 0; op_i < 20000 && ok; op_i++) {
            uint32_t idx = (uint32_t)(splitmix64(&rng) % U);
            uint32_t act = (uint32_t)(splitmix64(&rng) % 10u);
            uint64_t k = u_keys[idx];
            if (act < 5u) {
                uint64_t v = splitmix64(&rng);
                int rc = rh_put(&ht, k, v);
                int exp_rc = ref_pres[idx] ? 0 : 1;
                if (rc != exp_rc) { ok = 0; break; }
                if (!ref_pres[idx]) { ref_pres[idx] = 1u; ref_cnt++; }
                ref_vals[idx] = v;
            } else if (act < 8u) {
                uint64_t v = 0ULL;
                int rc = rh_get(&ht, k, &v);
                if (rc != (int)ref_pres[idx] || (rc == 1 && v != ref_vals[idx])) { ok = 0; break; }
            } else {
                int rc = rh_del(&ht, k);
                if (rc != (int)ref_pres[idx]) { ok = 0; break; }
                if (ref_pres[idx]) { ref_pres[idx] = 0u; ref_cnt--; }
            }
            if (ht.count != ref_cnt) { ok = 0; break; }
        }
        for (int i = 0; i < U && ok; i++) {
            uint64_t v = 0ULL;
            int rc = rh_get(&ht, u_keys[i], &v);
            if (rc != (int)ref_pres[i] || (rc == 1 && v != ref_vals[i])) ok = 0;
        }
        rh_free(&ht);
        if (ok) passed++;
        else printf("FAIL h%d_20k_differential\n", 7 + trial);
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ============================================================================
# Task 6: c11_algo_segtree_lazy (Domain: c11_algo, Canary: False)
# ============================================================================

_SEG_H = r"""#ifndef C7_SEGTREE_H
#define C7_SEGTREE_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    size_t   n;
    int64_t *min_v;
    int64_t *sum_v;
    int64_t *lazy;
} SegTree;

int  segtree_init(SegTree *st, const int64_t *init_vals, size_t n);
void segtree_free(SegTree *st);
int  segtree_range_add(SegTree *st, size_t ql, size_t qr, int64_t delta);
int  segtree_query(SegTree *st, size_t ql, size_t qr, int64_t *out_min, int64_t *out_sum);

#endif
"""

_SEG_STARTER_C = r"""#include "segtree.h"
#include <limits.h>
#include <stdlib.h>

static void seg_build(SegTree *st, const int64_t *vals, size_t idx, size_t l, size_t r) {
    st->lazy[idx] = 0;
    if (l == r) {
        int64_t v = vals ? vals[l] : 0;
        st->min_v[idx] = v;
        st->sum_v[idx] = v;
        return;
    }
    size_t mid = (l + r) / 2u;
    seg_build(st, vals, idx * 2u, l, mid);
    seg_build(st, vals, idx * 2u + 1u, mid + 1u, r);
    int64_t lm = st->min_v[idx * 2u], rm = st->min_v[idx * 2u + 1u];
    st->min_v[idx] = (lm < rm) ? lm : rm;
    st->sum_v[idx] = st->sum_v[idx * 2u] + st->sum_v[idx * 2u + 1u];
}

int segtree_init(SegTree *st, const int64_t *init_vals, size_t n) {
    if (st == NULL || n == 0u) {
        return -1;
    }
    st->n = n;
    st->min_v = (int64_t *)calloc(4u * n, sizeof(int64_t));
    st->sum_v = (int64_t *)calloc(4u * n, sizeof(int64_t));
    st->lazy  = (int64_t *)calloc(4u * n, sizeof(int64_t));
    if (!st->min_v || !st->sum_v || !st->lazy) {
        segtree_free(st);
        return -1;
    }
    seg_build(st, init_vals, 1u, 0u, n - 1u);
    return 0;
}

void segtree_free(SegTree *st) {
    if (st != NULL) {
        free(st->min_v);
        free(st->sum_v);
        free(st->lazy);
        st->min_v = st->sum_v = st->lazy = NULL;
        st->n = 0u;
    }
}

static void seg_push(SegTree *st, size_t idx) {
    int64_t lz = st->lazy[idx];
    if (lz != 0) {
        size_t lc = idx * 2u, rc = idx * 2u + 1u;
        st->lazy[lc] = lz;
        st->lazy[rc] = lz;
        st->min_v[lc] += lz;
        st->min_v[rc] += lz;
        st->sum_v[lc] += lz;
        st->sum_v[rc] += lz;
        st->lazy[idx] = 0;
    }
}

static void seg_add(SegTree *st, size_t idx, size_t l, size_t r,
                    size_t ql, size_t qr, int64_t delta) {
    if (ql <= l && r <= qr) {
        st->min_v[idx] += delta;
        st->sum_v[idx] += (int)((r - l + 1u) * (size_t)delta);
        st->lazy[idx] += delta;
        return;
    }
    seg_push(st, idx);
    size_t mid = (l + r) / 2u;
    if (ql <= mid) seg_add(st, idx * 2u, l, mid, ql, qr, delta);
    if (qr > mid)  seg_add(st, idx * 2u + 1u, mid + 1u, r, ql, qr, delta);
    int64_t lm = st->min_v[idx * 2u], rm = st->min_v[idx * 2u + 1u];
    st->min_v[idx] = (lm < rm) ? lm : rm;
    st->sum_v[idx] = st->sum_v[idx * 2u] + st->sum_v[idx * 2u + 1u];
}

int segtree_range_add(SegTree *st, size_t ql, size_t qr, int64_t delta) {
    if (!st || ql > qr || qr >= st->n - 1u) {
        return -1;
    }
    seg_add(st, 1u, 0u, st->n - 1u, ql, qr, delta);
    return 0;
}

static void seg_qry(SegTree *st, size_t idx, size_t l, size_t r,
                    size_t ql, size_t qr, int64_t *mn, int64_t *sm) {
    if (ql <= l && r <= qr) {
        if (st->min_v[idx] < *mn) *mn = st->min_v[idx];
        *sm += st->sum_v[idx];
        return;
    }
    seg_push(st, idx);
    size_t mid = (l + r) / 2u;
    if (ql <= mid) seg_qry(st, idx * 2u, l, mid, ql, qr, mn, sm);
    if (qr > mid)  seg_qry(st, idx * 2u + 1u, mid + 1u, r, ql, qr, mn, sm);
}

int segtree_query(SegTree *st, size_t ql, size_t qr, int64_t *out_min, int64_t *out_sum) {
    if (!st || ql > qr || qr >= st->n) {
        return -1;
    }
    int64_t mn = INT_MAX;
    int64_t sm = 0;
    seg_qry(st, 1u, 0u, st->n - 1u, ql, qr, &mn, &sm);
    if (out_min) *out_min = mn;
    if (out_sum) *out_sum = sm;
    return 0;
}
"""

_SEG_REF_C = r"""#include "segtree.h"
#include <limits.h>
#include <stdlib.h>

static void seg_apply(SegTree *st, size_t idx, size_t l, size_t r, int64_t delta) {
    int64_t span = (int64_t)(r - l + 1u);
    st->min_v[idx] += delta;
    st->sum_v[idx] += span * delta;
    st->lazy[idx]  += delta;
}

static void seg_push(SegTree *st, size_t idx, size_t l, size_t r) {
    int64_t lz = st->lazy[idx];
    if (lz != 0 && l < r) {
        size_t mid = l + (r - l) / 2u;
        seg_apply(st, idx * 2u, l, mid, lz);
        seg_apply(st, idx * 2u + 1u, mid + 1u, r, lz);
        st->lazy[idx] = 0;
    }
}

static void seg_pull(SegTree *st, size_t idx) {
    int64_t lm = st->min_v[idx * 2u];
    int64_t rm = st->min_v[idx * 2u + 1u];
    st->min_v[idx] = (lm < rm) ? lm : rm;
    st->sum_v[idx] = st->sum_v[idx * 2u] + st->sum_v[idx * 2u + 1u];
}

static void seg_build(SegTree *st, const int64_t *vals, size_t idx, size_t l, size_t r) {
    st->lazy[idx] = 0;
    if (l == r) {
        int64_t v = (vals != NULL) ? vals[l] : 0;
        st->min_v[idx] = v;
        st->sum_v[idx] = v;
        return;
    }
    size_t mid = l + (r - l) / 2u;
    seg_build(st, vals, idx * 2u, l, mid);
    seg_build(st, vals, idx * 2u + 1u, mid + 1u, r);
    seg_pull(st, idx);
}

int segtree_init(SegTree *st, const int64_t *init_vals, size_t n) {
    if (st == NULL || n == 0u || n > (SIZE_MAX / (4u * sizeof(int64_t)))) {
        return -1;
    }
    st->n = n;
    size_t nodes = 4u * n + 4u;
    st->min_v = (int64_t *)calloc(nodes, sizeof(int64_t));
    st->sum_v = (int64_t *)calloc(nodes, sizeof(int64_t));
    st->lazy  = (int64_t *)calloc(nodes, sizeof(int64_t));
    if (st->min_v == NULL || st->sum_v == NULL || st->lazy == NULL) {
        segtree_free(st);
        return -1;
    }
    seg_build(st, init_vals, 1u, 0u, n - 1u);
    return 0;
}

void segtree_free(SegTree *st) {
    if (st != NULL) {
        free(st->min_v);
        free(st->sum_v);
        free(st->lazy);
        st->min_v = NULL;
        st->sum_v = NULL;
        st->lazy  = NULL;
        st->n = 0u;
    }
}

static void seg_add(SegTree *st, size_t idx, size_t l, size_t r,
                    size_t ql, size_t qr, int64_t delta) {
    if (ql <= l && r <= qr) {
        seg_apply(st, idx, l, r, delta);
        return;
    }
    seg_push(st, idx, l, r);
    size_t mid = l + (r - l) / 2u;
    if (ql <= mid) {
        seg_add(st, idx * 2u, l, mid, ql, qr, delta);
    }
    if (qr > mid) {
        seg_add(st, idx * 2u + 1u, mid + 1u, r, ql, qr, delta);
    }
    seg_pull(st, idx);
}

int segtree_range_add(SegTree *st, size_t ql, size_t qr, int64_t delta) {
    if (st == NULL || st->min_v == NULL || st->n == 0u || ql > qr || qr >= st->n) {
        return -1;
    }
    if (delta != 0) {
        seg_add(st, 1u, 0u, st->n - 1u, ql, qr, delta);
    }
    return 0;
}

static void seg_qry(SegTree *st, size_t idx, size_t l, size_t r,
                    size_t ql, size_t qr, int64_t *mn, int64_t *sm) {
    if (ql <= l && r <= qr) {
        if (st->min_v[idx] < *mn) {
            *mn = st->min_v[idx];
        }
        *sm += st->sum_v[idx];
        return;
    }
    seg_push(st, idx, l, r);
    size_t mid = l + (r - l) / 2u;
    if (ql <= mid) {
        seg_qry(st, idx * 2u, l, mid, ql, qr, mn, sm);
    }
    if (qr > mid) {
        seg_qry(st, idx * 2u + 1u, mid + 1u, r, ql, qr, mn, sm);
    }
}

int segtree_query(SegTree *st, size_t ql, size_t qr, int64_t *out_min, int64_t *out_sum) {
    if (st == NULL || st->min_v == NULL || st->n == 0u || ql > qr || qr >= st->n) {
        return -1;
    }
    int64_t mn = INT64_MAX;
    int64_t sm = 0;
    seg_qry(st, 1u, 0u, st->n - 1u, ql, qr, &mn, &sm);
    if (out_min != NULL) {
        *out_min = mn;
    }
    if (out_sum != NULL) {
        *out_sum = sm;
    }
    return 0;
}
"""

_SEG_PUB_C = r"""#include "segtree.h"
#include <inttypes.h>
#include <stdio.h>

int main(void) {
    int passed = 0;
    const int total = 6;

    /* 1. Full-range update including rightmost index qr == n - 1 */
    {
        const int64_t init[5] = {10, 20, 30, 40, 50};
        SegTree st;
        segtree_init(&st, init, 5u);
        int rc = segtree_range_add(&st, 0u, 4u, 5);
        int64_t mn = 0, sm = 0;
        segtree_query(&st, 0u, 4u, &mn, &sm);
        if (rc == 0 && mn == 15 && sm == 175) passed++;
        else printf("FAIL rightmost_boundary: rc=%d mn=%" PRId64 " sm=%" PRId64 "\n", rc, mn, sm);
        segtree_free(&st);
    }

    /* 2. Stacked overlapping lazy updates before push-down (+= accumulation + child span * lz) */
    {
        SegTree st;
        segtree_init(&st, NULL, 8u);
        segtree_range_add(&st, 0u, 7u, 10);
        segtree_range_add(&st, 0u, 7u, 25);
        segtree_range_add(&st, 2u, 5u, -5);
        int64_t mn = 0, sm = 0;
        segtree_query(&st, 1u, 6u, &mn, &sm);
        /* indices 1,6 have 35; indices 2,3,4,5 have 30 -> min=30, sum = 2*35 + 4*30 = 190 */
        if (mn == 30 && sm == 190) passed++;
        else printf("FAIL stacked_lazy_pushdown: expected mn=30 sm=190, got mn=%" PRId64 " sm=%" PRId64 "\n", mn, sm);
        segtree_free(&st);
    }

    /* 3. 64-bit values > INT32_MAX (min identity INT64_MAX & 64-bit span * delta) */
    {
        const int64_t big[4] = {5000000000LL, 6000000000LL, 7000000000LL, 8000000000LL};
        SegTree st;
        segtree_init(&st, big, 4u);
        segtree_range_add(&st, 0u, 3u, 2000000000LL);
        int64_t mn = 0, sm = 0;
        segtree_query(&st, 0u, 3u, &mn, &sm);
        if (mn == 7000000000LL && sm == 34000000000LL) passed++;
        else printf("FAIL int64_large_values: mn=%" PRId64 " sm=%" PRId64 "\n", mn, sm);
        segtree_free(&st);
    }

    /* 4. Single-element tree N == 1 */
    {
        const int64_t one[1] = {-42};
        SegTree st;
        segtree_init(&st, one, 1u);
        int rc = segtree_range_add(&st, 0u, 0u, 50);
        int64_t mn = 0, sm = 0;
        segtree_query(&st, 0u, 0u, &mn, &sm);
        if (rc == 0 && mn == 8 && sm == 8) passed++;
        else printf("FAIL single_element_n1: rc=%d mn=%" PRId64 " sm=%" PRId64 "\n", rc, mn, sm);
        segtree_free(&st);
    }

    /* 5. Out-of-bounds and inverted [ql, qr] range rejection */
    {
        SegTree st;
        segtree_init(&st, NULL, 6u);
        if (segtree_range_add(&st, 4u, 2u, 1) == -1 &&
            segtree_range_add(&st, 0u, 6u, 1) == -1 &&
            segtree_query(&st, 3u, 1u, NULL, NULL) == -1 &&
            segtree_query(&st, 2u, 6u, NULL, NULL) == -1) passed++;
        else printf("FAIL bounds_rejection\n");
        segtree_free(&st);
    }

    /* 6. Negative numbers & nullable out_min / out_sum pointers */
    {
        const int64_t v[3] = {-100, -20, -300};
        SegTree st;
        segtree_init(&st, v, 3u);
        int64_t mn = 0, sm = 0;
        int r1 = segtree_query(&st, 0u, 2u, &mn, NULL);
        int r2 = segtree_query(&st, 0u, 2u, NULL, &sm);
        if (r1 == 0 && r2 == 0 && mn == -300 && sm == -420) passed++;
        else printf("FAIL negative_and_null_outs: mn=%" PRId64 " sm=%" PRId64 "\n", mn, sm);
        segtree_free(&st);
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_SEG_HID_C = r"""#include "segtree.h"
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(void) {
    int passed = 0;
    const int total = 10;

    /* H1: Invalid init arguments */
    {
        SegTree st;
        if (segtree_init(NULL, NULL, 4u) == -1 && segtree_init(&st, NULL, 0u) == -1) {
            segtree_free(NULL);
            passed++;
        } else printf("FAIL h1_init_args\n");
    }

    /* H2: Point queries across all indices after multi-level updates on prime N=19 */
    {
        SegTree st;
        segtree_init(&st, NULL, 19u);
        int64_t ref[19] = {0};
        for (size_t i = 0; i < 19u; i++) {
            segtree_range_add(&st, i, 18u, (int64_t)(i + 1u));
            for (size_t j = i; j < 19u; j++) ref[j] += (int64_t)(i + 1u);
        }
        int ok = 1;
        for (size_t i = 0; i < 19u; i++) {
            int64_t mn = 0, sm = 0;
            segtree_query(&st, i, i, &mn, &sm);
            if (mn != ref[i] || sm != ref[i]) ok = 0;
        }
        segtree_free(&st);
        if (ok) passed++;
        else printf("FAIL h2_prime19_staircase\n");
    }

    /* H3: Values near 10^14 where 32-bit multiplication or INT32_MAX min fails */
    {
        SegTree st;
        segtree_init(&st, NULL, 1000u);
        segtree_range_add(&st, 0u, 999u, 100000000000LL);
        segtree_range_add(&st, 250u, 749u, 50000000000LL);
        int64_t mn = 0, sm = 0;
        segtree_query(&st, 0u, 999u, &mn, &sm);
        segtree_free(&st);
        if (mn == 100000000000LL && sm == 125000000000000LL) passed++;
        else printf("FAIL h3_10e14_precision: mn=%" PRId64 " sm=%" PRId64 "\n", mn, sm);
    }

    /* H4: Deep alternating +/- cancellations returning exact zero */
    {
        SegTree st;
        segtree_init(&st, NULL, 37u);
        for (int k = 0; k < 50; k++) {
            segtree_range_add(&st, (size_t)(k % 18), (size_t)(18 + (k % 19)), 123456789LL);
            segtree_range_add(&st, (size_t)(k % 18), (size_t)(18 + (k % 19)), -123456789LL);
        }
        int64_t mn = 99, sm = 99;
        segtree_query(&st, 0u, 36u, &mn, &sm);
        segtree_free(&st);
        if (mn == 0 && sm == 0) passed++;
        else printf("FAIL h4_cancellation\n");
    }

    /* H5..H8: 4 Randomized differential oracle tests (N = 13, 64, 127, 250; 2,500 ops each) */
    const size_t ns[4] = {13u, 64u, 127u, 250u};
    for (int t = 0; t < 4; t++) {
        size_t n = ns[t];
        int64_t *ref = (int64_t *)malloc(n * sizeof(int64_t));
        uint64_t rng = 0x777000ULL + (uint64_t)t * 313ULL;
        for (size_t i = 0; i < n; i++) {
            ref[i] = (int64_t)(sm64(&rng) % 20000000000LL) - 10000000000LL;
        }
        SegTree st;
        segtree_init(&st, ref, n);
        int ok = 1;
        for (int step = 0; step < 2500 && ok; step++) {
            size_t a = (size_t)(sm64(&rng) % n);
            size_t b = (size_t)(sm64(&rng) % n);
            size_t l = (a < b) ? a : b;
            size_t r = (a < b) ? b : a;
            if ((sm64(&rng) & 1ULL) == 0ULL) {
                int64_t d = (int64_t)(sm64(&rng) % 10000000000LL) - 5000000000LL;
                if (segtree_range_add(&st, l, r, d) != 0) ok = 0;
                for (size_t i = l; i <= r; i++) ref[i] += d;
            } else {
                int64_t mn = 0, sm = 0;
                if (segtree_query(&st, l, r, &mn, &sm) != 0) ok = 0;
                int64_t emn = INT64_MAX, esm = 0;
                for (size_t i = l; i <= r; i++) {
                    if (ref[i] < emn) emn = ref[i];
                    esm += ref[i];
                }
                if (mn != emn || sm != esm) ok = 0;
            }
        }
        segtree_free(&st);
        free(ref);
        if (ok) passed++;
        else printf("FAIL h%d_diff_n_%zu\n", 5 + t, n);
    }

    /* H9 & H10: Asymptotic O((N+Q) log N) stress on N = 65,536 with 65,536 range adds & queries */
    {
        size_t n = 65536u;
        SegTree st;
        segtree_init(&st, NULL, n);
        for (size_t i = 0; i < n; i++) {
            size_t l = i / 2u;
            size_t r = n - 1u - (i / 4u);
            segtree_range_add(&st, l, r, 3);
        }
        int64_t mn_all = 0, sm_all = 0, mn_mid = 0, sm_mid = 0;
        int ok1 = (segtree_query(&st, 0u, n - 1u, &mn_all, &sm_all) == 0 && mn_all == 6);
        /* Index 32768 is covered by every single interval [i/2, 65535 - i/4] because i/2 <= 32767 and 65535 - i/4 >= 49152! */
        int ok2 = (segtree_query(&st, 32768u, 32768u, &mn_mid, &sm_mid) == 0 &&
                   mn_mid == (int64_t)(n * 3u) && sm_mid == (int64_t)(n * 3u));
        segtree_free(&st);
        if (ok1) passed++; else printf("FAIL h9_large_all: mn=%" PRId64 "\n", mn_all);
        if (ok2) passed++; else printf("FAIL h10_large_mid: mn=%" PRId64 "\n", mn_mid);
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ============================================================================
# Task 7: c11_algo_kmp_multi (Domain: c11_algo, Canary: False)
# ============================================================================

_KMP_H = r"""#ifndef C7_KMP_H
#define C7_KMP_H

#include <stddef.h>
#include <stdint.h>

int kmp_find_all(const uint8_t *text,
                 size_t text_len,
                 const uint8_t *pat,
                 size_t pat_len,
                 int allow_overlap,
                 size_t *out_positions,
                 size_t max_out,
                 size_t *out_total_matches);

#endif
"""

_KMP_STARTER_C = r"""#include "kmp.h"

/*
 * Buggy naive matcher:
 * - O(text_len * pat_len) worst-case inner loop
 * - Treats 0x00 bytes as C-string terminators
 * - Ignores allow_overlap == 0 and stops counting once max_out > 0 slots fill
 */
int kmp_find_all(const uint8_t *text,
                 size_t text_len,
                 const uint8_t *pat,
                 size_t pat_len,
                 int allow_overlap,
                 size_t *out_positions,
                 size_t max_out,
                 size_t *out_total_matches) {
    (void)allow_overlap;
    if (out_total_matches == NULL || pat == NULL || pat_len == 0u ||
        (text == NULL && text_len > 0u)) {
        return -1;
    }
    if (pat_len > text_len) {
        *out_total_matches = 0u;
        return 0;
    }
    size_t found = 0u;
    for (size_t i = 0u; i + pat_len <= text_len && text[i] != 0u; i++) {
        size_t j = 0u;
        while (j < pat_len && pat[j] != 0u && text[i + j] == pat[j]) {
            j++;
        }
        if (j == pat_len) {
            if (out_positions != NULL && found < max_out) {
                out_positions[found] = i;
            }
            found++;
            if (max_out > 0u && found >= max_out) {
                break;
            }
        }
    }
    *out_total_matches = found;
    return 0;
}
"""

_KMP_REF_C = r"""#include "kmp.h"
#include <stdlib.h>

int kmp_find_all(const uint8_t *text,
                 size_t text_len,
                 const uint8_t *pat,
                 size_t pat_len,
                 int allow_overlap,
                 size_t *out_positions,
                 size_t max_out,
                 size_t *out_total_matches) {
    if (out_total_matches == NULL || pat == NULL || pat_len == 0u ||
        (text == NULL && text_len > 0u) || (out_positions == NULL && max_out > 0u)) {
        return -1;
    }
    *out_total_matches = 0u;
    if (pat_len > text_len) {
        return 0;
    }

    size_t *pi = (size_t *)malloc(pat_len * sizeof(size_t));
    if (pi == NULL) {
        return -1;
    }
    pi[0] = 0u;
    for (size_t i = 1u; i < pat_len; i++) {
        size_t k = pi[i - 1u];
        while (k > 0u && pat[k] != pat[i]) {
            k = pi[k - 1u];
        }
        if (pat[k] == pat[i]) {
            k++;
        }
        pi[i] = k;
    }

    size_t total = 0u;
    size_t q = 0u;
    for (size_t i = 0u; i < text_len; i++) {
        while (q > 0u && pat[q] != text[i]) {
            q = pi[q - 1u];
        }
        if (pat[q] == text[i]) {
            q++;
        }
        if (q == pat_len) {
            size_t start = i + 1u - pat_len;
            if (total < max_out) {
                out_positions[total] = start;
            }
            total++;
            q = (allow_overlap != 0) ? pi[q - 1u] : 0u;
        }
    }

    free(pi);
    *out_total_matches = total;
    return 0;
}
"""

_KMP_PUB_C = r"""#include "kmp.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    int passed = 0;
    const int total = 6;

    /* 1. Overlapping matches: "aba" in "abababa" -> 0, 2, 4 */
    {
        const uint8_t *t = (const uint8_t *)"abababa";
        const uint8_t *p = (const uint8_t *)"aba";
        size_t pos[8] = {0}, cnt = 0u;
        int rc = kmp_find_all(t, 7u, p, 3u, 1, pos, 8u, &cnt);
        if (rc == 0 && cnt == 3u && pos[0] == 0u && pos[1] == 2u && pos[2] == 4u) passed++;
        else printf("FAIL overlap_aba: rc=%d cnt=%zu\n", rc, cnt);
    }

    /* 2. Non-overlapping matches: "aba" in "abababa" -> 0, 4 (total 2) */
    {
        const uint8_t *t = (const uint8_t *)"abababa";
        const uint8_t *p = (const uint8_t *)"aba";
        size_t pos[8] = {0}, cnt = 0u;
        int rc = kmp_find_all(t, 7u, p, 3u, 0, pos, 8u, &cnt);
        if (rc == 0 && cnt == 2u && pos[0] == 0u && pos[1] == 4u) passed++;
        else printf("FAIL non_overlap_aba: expected cnt=2 [0,4], got rc=%d cnt=%zu\n", rc, cnt);
    }

    /* 3. Count-only mode (out_positions == NULL, max_out == 0) & bounded max_out < total */
    {
        const uint8_t *t = (const uint8_t *)"aaaaa";
        const uint8_t *p = (const uint8_t *)"aa";
        size_t pos[2] = {99u, 99u}, cnt0 = 0u, cnt2 = 0u;
        int r0 = kmp_find_all(t, 5u, p, 2u, 1, NULL, 0u, &cnt0);
        int r2 = kmp_find_all(t, 5u, p, 2u, 1, pos, 2u, &cnt2);
        if (r0 == 0 && cnt0 == 4u && r2 == 0 && cnt2 == 4u && pos[0] == 0u && pos[1] == 1u) passed++;
        else printf("FAIL count_only_and_bounded_out: cnt0=%zu cnt2=%zu\n", cnt0, cnt2);
    }

    /* 4. Binary data containing embedded 0x00 bytes */
    {
        const uint8_t t[] = {0x00, 0x01, 0x00, 0x01, 0x00};
        const uint8_t p[] = {0x00, 0x01, 0x00};
        size_t pos[4] = {0}, cnt = 0u;
        int rc = kmp_find_all(t, sizeof(t), p, sizeof(p), 1, pos, 4u, &cnt);
        if (rc == 0 && cnt == 2u && pos[0] == 0u && pos[1] == 2u) passed++;
        else printf("FAIL binary_nul_bytes: expected cnt=2 [0,2], got rc=%d cnt=%zu\n", rc, cnt);
    }

    /* 5. Pattern longer than text & empty text */
    {
        const uint8_t *p = (const uint8_t *)"abcd";
        size_t cnt1 = 9u, cnt2 = 9u;
        int r1 = kmp_find_all((const uint8_t *)"ab", 2u, p, 4u, 1, NULL, 0u, &cnt1);
        int r2 = kmp_find_all(NULL, 0u, p, 4u, 1, NULL, 0u, &cnt2);
        if (r1 == 0 && cnt1 == 0u && r2 == 0 && cnt2 == 0u) passed++;
        else printf("FAIL pat_longer_than_text\n");
    }

    /* 6. Argument validation (pat_len == 0 or out_positions == NULL with max_out > 0) */
    {
        const uint8_t *t = (const uint8_t *)"abc";
        size_t cnt = 0u;
        int b1 = kmp_find_all(t, 3u, t, 0u, 1, NULL, 0u, &cnt);
        int b2 = kmp_find_all(t, 3u, t, 1u, 1, NULL, 2u, &cnt);
        if (b1 == -1 && b2 == -1) passed++;
        else printf("FAIL bad_args_reject: b1=%d b2=%d\n", b1, b2);
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_KMP_HID_C = r"""#define _POSIX_C_SOURCE 199309L
#include "kmp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

int main(void) {
    int passed = 0;
    const int total = 10;

    /* H1: Single-byte pattern overlap == non-overlap */
    {
        const uint8_t t[] = {7, 7, 0, 7, 7, 7};
        const uint8_t p[] = {7};
        size_t pos1[6], pos2[6], c1 = 0u, c2 = 0u;
        kmp_find_all(t, 6u, p, 1u, 1, pos1, 6u, &c1);
        kmp_find_all(t, 6u, p, 1u, 0, pos2, 6u, &c2);
        if (c1 == 5u && c2 == 5u && memcmp(pos1, pos2, 5u * sizeof(size_t)) == 0) passed++;
        else printf("FAIL h1_single_byte\n");
    }

    /* H2: Exact equal length match & mismatch */
    {
        const uint8_t a[] = {1, 2, 3, 4}, b[] = {1, 2, 3, 5};
        size_t pos = 99u, c1 = 0u, c2 = 0u;
        kmp_find_all(a, 4u, a, 4u, 1, &pos, 1u, &c1);
        kmp_find_all(a, 4u, b, 4u, 1, &pos, 1u, &c2);
        if (c1 == 1u && pos == 0u && c2 == 0u) passed++;
        else printf("FAIL h2_equal_len\n");
    }

    /* H3: Non-overlapping "aa" in "aaaaaaa" (7 a's -> 0, 2, 4 = 3 matches) vs overlap (6 matches) */
    {
        const uint8_t *t = (const uint8_t *)"aaaaaaa";
        const uint8_t *p = (const uint8_t *)"aa";
        size_t pos[8], co = 0u, cn = 0u;
        kmp_find_all(t, 7u, p, 2u, 1, pos, 8u, &co);
        kmp_find_all(t, 7u, p, 2u, 0, pos, 8u, &cn);
        if (co == 6u && cn == 3u && pos[0] == 0u && pos[1] == 2u && pos[2] == 4u) passed++;
        else printf("FAIL h3_aa_7\n");
    }

    /* H4: Deep multi-border fallback pattern "aabaaab" */
    {
        const uint8_t *t = (const uint8_t *)"aaabaaabaabaaabaaab";
        const uint8_t *p = (const uint8_t *)"aabaaab";
        size_t pos[8], cnt = 0u;
        kmp_find_all(t, 19u, p, 7u, 1, pos, 8u, &cnt);
        if (cnt == 3u && pos[0] == 1u && pos[1] == 8u && pos[2] == 12u) passed++;
        else printf("FAIL h4_multi_border: cnt=%zu\n", cnt);
    }

    /* H5: All-NUL pattern in all-NUL buffer */
    {
        uint8_t z[10] = {0};
        size_t pos[10], co = 0u, cn = 0u;
        kmp_find_all(z, 10u, z, 3u, 1, pos, 10u, &co);
        kmp_find_all(z, 10u, z, 3u, 0, pos, 10u, &cn);
        if (co == 8u && cn == 3u && pos[0] == 0u && pos[1] == 3u && pos[2] == 6u) passed++;
        else printf("FAIL h5_all_nul\n");
    }

    /* H6..H7: Differential check against naive byte matcher on 2,000-byte binary sequence (overlap & non-overlap) */
    {
        uint8_t txt[2000], pat[6];
        uint32_t s = 0x515151u;
        for (size_t i = 0; i < sizeof(txt); i++) { s = s * 1664525u + 1013904223u; txt[i] = (uint8_t)((s >> 29) & 1u); }
        for (size_t i = 0; i < sizeof(pat); i++) { s = s * 1664525u + 1013904223u; pat[i] = (uint8_t)((s >> 29) & 1u); }

        for (int ov = 0; ov <= 1; ov++) {
            size_t exp_pos[2000], exp_cnt = 0u;
            size_t i = 0u;
            while (i + sizeof(pat) <= sizeof(txt)) {
                if (memcmp(txt + i, pat, sizeof(pat)) == 0) {
                    exp_pos[exp_cnt++] = i;
                    i += ov ? 1u : sizeof(pat);
                } else {
                    i++;
                }
            }
            size_t got_pos[2000], got_cnt = 0u;
            int rc = kmp_find_all(txt, sizeof(txt), pat, sizeof(pat), ov, got_pos, 2000u, &got_cnt);
            if (rc == 0 && got_cnt == exp_cnt && memcmp(got_pos, exp_pos, exp_cnt * sizeof(size_t)) == 0) passed++;
            else printf("FAIL h%d_binary_diff_ov%d\n", 6 + ov, ov);
        }
    }

    /* H8: Worst-case 200,000-char "aaa...a" vs 80,000-char "aaa...ab" MUST finish in < 100 ms (O(N+M), 0 matches) */
    {
        size_t n = 200000u, m = 80000u;
        uint8_t *txt = (uint8_t *)malloc(n);
        uint8_t *pat = (uint8_t *)malloc(m);
        memset(txt, 'a', n);
        memset(pat, 'a', m - 1u);
        pat[m - 1u] = 'b';
        size_t cnt = 99u;
        double t0 = now_ms();
        int rc = kmp_find_all(txt, n, pat, m, 1, NULL, 0u, &cnt);
        double dt = now_ms() - t0;
        free(txt);
        free(pat);
        if (rc == 0 && cnt == 0u && dt < 100.0) passed++;
        else printf("FAIL h8_200k_linear_time_no_match: rc=%d cnt=%zu dt=%.2fms\n", rc, cnt, dt);
    }

    /* H9: Worst-case 200,000-char "aaa...a" vs 80,000-char "aaa...a" overlap (120,001 matches in < 100 ms) */
    {
        size_t n = 200000u, m = 80000u;
        uint8_t *txt = (uint8_t *)malloc(n);
        uint8_t *pat = (uint8_t *)malloc(m);
        memset(txt, 'a', n);
        memset(pat, 'a', m);
        size_t first3[3] = {9u, 9u, 9u}, cnt = 0u;
        double t0 = now_ms();
        int rc = kmp_find_all(txt, n, pat, m, 1, first3, 3u, &cnt);
        double dt = now_ms() - t0;
        free(txt);
        free(pat);
        if (rc == 0 && cnt == 120001u && first3[0] == 0u && first3[1] == 1u && first3[2] == 2u && dt < 100.0) passed++;
        else printf("FAIL h9_200k_linear_time_all_a: rc=%d cnt=%zu dt=%.2fms\n", rc, cnt, dt);
    }

    /* H10: Null safety */
    {
        uint8_t x = 'a';
        size_t cnt = 0u;
        if (kmp_find_all(&x, 1u, NULL, 1u, 1, NULL, 0u, &cnt) == -1 &&
            kmp_find_all(NULL, 2u, &x, 1u, 1, NULL, 0u, &cnt) == -1 &&
            kmp_find_all(&x, 1u, &x, 1u, 1, NULL, 0u, NULL) == -1) passed++;
        else printf("FAIL h10_null_safety\n");
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ============================================================================
# Task 8: c11_algo_spsc_queue (Domain: c11_algo, Canary: False)
# ============================================================================

_SPSC_H = r"""#ifndef C7_SPSC_H
#define C7_SPSC_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t *buf;
    uint32_t  cap;
    uint32_t  write_idx;
    uint32_t  read_idx;
} SpscQueue;

int      spsc_init(SpscQueue *q, uint64_t *backing, uint32_t cap);
uint32_t spsc_size(const SpscQueue *q);
uint32_t spsc_free_space(const SpscQueue *q);
int      spsc_push(SpscQueue *q, uint64_t item);
int      spsc_pop(SpscQueue *q, uint64_t *out_item);
uint32_t spsc_push_batch(SpscQueue *q, const uint64_t *items, uint32_t n);
uint32_t spsc_pop_batch(SpscQueue *q, uint64_t *out_items, uint32_t n);

#endif
"""

_SPSC_STARTER_C = r"""#include "spsc.h"
#include <string.h>

int spsc_init(SpscQueue *q, uint64_t *backing, uint32_t cap) {
    if (q == NULL || backing == NULL || cap == 0u) {
        return -1;
    }
    q->buf = backing;
    q->cap = cap;
    q->write_idx = 0u;
    q->read_idx = 0u;
    return 0;
}

uint32_t spsc_size(const SpscQueue *q) {
    if (q == NULL || q->write_idx < q->read_idx) {
        return 0u;
    }
    return q->write_idx - q->read_idx;
}

uint32_t spsc_free_space(const SpscQueue *q) {
    if (q == NULL) {
        return 0u;
    }
    /* Buggy: wastes 1 slot and fails across UINT32_MAX -> 0 wrap */
    uint32_t sz = spsc_size(q);
    return (q->cap > sz + 1u) ? (q->cap - 1u - sz) : 0u;
}

int spsc_push(SpscQueue *q, uint64_t item) {
    if (q == NULL || q->write_idx >= q->read_idx + q->cap - 1u) {
        return 0;
    }
    q->buf[q->write_idx & (q->cap - 1u)] = item;
    q->write_idx++;
    return 1;
}

int spsc_pop(SpscQueue *q, uint64_t *out_item) {
    if (q == NULL || out_item == NULL || q->read_idx >= q->write_idx) {
        return 0;
    }
    *out_item = q->buf[q->read_idx & (q->cap - 1u)];
    q->read_idx++;
    return 1;
}

uint32_t spsc_push_batch(SpscQueue *q, const uint64_t *items, uint32_t n) {
    if (q == NULL || items == NULL || n == 0u) {
        return 0u;
    }
    uint32_t space = spsc_free_space(q);
    uint32_t k = (n < space) ? n : space;
    uint32_t pos = q->write_idx & (q->cap - 1u);
    /* Buggy: single memcpy truncated at physical ring end without wrapping second slice */
    if (pos + k > q->cap) {
        k = q->cap - pos;
    }
    memcpy(q->buf + pos, items, (size_t)k * sizeof(uint64_t));
    q->write_idx += k;
    return k;
}

uint32_t spsc_pop_batch(SpscQueue *q, uint64_t *out_items, uint32_t n) {
    if (q == NULL || out_items == NULL || n == 0u) {
        return 0u;
    }
    uint32_t avail = spsc_size(q);
    uint32_t k = (n < avail) ? n : avail;
    uint32_t pos = q->read_idx & (q->cap - 1u);
    if (pos + k > q->cap) {
        k = q->cap - pos;
    }
    memcpy(out_items, q->buf + pos, (size_t)k * sizeof(uint64_t));
    q->read_idx += k;
    return k;
}
"""

_SPSC_REF_C = r"""#include "spsc.h"
#include <string.h>

static int is_pow2_u32(uint32_t x) {
    return (x != 0u) && ((x & (x - 1u)) == 0u) && (x <= (1u << 30));
}

int spsc_init(SpscQueue *q, uint64_t *backing, uint32_t cap) {
    if (q == NULL || backing == NULL || !is_pow2_u32(cap)) {
        return -1;
    }
    q->buf = backing;
    q->cap = cap;
    q->write_idx = 0u;
    q->read_idx = 0u;
    return 0;
}

uint32_t spsc_size(const SpscQueue *q) {
    if (q == NULL) {
        return 0u;
    }
    return (uint32_t)(q->write_idx - q->read_idx);
}

uint32_t spsc_free_space(const SpscQueue *q) {
    if (q == NULL) {
        return 0u;
    }
    uint32_t used = (uint32_t)(q->write_idx - q->read_idx);
    return (used <= q->cap) ? (q->cap - used) : 0u;
}

int spsc_push(SpscQueue *q, uint64_t item) {
    if (q == NULL || q->buf == NULL || spsc_free_space(q) == 0u) {
        return 0;
    }
    uint32_t mask = q->cap - 1u;
    q->buf[q->write_idx & mask] = item;
    q->write_idx = (uint32_t)(q->write_idx + 1u);
    return 1;
}

int spsc_pop(SpscQueue *q, uint64_t *out_item) {
    if (q == NULL || q->buf == NULL || out_item == NULL || spsc_size(q) == 0u) {
        return 0;
    }
    uint32_t mask = q->cap - 1u;
    *out_item = q->buf[q->read_idx & mask];
    q->read_idx = (uint32_t)(q->read_idx + 1u);
    return 1;
}

uint32_t spsc_push_batch(SpscQueue *q, const uint64_t *items, uint32_t n) {
    if (q == NULL || q->buf == NULL || (items == NULL && n > 0u) || n == 0u) {
        return 0u;
    }
    uint32_t space = spsc_free_space(q);
    uint32_t k = (n < space) ? n : space;
    if (k == 0u) {
        return 0u;
    }
    uint32_t mask = q->cap - 1u;
    uint32_t pos = q->write_idx & mask;
    uint32_t first = q->cap - pos;
    if (first > k) {
        first = k;
    }
    memcpy(q->buf + pos, items, (size_t)first * sizeof(uint64_t));
    if (k > first) {
        memcpy(q->buf, items + first, (size_t)(k - first) * sizeof(uint64_t));
    }
    q->write_idx = (uint32_t)(q->write_idx + k);
    return k;
}

uint32_t spsc_pop_batch(SpscQueue *q, uint64_t *out_items, uint32_t n) {
    if (q == NULL || q->buf == NULL || (out_items == NULL && n > 0u) || n == 0u) {
        return 0u;
    }
    uint32_t avail = spsc_size(q);
    uint32_t k = (n < avail) ? n : avail;
    if (k == 0u) {
        return 0u;
    }
    uint32_t mask = q->cap - 1u;
    uint32_t pos = q->read_idx & mask;
    uint32_t first = q->cap - pos;
    if (first > k) {
        first = k;
    }
    memcpy(out_items, q->buf + pos, (size_t)first * sizeof(uint64_t));
    if (k > first) {
        memcpy(out_items + first, q->buf, (size_t)(k - first) * sizeof(uint64_t));
    }
    q->read_idx = (uint32_t)(q->read_idx + k);
    return k;
}
"""

_SPSC_PUB_C = r"""#include "spsc.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    int passed = 0;
    const int total = 6;

    /* 1. Full power-of-two capacity utilization (all 8 of 8 slots usable, plus cap==1) */
    {
        uint64_t mem8[8], mem1[1], out = 0ULL;
        SpscQueue q8, q1;
        spsc_init(&q8, mem8, 8u);
        spsc_init(&q1, mem1, 1u);
        int ok = (spsc_push(&q1, 99ULL) == 1 && spsc_push(&q1, 100ULL) == 0 &&
                  spsc_pop(&q1, &out) == 1 && out == 99ULL);
        for (uint64_t i = 0; i < 8; i++) if (spsc_push(&q8, i + 10ULL) != 1) ok = 0;
        if (spsc_push(&q8, 999ULL) != 0 || spsc_size(&q8) != 8u || spsc_free_space(&q8) != 0u) ok = 0;
        if (ok) passed++;
        else printf("FAIL full_capacity_utilization\n");
    }

    /* 2. Reject non-power-of-two and zero capacities */
    {
        uint64_t mem[8];
        SpscQueue q;
        if (spsc_init(&q, mem, 0u) == -1 && spsc_init(&q, mem, 3u) == -1 &&
            spsc_init(&q, mem, 6u) == -1 && spsc_init(&q, NULL, 4u) == -1) passed++;
        else printf("FAIL non_pow2_init_reject\n");
    }

    /* 3. Monotonic uint32_t index wraparound across UINT32_MAX -> 0 (single push/pop) */
    {
        uint64_t mem[8];
        SpscQueue q;
        spsc_init(&q, mem, 8u);
        q.write_idx = UINT32_MAX - 2u;
        q.read_idx  = UINT32_MAX - 2u;
        int ok = 1;
        for (uint64_t i = 1; i <= 8; i++) {
            if (spsc_push(&q, i * 11ULL) != 1) ok = 0;
        }
        if (spsc_size(&q) != 8u || spsc_free_space(&q) != 0u || spsc_push(&q, 77ULL) != 0) ok = 0;
        for (uint64_t i = 1; i <= 8; i++) {
            uint64_t v = 0ULL;
            if (spsc_pop(&q, &v) != 1 || v != i * 11ULL) ok = 0;
        }
        if (ok && spsc_size(&q) == 0u) passed++;
        else printf("FAIL u32_index_wraparound_single: sz=%u\n", spsc_size(&q));
    }

    /* 4. Two-segment physical ring wraparound in spsc_push_batch and spsc_pop_batch */
    {
        uint64_t mem[8];
        SpscQueue q;
        spsc_init(&q, mem, 8u);
        uint64_t pre[6] = {1, 2, 3, 4, 5, 6}, dump[6];
        spsc_push_batch(&q, pre, 6u);
        spsc_pop_batch(&q, dump, 6u); /* pos is now 6 */
        uint64_t in7[7] = {10, 20, 30, 40, 50, 60, 70}, out7[7] = {0};
        uint32_t pw = spsc_push_batch(&q, in7, 7u);
        uint32_t pr = spsc_pop_batch(&q, out7, 7u);
        if (pw == 7u && pr == 7u && memcmp(in7, out7, sizeof(in7)) == 0) passed++;
        else printf("FAIL batch_two_segment_wrap: pw=%u pr=%u\n", pw, pr);
    }

    /* 5. Batch push/pop across UINT32_MAX -> 0 index rollover */
    {
        uint64_t mem[4];
        SpscQueue q;
        spsc_init(&q, mem, 4u);
        q.write_idx = UINT32_MAX - 1u;
        q.read_idx  = UINT32_MAX - 1u;
        uint64_t in4[4] = {101, 102, 103, 104}, out4[4] = {0};
        uint32_t pw = spsc_push_batch(&q, in4, 4u);
        uint32_t pr = spsc_pop_batch(&q, out4, 4u);
        if (pw == 4u && pr == 4u && memcmp(in4, out4, sizeof(in4)) == 0 && spsc_size(&q) == 0u) passed++;
        else printf("FAIL batch_u32_rollover: pw=%u pr=%u\n", pw, pr);
    }

    /* 6. Batch clamp when n > free_space or n > size */
    {
        uint64_t mem[4];
        SpscQueue q;
        spsc_init(&q, mem, 4u);
        uint64_t in6[6] = {1, 2, 3, 4, 5, 6}, out6[6] = {0};
        uint32_t pw = spsc_push_batch(&q, in6, 6u);
        uint32_t pr = spsc_pop_batch(&q, out6, 6u);
        if (pw == 4u && pr == 4u && memcmp(in6, out6, 4u * sizeof(uint64_t)) == 0) passed++;
        else printf("FAIL batch_clamp: pw=%u pr=%u\n", pw, pr);
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_SPSC_HID_C = r"""#include "spsc.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t xs32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

int main(void) {
    int passed = 0;
    const int total = 10;

    /* H1: Null safety on all APIs */
    {
        uint64_t m[4], x = 0ULL;
        SpscQueue q;
        spsc_init(&q, m, 4u);
        spsc_push(&q, 5ULL);
        int ok = (spsc_init(NULL, m, 4u) == -1 && spsc_size(NULL) == 0u &&
                  spsc_free_space(NULL) == 0u && spsc_push(NULL, 1ULL) == 0 &&
                  spsc_pop(NULL, &x) == 0 && spsc_pop(&q, NULL) == 0 &&
                  spsc_push_batch(&q, NULL, 2u) == 0u && spsc_pop_batch(&q, NULL, 1u) == 0u &&
                  spsc_size(&q) == 1u);
        if (ok) passed++;
        else printf("FAIL h1_null_safety\n");
    }

    /* H2: Zero-length batch push/pop with NULL pointer succeeds as 0 no-op */
    {
        uint64_t m[4];
        SpscQueue q;
        spsc_init(&q, m, 4u);
        spsc_push(&q, 12ULL);
        if (spsc_push_batch(&q, NULL, 0u) == 0u && spsc_pop_batch(&q, NULL, 0u) == 0u &&
            spsc_size(&q) == 1u) passed++;
        else printf("FAIL h2_zero_batch\n");
    }

    /* H3: Reject capacities > (1u << 30) e.g. 0x80000000u */
    {
        uint64_t m[4];
        SpscQueue q;
        if (spsc_init(&q, m, 0x80000000u) == -1) passed++;
        else printf("FAIL h3_max_cap_guard\n");
    }

    /* H4: Empty pop and full push leave indices untouched */
    {
        uint64_t m[2], out = 77ULL;
        SpscQueue q;
        spsc_init(&q, m, 2u);
        int ok = (spsc_pop(&q, &out) == 0 && out == 77ULL && q.read_idx == 0u);
        spsc_push(&q, 1ULL);
        spsc_push(&q, 2ULL);
        if (spsc_push(&q, 3ULL) != 0 || q.write_idx != 2u) ok = 0;
        if (ok) passed++;
        else printf("FAIL h4_untouched_indices\n");
    }

    /* H5: Exact UINT32_MAX single-slot cap=1 wrap across 32 steps */
    {
        uint64_t m[1];
        SpscQueue q;
        spsc_init(&q, m, 1u);
        q.write_idx = UINT32_MAX - 10u;
        q.read_idx  = UINT32_MAX - 10u;
        int ok = 1;
        for (uint64_t k = 0; k < 32; k++) {
            uint64_t v = 0ULL;
            if (spsc_push(&q, k + 500ULL) != 1 || spsc_size(&q) != 1u) ok = 0;
            if (spsc_pop(&q, &v) != 1 || v != k + 500ULL || spsc_size(&q) != 0u) ok = 0;
        }
        if (ok) passed++;
        else printf("FAIL h5_cap1_u32_wrap\n");
    }

    /* H6..H10: 5 Randomized 25,000-op mixed single/batch stress tests seeded at UINT32_MAX - 500 */
    const uint32_t caps[5] = {2u, 4u, 16u, 64u, 256u};
    for (int t = 0; t < 5; t++) {
        uint32_t cap = caps[t];
        uint64_t *backing = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
        SpscQueue q;
        spsc_init(&q, backing, cap);
        q.write_idx = UINT32_MAX - 500u;
        q.read_idx  = UINT32_MAX - 500u;

        uint64_t next_in = 1ULL, next_out = 1ULL;
        uint32_t rng = 0x998800u + (uint32_t)t * 73u;
        int ok = 1;

        for (int step = 0; step < 25000 && ok; step++) {
            uint32_t act = xs32(&rng) & 3u;
            if (act == 0u) {
                int rc = spsc_push(&q, next_in);
                uint32_t exp_used = (uint32_t)(next_in - next_out);
                if (exp_used == cap) {
                    if (rc != 0) ok = 0;
                } else {
                    if (rc != 1) ok = 0;
                    else next_in++;
                }
            } else if (act == 1u) {
                uint64_t v = 0ULL;
                int rc = spsc_pop(&q, &v);
                if (next_in == next_out) {
                    if (rc != 0) ok = 0;
                } else {
                    if (rc != 1 || v != next_out) ok = 0;
                    else next_out++;
                }
            } else if (act == 2u) {
                uint64_t tmp[300];
                uint32_t req = (xs32(&rng) % (cap + 5u));
                for (uint32_t j = 0; j < req; j++) tmp[j] = next_in + j;
                uint32_t exp_space = cap - (uint32_t)(next_in - next_out);
                uint32_t exp_k = (req < exp_space) ? req : exp_space;
                uint32_t k = spsc_push_batch(&q, tmp, req);
                if (k != exp_k) ok = 0;
                next_in += k;
            } else {
                uint64_t tmp[300];
                uint32_t req = (xs32(&rng) % (cap + 5u));
                uint32_t exp_sz = (uint32_t)(next_in - next_out);
                uint32_t exp_k = (req < exp_sz) ? req : exp_sz;
                uint32_t k = spsc_pop_batch(&q, tmp, req);
                if (k != exp_k) ok = 0;
                for (uint32_t j = 0; j < k && ok; j++) {
                    if (tmp[j] != next_out + j) ok = 0;
                }
                next_out += k;
            }
            uint32_t cur_sz = (uint32_t)(next_in - next_out);
            if (spsc_size(&q) != cur_sz || spsc_free_space(&q) != cap - cur_sz) ok = 0;
        }
        free(backing);
        if (ok) passed++;
        else printf("FAIL h%d_spsc_wrap_stress_cap_%u\n", 6 + t, cap);
    }

    printf("PASS %d/%d\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ============================================================================
# Task Registry Export
# ============================================================================


def build_c11_tasks() -> Tuple[CodeTask, ...]:
    return tuple(get_c11_tasks())


def get_c11_tasks() -> List[CodeTask]:
    return [
        CodeTask(
            task_id="c11_mem_tlv_parser",
            domain="c11_mem",
            language="c11",
            is_canary=True,
            title="Bounded Recursive TLV Wire Decoder",
            prompt_spec=(
                "Repair `tlv.c` (`tlv_scan`) to safely decode big-endian TLV records "
                "`[tag:u8][flags:u8][len_be:u32][payload:len bytes]`.\n"
                "Contract:\n"
                "1. Reject `out_count == NULL` or `(buf == NULL && buf_len > 0)` with `TLV_ERR_ARG` (`-1`). "
                "Empty `(NULL, 0)` returns `TLV_OK` (`0`) with `*out_count = 0`.\n"
                "2. Every record requires a full 6-byte header and `len` payload bytes strictly inside its "
                "enclosing slice (top-level buffer or parent container payload); return `TLV_ERR_TRUNC` (`-2`) "
                "without out-of-bounds reads or `size_t`/32-bit signed overflow.\n"
                "3. Only `TLV_FLAG_CONTAINER` (`0x01`) is valid; any other set bit in `flags` returns `TLV_ERR_FLAGS` (`-3`).\n"
                "4. Visit records in pre-order (incrementing `*out_count` before invoking `cb` when `cb != NULL`; "
                "non-zero `cb` return aborts with `TLV_ERR_CB` `-5`).\n"
                "5. When `TLV_FLAG_CONTAINER` is set, recursively scan strictly that record's `len`-byte payload "
                "at `depth + 1`. Valid depths are `0 .. TLV_MAX_DEPTH - 1` (`0..7`); any child record at "
                "`depth >= TLV_MAX_DEPTH` (`8`) must fail with `TLV_ERR_DEPTH` (`-4`)."
            ),
            starter_files={"tlv.h": _TLV_H, "tlv.c": _TLV_STARTER_C},
            reference_files={"tlv.h": _TLV_H, "tlv.c": _TLV_REF_C},
            public_test_files={"test_public.c": _TLV_PUB_C},
            hidden_test_files={"test_hidden.c": _TLV_HID_C},
            public_test_count=6,
            hidden_test_count=10,
            c11_sources=("tlv.c",),
            reference_notes=(
                "Fixes 4-vs-6 byte header truncation OOB read, signed 32-bit length wrap & size_t addition "
                "overflow, reserved flags check, parent-container slice isolation, and depth >= TLV_MAX_DEPTH."
            ),
        ),
        CodeTask(
            task_id="c11_mem_utf8_validate",
            domain="c11_mem",
            language="c11",
            is_canary=False,
            title="Strict RFC 3629 UTF-8 Validator",
            prompt_spec=(
                "Repair `utf8.c` (`utf8_validate`) to strictly validate `data[0..len-1]` per RFC 3629.\n"
                "Contract:\n"
                "1. Return `UTF8_ERR_ARG` (`-2`) if `out_codepoints == NULL`, `out_err_offset == NULL`, or "
                "`(data == NULL && len > 0)`. `(NULL, 0)` returns `UTF8_OK` (`0`) with `cp = 0, err = 0`.\n"
                "2. Accept only shortest-form scalar values in `U+0000..U+D7FF` and `U+E000..U+10FFFF` "
                "(embedded `0x00` is valid). Reject 2/3/4-byte overlong encodings (`0xC0..0xC1`, `0xE0 <0xA0`, "
                "`0xF0 <0x90`), UTF-16 surrogates `U+D800..U+DFFF` (`0xED 0xA0..0xBF`), scalars `> U+10FFFF` "
                "(`0xF4 >0x8F` and `0xF5..0xFF`), lone continuation bytes, and truncated trailing sequences "
                "without reading past `len`.\n"
                "3. On success return `UTF8_OK` (`0`), `*out_codepoints = count`, `*out_err_offset = len`.\n"
                "4. On invalid or truncated sequence starting at byte index `i`, return `UTF8_ERR_SEQ` (`-1`), "
                "set `*out_codepoints` to the number of valid codepoints before `i`, and set `*out_err_offset = i`."
            ),
            starter_files={"utf8.h": _UTF8_H, "utf8.c": _UTF8_STARTER_C},
            reference_files={"utf8.h": _UTF8_H, "utf8.c": _UTF8_REF_C},
            public_test_files={"test_public.c": _UTF8_PUB_C},
            hidden_test_files={"test_hidden.c": _UTF8_HID_C},
            public_test_count=6,
            hidden_test_count=10,
            c11_sources=("utf8.c",),
            reference_notes=(
                "Enforces RFC 3629 byte-range Automata (C2..DF, E0/ED, F0/F4), rejects truncated tails "
                "without OOB reads, and reports lead-byte index i in *out_err_offset."
            ),
        ),
        CodeTask(
            task_id="c11_mem_ringbuf",
            domain="c11_mem",
            language="c11",
            is_canary=False,
            title="Arbitrary-Capacity Circular Byte Ring Buffer",
            prompt_spec=(
                "Repair `ringbuf.c` (`rb_init`, `rb_size`, `rb_avail`, `rb_write`, `rb_peek`, `rb_read`, `rb_skip`).\n"
                "Contract:\n"
                "1. Must support ANY `cap >= 1` (including non-powers-of-two) and utilize all `cap` bytes "
                "(`rb_avail == cap - rb_size`, zero wasted sentinel byte, no full/empty aliasing).\n"
                "2. `rb_init` returns `0` on valid `(rb, backing, cap >= 1)` and `-1` otherwise.\n"
                "3. `rb_write` writes `min(len, rb_avail(rb))` bytes wrapping cleanly across `cap`; `rb_read` and "
                "`rb_skip` consume `min(len, rb_size(rb))` bytes.\n"
                "4. `rb_peek(rb, offset, dst, len)` copies `min(len, rb_size(rb) - offset)` bytes starting `offset` "
                "bytes from `head` without consuming (`0` if `offset >= rb_size(rb)`, overflow-safe for `offset = SIZE_MAX`).\n"
                "5. Reject `NULL` pointers (`src`/`dst` may be `NULL` only when `len == 0`)."
            ),
            starter_files={"ringbuf.h": _RB_H, "ringbuf.c": _RB_STARTER_C},
            reference_files={"ringbuf.h": _RB_H, "ringbuf.c": _RB_REF_C},
            public_test_files={"test_public.c": _RB_PUB_C},
            hidden_test_files={"test_hidden.c": _RB_HID_C},
            public_test_count=6,
            hidden_test_count=10,
            c11_sources=("ringbuf.c",),
            reference_notes=(
                "Replaces power-of-two bitmask & cap-1 waste with overflow-safe modular addition, partial "
                "peek clamping, and SIZE_MAX offset guards."
            ),
        ),
        CodeTask(
            task_id="c11_mem_arena_alloc",
            domain="c11_mem",
            language="c11",
            is_canary=False,
            title="Overflow-Safe Aligned Bump Arena Allocator",
            prompt_spec=(
                "Repair `arena.c` (`arena_init`, `arena_alloc_aligned`, `arena_calloc_aligned`, `arena_mark`, `arena_rewind`).\n"
                "Contract:\n"
                "1. `arena_init` accepts `(a != NULL)` and `(backing != NULL || cap == 0)`, returning `0` or `-1`.\n"
                "2. `arena_alloc_aligned(a, size, align)`: `align` MUST be a non-zero power of two (else return `NULL` "
                "without changing `a->offset`). Align the actual returned pointer `(uintptr_t)(a->base + a->offset)` "
                "to a multiple of `align` (even when `backing` itself is unaligned). Guard against `size_t`/`uintptr_t` "
                "overflow on padding and `size` (including `SIZE_MAX`). For `size == 0`, return the aligned pointer "
                "(advancing `offset` by alignment padding) if `pad <= cap - offset`, else `NULL`.\n"
                "3. `arena_calloc_aligned(a, count, elem_size, align)` checks `count * elem_size` overflow and zero-fills.\n"
                "4. `arena_rewind(a, mark)` rewinds `a->offset` to `mark` ONLY when `mark <= a->offset` (rejecting forward "
                "rewinds with `-1`)."
            ),
            starter_files={"arena.h": _ARENA_H, "arena.c": _ARENA_STARTER_C},
            reference_files={"arena.h": _ARENA_H, "arena.c": _ARENA_REF_C},
            public_test_files={"test_public.c": _ARENA_PUB_C},
            hidden_test_files={"test_hidden.c": _ARENA_HID_C},
            public_test_count=6,
            hidden_test_count=10,
            c11_sources=("arena.c",),
            reference_notes=(
                "Checks power-of-two align, aligns actual uintptr_t address rather than relative offset, "
                "guards SIZE_MAX addition & calloc multiplication overflow, and blocks forward rewind."
            ),
        ),
        CodeTask(
            task_id="c11_algo_robin_hood_ht",
            domain="c11_algo",
            language="c11",
            is_canary=True,
            title="Robin Hood Open-Addressing Hash Table with Backshift Deletion",
            prompt_spec=(
                "Repair `rh_ht.c` (`rh_init`, `rh_free`, `rh_put`, `rh_get`, `rh_del`) for arbitrary `uint64_t` keys "
                "(including `0` and `UINT64_MAX`) and `uint64_t` values.\n"
                "Contract:\n"
                "1. `rh_init` allocates a power-of-two table of capacity `>= 8` (`>= initial_cap`), returning `0` or `-1`.\n"
                "2. `rh_put(ht, key, val)` updates in-place and returns `0` if `key` already exists (even when `key` sits "
                "at `psl > 0`, without growing `count` or resizing unnecessarily); otherwise inserts via Robin Hood "
                "displacement (growing `2x` before load exceeds 75%: `(count + 1) > (cap * 3) / 4`), returning `1` (or `-1` on OOM).\n"
                "3. `rh_get(ht, key, out_val)` returns `1` if present (writing `*out_val` if non-NULL), `0` if absent.\n"
                "4. `rh_del(ht, key)` removes `key` via Robin Hood backward-shift deletion wrapping across `(idx + 1) & (cap - 1)` "
                "and decrementing shifted entries' `psl` (stopping at empty or `psl == 0`), returning `1` if deleted, `0` if absent."
            ),
            starter_files={"rh_ht.h": _RH_H, "rh_ht.c": _RH_STARTER_C},
            reference_files={"rh_ht.h": _RH_H, "rh_ht.c": _RH_REF_C},
            public_test_files={"test_public.c": _RH_PUB_C},
            hidden_test_files={"test_hidden.c": _RH_HID_C},
            public_test_count=6,
            hidden_test_count=10,
            c11_sources=("rh_ht.c",),
            reference_notes=(
                "Fixes duplicate-key detection at psl > 0 prior to Robin Hood displacement/resize, and fixes "
                "modulo-(cap-1) wraparound + psl-- decrement during backward-shift deletion."
            ),
        ),
        CodeTask(
            task_id="c11_algo_segtree_lazy",
            domain="c11_algo",
            language="c11",
            is_canary=False,
            title="64-Bit Range-Add / Range-Min+Sum Lazy Segment Tree",
            prompt_spec=(
                "Repair `segtree.c` (`segtree_init`, `segtree_free`, `segtree_range_add`, `segtree_query`) over "
                "0-indexed inclusive ranges `[ql, qr]` of `n` (`n >= 1`) signed 64-bit integers.\n"
                "Contract:\n"
                "1. `segtree_init(st, init_vals, n)` initializes from `init_vals` (or all zeros when `init_vals == NULL`), "
                "returning `0` on success or `-1` on invalid `st == NULL` / `n == 0`.\n"
                "2. `segtree_range_add(st, ql, qr, delta)` adds `delta` to all elements in `[ql, qr]` in `O(log n)` "
                "(valid inclusive indices `0 <= ql <= qr < n`; return `-1` otherwise).\n"
                "3. `segtree_query(st, ql, qr, out_min, out_sum)` computes exact 64-bit range minimum and range sum over "
                "`[ql, qr]` in `O(log n)` (`out_min` and `out_sum` may each be `NULL`; return `-1` on invalid range).\n"
                "4. All lazy propagation, node sums (`span * delta`), and minimum identities (`INT64_MAX`) must be full "
                "64-bit clean without 32-bit truncation or lazy-tag overwrite."
            ),
            starter_files={"segtree.h": _SEG_H, "segtree.c": _SEG_STARTER_C},
            reference_files={"segtree.h": _SEG_H, "segtree.c": _SEG_REF_C},
            public_test_files={"test_public.c": _SEG_PUB_C},
            hidden_test_files={"test_hidden.c": _SEG_HID_C},
            public_test_count=6,
            hidden_test_count=10,
            c11_sources=("segtree.c",),
            reference_notes=(
                "Fixes qr >= st->n - 1 boundary rejection, += lazy accumulation & child_span * lazy sum update "
                "in push_down, 64-bit span * delta multiplication, and INT64_MAX query min identity."
            ),
        ),
        CodeTask(
            task_id="c11_algo_kmp_multi",
            domain="c11_algo",
            language="c11",
            is_canary=False,
            title="Linear-Time Binary KMP All-Matches Search",
            prompt_spec=(
                "Repair `kmp.c` (`kmp_find_all`) to find all occurrences of binary pattern `pat[0..pat_len-1]` inside "
                "`text[0..text_len-1]` in guaranteed `O(text_len + pat_len)` worst-case time.\n"
                "Contract:\n"
                "1. Return `-1` if `out_total_matches == NULL`, `pat == NULL`, `pat_len == 0`, `(text == NULL && text_len > 0)`, "
                "or `(out_positions == NULL && max_out > 0)`. If `pat_len > text_len`, set `*out_total_matches = 0` and return `0`.\n"
                "2. Buffers are arbitrary binary bytes (`0x00` is a normal byte, NOT a string terminator).\n"
                "3. Support both `allow_overlap != 0` (every matching start offset) and `allow_overlap == 0` (greedy "
                "left-to-right non-overlapping matches).\n"
                "4. Store the first `min(total_matches, max_out)` match indices in `out_positions` (`out_positions` may be "
                "`NULL` when `max_out == 0`), and ALWAYS write the complete total match count across the entire text into "
                "`*out_total_matches`."
            ),
            starter_files={"kmp.h": _KMP_H, "kmp.c": _KMP_STARTER_C},
            reference_files={"kmp.h": _KMP_H, "kmp.c": _KMP_REF_C},
            public_test_files={"test_public.c": _KMP_PUB_C},
            hidden_test_files={"test_hidden.c": _KMP_HID_C},
            public_test_count=6,
            hidden_test_count=10,
            c11_sources=("kmp.c",),
            reference_notes=(
                "Replaces O(N*M) NUL-stopping loop with O(N+M) KMP prefix-function automaton supporting "
                "binary 0x00 bytes, non-overlapping resets (q = 0 vs pi[q-1]), and full count past max_out."
            ),
        ),
        CodeTask(
            task_id="c11_algo_spsc_queue",
            domain="c11_algo",
            language="c11",
            is_canary=False,
            title="Wrap-Safe Bounded Power-of-Two SPSC Ring Queue",
            prompt_spec=(
                "Repair `spsc.c` (`spsc_init`, `spsc_size`, `spsc_free_space`, `spsc_push`, `spsc_pop`, "
                "`spsc_push_batch`, `spsc_pop_batch`) using monotonic wrapping `uint32_t` `write_idx` and `read_idx`.\n"
                "Contract:\n"
                "1. `spsc_init(q, backing, cap)` requires `q != NULL`, `backing != NULL`, and `cap` a power of two "
                "in `1 .. (1u << 30)` (else return `-1`). All `cap` slots must be usable (`0..cap` occupancy via "
                "`(uint32_t)(write_idx - read_idx)`).\n"
                "2. Index arithmetic MUST remain exact across unsigned 32-bit `UINT32_MAX -> 0` wraparound.\n"
                "3. `spsc_push` / `spsc_pop` return `1` on success and `0` when full/empty (or NULL args).\n"
                "4. `spsc_push_batch` / `spsc_pop_batch` transfer `k = min(n, free_space_or_size)` items in up to "
                "two `memcpy` slices across the physical `(cap - 1)` ring boundary (`items`/`out_items` may be `NULL` "
                "only when `n == 0`)."
            ),
            starter_files={"spsc.h": _SPSC_H, "spsc.c": _SPSC_STARTER_C},
            reference_files={"spsc.h": _SPSC_H, "spsc.c": _SPSC_REF_C},
            public_test_files={"test_public.c": _SPSC_PUB_C},
            hidden_test_files={"test_hidden.c": _SPSC_HID_C},
            public_test_count=6,
            hidden_test_count=10,
            c11_sources=("spsc.c",),
            reference_notes=(
                "Fixes power-of-two cap check, full cap occupancy via modular uint32_t subtraction across "
                "UINT32_MAX -> 0 rollover, and two-slice ring wraparound in batch push/pop."
            ),
        ),
    ]
