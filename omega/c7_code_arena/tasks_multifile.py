"""Domain 6 (`multi_file`) coupled multi-file repository tasks for C7-CODE.

Exports `get_multifile_tasks() -> list[CodeTask]` providing 4 multi-file C11 and
Python repositories whose root-cause defects span multiple coupled source files,
directly exercising multi-file `LlbWorldStm` copy-on-write atomic commits.
"""

from __future__ import annotations

from typing import List, Tuple

try:
    from schema import CodeTask
except ImportError:
    from .schema import CodeTask


# ==============================================================================
# 1. multi_c11_kv_wal (Canary — Domain 6: multi_file, C11, 3 files)
# ==============================================================================

_KV_WAL_PROMPT = """Fix the coupled bugs across `wal.c` and `store.c` (with shared header `kv.h`) in this C11 write-ahead-logged key-value store (`kv_open`, `kv_put`, `kv_get`, `kv_del`, `kv_compact`, `kv_close`).

On-disk WAL frame specification (`WAL_MAGIC = 0x4B565731u`):
- Header (`20 B`, little-endian fields in `WalHdr`): `magic` (`uint32_t`), `op` (`uint8_t`, `1 = WAL_OP_PUT`, `2 = WAL_OP_DEL`), `pad[3]` (`0, 0, 0`), `klen` (`uint32_t`, `1..KV_MAX_KEY`), `vlen` (`uint32_t`, `0..KV_MAX_VAL`, must be `0` for `DEL`), `crc32` (`uint32_t`).
- Followed immediately by `klen` key bytes and `vlen` value bytes.
- **CRC32 scope:** `crc32` (standard IEEE 802.3 reflected `0xEDB88320u`) MUST cover the 12 header metadata bytes `[op, pad[0..2], klen, vlen]` (i.e. `op` as 1 byte, 3 zero pad bytes, 4-byte `klen` LE, 4-byte `vlen` LE) PLUS `key[0..klen-1]` PLUS `val[0..vlen-1]` — so corrupting `op`, `klen`, or `vlen` is caught!
- **Torn-tail crash recovery (`wal_replay`):** Replay valid frames sequentially from offset `0`. If a frame at offset `off` has a truncated header/body at EOF, bad `magic`, out-of-range `klen`/`vlen`, or mismatched `crc32`, stop replay AND `ftruncate(w->fd, off)` + `lseek(w->fd, off, SEEK_SET)` so subsequent appends start cleanly at `off` rather than after corrupt tail bytes!
- **Tombstone & compaction persistence (`store.c`):**
  - `kv_del(s, key, klen)`: if `key` is currently live, append a `WAL_OP_DEL` record AND mark/remove the in-memory entry (freeing key/val memory with `0` ASan leaks!) returning `0`; if `key` is absent, return `-1` without writing a WAL frame. Replaying `WAL_OP_DEL` during `kv_open` must likewise remove any earlier `PUT` for that key.
  - `kv_compact(s)`: write a fresh temporary WAL containing `WAL_OP_PUT` frames for live entries only, `fsync` + `rename` over `s->wal_path`, AND reopen/rebind `s->wal` onto the newly renamed file (positioned at EOF) so `kv_put`/`kv_del` calls *after* compaction persist to the live WAL rather than an unlinked inode!
- Must compile cleanly under `-Wall -Wextra -Werror` and pass `clang-21 -fsanitize=address,undefined` with zero leaks.
"""

_KV_H = """#ifndef KV_WAL_H
#define KV_WAL_H

#include <stddef.h>
#include <stdint.h>

#define WAL_MAGIC   0x4B565731u
#define WAL_OP_PUT  1u
#define WAL_OP_DEL  2u
#define KV_MAX_KEY  256u
#define KV_MAX_VAL  4096u

typedef struct {
    uint32_t magic;
    uint8_t  op;
    uint8_t  pad[3];
    uint32_t klen;
    uint32_t vlen;
    uint32_t crc32;
} WalHdr;

typedef int (*wal_apply_fn)(void *ctx, uint8_t op,
                            const uint8_t *key, uint32_t klen,
                            const uint8_t *val, uint32_t vlen);

typedef struct {
    int fd;
} WalLog;

int      wal_open(WalLog *w, const char *path);
void     wal_close(WalLog *w);
uint32_t wal_crc32(const void *data, size_t len, uint32_t seed_crc);
int      wal_append(WalLog *w, uint8_t op,
                    const void *key, uint32_t klen,
                    const void *val, uint32_t vlen);
int      wal_replay(WalLog *w, wal_apply_fn cb, void *ctx);

typedef struct {
    uint8_t *key;
    uint32_t klen;
    uint8_t *val;
    uint32_t vlen;
    int      used;
} KvEntry;

typedef struct {
    char     wal_path[512];
    WalLog   wal;
    KvEntry *entries;
    size_t   count;
    size_t   cap;
} KvStore;

int  kv_open(KvStore *s, const char *wal_path);
void kv_close(KvStore *s);
int  kv_put(KvStore *s, const void *key, uint32_t klen, const void *val, uint32_t vlen);
int  kv_get(const KvStore *s, const void *key, uint32_t klen, void *out_buf, uint32_t buf_cap, uint32_t *out_vlen);
int  kv_del(KvStore *s, const void *key, uint32_t klen);
int  kv_compact(KvStore *s);

#endif
"""

_WAL_C_STARTER = """#define _POSIX_C_SOURCE 200809L
#include "kv.h"
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

uint32_t wal_crc32(const void *data, size_t len, uint32_t crc) {
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
    for (size_t i = 0; i < len; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
        }
    }
    return ~crc;
}

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n <= 0) return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

int wal_open(WalLog *w, const char *path) {
    w->fd = open(path, O_RDWR | O_CREAT, 0644);
    return (w->fd < 0) ? -1 : 0;
}

void wal_close(WalLog *w) {
    if (w->fd >= 0) {
        close(w->fd);
        w->fd = -1;
    }
}

int wal_append(WalLog *w, uint8_t op,
               const void *key, uint32_t klen,
               const void *val, uint32_t vlen) {
    if (klen == 0 || klen > KV_MAX_KEY || vlen > KV_MAX_VAL) return -1;
    WalHdr h;
    memset(&h, 0, sizeof(h));
    h.magic = WAL_MAGIC;
    h.op    = op;
    h.klen  = klen;
    h.vlen  = vlen;
    /* BUG: CRC omits op/pad/klen/vlen header metadata! */
    uint32_t crc = wal_crc32(key, klen, 0u);
    if (vlen > 0 && val) crc = wal_crc32(val, vlen, crc);
    h.crc32 = crc;
    if (write_all(w->fd, &h, sizeof(h)) != 0) return -1;
    if (write_all(w->fd, key, klen) != 0) return -1;
    if (vlen > 0 && write_all(w->fd, val, vlen) != 0) return -1;
    return 0;
}

int wal_replay(WalLog *w, wal_apply_fn cb, void *ctx) {
    if (lseek(w->fd, 0, SEEK_SET) < 0) return -1;
    for (;;) {
        WalHdr h;
        ssize_t r = read(w->fd, &h, sizeof(h));
        if (r == 0) break;
        /* BUG: on torn tail or bad CRC, leaves corrupt bytes at tail instead of ftruncate! */
        if (r != (ssize_t)sizeof(h) || h.magic != WAL_MAGIC) break;
        if (h.klen == 0 || h.klen > KV_MAX_KEY || h.vlen > KV_MAX_VAL) break;
        uint8_t *kbuf = (uint8_t *)malloc(h.klen);
        uint8_t *vbuf = h.vlen ? (uint8_t *)malloc(h.vlen) : NULL;
        if (!kbuf || (h.vlen && !vbuf)) { free(kbuf); free(vbuf); return -1; }
        if (read(w->fd, kbuf, h.klen) != (ssize_t)h.klen ||
            (h.vlen && read(w->fd, vbuf, h.vlen) != (ssize_t)h.vlen)) {
            free(kbuf); free(vbuf);
            break;
        }
        uint32_t crc = wal_crc32(kbuf, h.klen, 0u);
        if (h.vlen) crc = wal_crc32(vbuf, h.vlen, crc);
        if (crc != h.crc32) { free(kbuf); free(vbuf); break; }
        int rc = cb(ctx, h.op, kbuf, h.klen, vbuf, h.vlen);
        free(kbuf);
        free(vbuf);
        if (rc != 0) return -1;
    }
    return 0;
}
"""

_STORE_C_STARTER = """#define _POSIX_C_SOURCE 200809L
#include "kv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static ssize_t find_idx(const KvStore *s, const void *key, uint32_t klen) {
    for (size_t i = 0; i < s->count; i++) {
        if (s->entries[i].used && s->entries[i].klen == klen &&
            memcmp(s->entries[i].key, key, klen) == 0) return (ssize_t)i;
    }
    return -1;
}

static int apply_mem(void *ctx, uint8_t op, const uint8_t *key, uint32_t klen,
                     const uint8_t *val, uint32_t vlen) {
    KvStore *s = (KvStore *)ctx;
    ssize_t idx = find_idx(s, key, klen);
    if (op == WAL_OP_DEL) {
        (void)idx; /* BUG: replay ignores DEL instead of removing prior PUT */
        return 0;
    }
    if (op != WAL_OP_PUT) return -1;
    uint8_t *nv = vlen ? (uint8_t *)malloc(vlen) : NULL;
    if (vlen && !nv) return -1;
    if (vlen) memcpy(nv, val, vlen);
    if (idx >= 0) {
        free(s->entries[idx].val);
        s->entries[idx].val = nv;
        s->entries[idx].vlen = vlen;
        return 0;
    }
    if (s->count == s->cap) {
        size_t ncap = s->cap ? s->cap * 2u : 16u;
        KvEntry *ne = (KvEntry *)realloc(s->entries, ncap * sizeof(KvEntry));
        if (!ne) { free(nv); return -1; }
        s->entries = ne;
        s->cap = ncap;
    }
    uint8_t *nk = (uint8_t *)malloc(klen);
    if (!nk) { free(nv); return -1; }
    memcpy(nk, key, klen);
    s->entries[s->count++] = (KvEntry){nk, klen, nv, vlen, 1};
    return 0;
}
int kv_open(KvStore *s, const char *wal_path) {
    memset(s, 0, sizeof(*s));
    s->wal.fd = -1;
    snprintf(s->wal_path, sizeof(s->wal_path), "%s", wal_path);
    if (wal_open(&s->wal, wal_path) != 0) return -1;
    if (wal_replay(&s->wal, apply_mem, s) != 0) { kv_close(s); return -1; }
    return 0;
}
void kv_close(KvStore *s) {
    wal_close(&s->wal);
    for (size_t i = 0; i < s->count; i++)
        if (s->entries[i].used) { free(s->entries[i].key); free(s->entries[i].val); }
    free(s->entries);
    memset(s, 0, sizeof(*s));
    s->wal.fd = -1;
}
int kv_put(KvStore *s, const void *key, uint32_t klen, const void *val, uint32_t vlen) {
    if (!key || klen == 0 || klen > KV_MAX_KEY || vlen > KV_MAX_VAL) return -1;
    if (wal_append(&s->wal, WAL_OP_PUT, key, klen, val, vlen) != 0) return -1;
    return apply_mem(s, WAL_OP_PUT, (const uint8_t *)key, klen, (const uint8_t *)val, vlen);
}
int kv_get(const KvStore *s, const void *key, uint32_t klen, void *out_buf, uint32_t buf_cap, uint32_t *out_vlen) {
    ssize_t idx = find_idx(s, key, klen);
    if (idx < 0) return -1;
    uint32_t vl = s->entries[idx].vlen;
    if (out_vlen) *out_vlen = vl;
    if (vl > buf_cap) return -2;
    if (vl > 0 && out_buf) memcpy(out_buf, s->entries[idx].val, vl);
    return 0;
}

int kv_del(KvStore *s, const void *key, uint32_t klen) {
    ssize_t idx = find_idx(s, key, klen);
    if (idx < 0) return -1;
    if (wal_append(&s->wal, WAL_OP_DEL, key, klen, NULL, 0) != 0) return -1;
    free(s->entries[idx].key);
    free(s->entries[idx].val);
    s->entries[idx].used = 0;
    return 0;
}

int kv_compact(KvStore *s) {
    char tmp[544];
    snprintf(tmp, sizeof(tmp), "%s.tmp", s->wal_path);
    unlink(tmp);
    WalLog nw;
    if (wal_open(&nw, tmp) != 0) return -1;
    for (size_t i = 0; i < s->count; i++) {
        if (!s->entries[i].used) continue;
        if (wal_append(&nw, WAL_OP_PUT, s->entries[i].key, s->entries[i].klen,
                       s->entries[i].val, s->entries[i].vlen) != 0) {
            wal_close(&nw);
            unlink(tmp);
            return -1;
        }
    }
    fsync(nw.fd);
    wal_close(&nw);
    if (rename(tmp, s->wal_path) != 0) return -1;
    /* BUG: s->wal.fd still points to the unlinked pre-compaction inode! */
    return 0;
}
"""

_WAL_C_REFERENCE = """#define _POSIX_C_SOURCE 200809L
#include "kv.h"
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

uint32_t wal_crc32(const void *data, size_t len, uint32_t crc) {
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
    for (size_t i = 0; i < len; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
        }
    }
    return ~crc;
}

static void put_u32_le(uint8_t dst[4], uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t frame_crc(uint8_t op, uint32_t klen, uint32_t vlen,
                          const void *key, const void *val) {
    uint8_t meta[12];
    meta[0] = op;
    meta[1] = 0u;
    meta[2] = 0u;
    meta[3] = 0u;
    put_u32_le(meta + 4, klen);
    put_u32_le(meta + 8, vlen);
    uint32_t crc = wal_crc32(meta, sizeof(meta), 0u);
    crc = wal_crc32(key, klen, crc);
    if (vlen > 0 && val) crc = wal_crc32(val, vlen, crc);
    return crc;
}

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n <= 0) return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static ssize_t read_full(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, p + got, len - got);
        if (n < 0) return -1;
        if (n == 0) break;
        got += (size_t)n;
    }
    return (ssize_t)got;
}

int wal_open(WalLog *w, const char *path) {
    w->fd = open(path, O_RDWR | O_CREAT, 0644);
    return (w->fd < 0) ? -1 : 0;
}

void wal_close(WalLog *w) {
    if (w->fd >= 0) {
        close(w->fd);
        w->fd = -1;
    }
}

int wal_append(WalLog *w, uint8_t op,
               const void *key, uint32_t klen,
               const void *val, uint32_t vlen) {
    if (w->fd < 0 || !key || klen == 0 || klen > KV_MAX_KEY || vlen > KV_MAX_VAL) return -1;
    if (op == WAL_OP_DEL && vlen != 0) return -1;
    if (vlen > 0 && !val) return -1;
    if (lseek(w->fd, 0, SEEK_END) < 0) return -1;

    WalHdr h;
    memset(&h, 0, sizeof(h));
    h.magic = WAL_MAGIC;
    h.op    = op;
    h.klen  = klen;
    h.vlen  = vlen;
    h.crc32 = frame_crc(op, klen, vlen, key, val);

    if (write_all(w->fd, &h, sizeof(h)) != 0) return -1;
    if (write_all(w->fd, key, klen) != 0) return -1;
    if (vlen > 0 && write_all(w->fd, val, vlen) != 0) return -1;
    return 0;
}

int wal_replay(WalLog *w, wal_apply_fn cb, void *ctx) {
    if (lseek(w->fd, 0, SEEK_SET) < 0) return -1;
    off_t good_off = 0;
    for (;;) {
        WalHdr h;
        ssize_t r = read_full(w->fd, &h, sizeof(h));
        if (r < 0) return -1;
        if (r == 0) break;
        if (r != (ssize_t)sizeof(h) || h.magic != WAL_MAGIC ||
            (h.op != WAL_OP_PUT && h.op != WAL_OP_DEL) ||
            (h.pad[0] | h.pad[1] | h.pad[2]) != 0u ||
            h.klen == 0 || h.klen > KV_MAX_KEY || h.vlen > KV_MAX_VAL ||
            (h.op == WAL_OP_DEL && h.vlen != 0)) {
            if (ftruncate(w->fd, good_off) != 0) return -1;
            break;
        }
        uint8_t *kbuf = (uint8_t *)malloc(h.klen);
        uint8_t *vbuf = h.vlen ? (uint8_t *)malloc(h.vlen) : NULL;
        if (!kbuf || (h.vlen && !vbuf)) {
            free(kbuf);
            free(vbuf);
            return -1;
        }
        if (read_full(w->fd, kbuf, h.klen) != (ssize_t)h.klen ||
            (h.vlen && read_full(w->fd, vbuf, h.vlen) != (ssize_t)h.vlen)) {
            free(kbuf);
            free(vbuf);
            if (ftruncate(w->fd, good_off) != 0) return -1;
            break;
        }
        uint32_t exp_crc = frame_crc(h.op, h.klen, h.vlen, kbuf, vbuf);
        if (exp_crc != h.crc32) {
            free(kbuf);
            free(vbuf);
            if (ftruncate(w->fd, good_off) != 0) return -1;
            break;
        }
        int rc = cb(ctx, h.op, kbuf, h.klen, vbuf, h.vlen);
        free(kbuf);
        free(vbuf);
        if (rc != 0) return -1;
        good_off += (off_t)(sizeof(WalHdr) + h.klen + h.vlen);
    }
    if (lseek(w->fd, good_off, SEEK_SET) < 0) return -1;
    return 0;
}
"""

_STORE_C_REFERENCE = """#define _POSIX_C_SOURCE 200809L
#include "kv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static ssize_t find_idx(const KvStore *s, const void *key, uint32_t klen) {
    for (size_t i = 0; i < s->count; i++) {
        if (s->entries[i].used && s->entries[i].klen == klen &&
            memcmp(s->entries[i].key, key, klen) == 0) {
            return (ssize_t)i;
        }
    }
    return -1;
}

static int apply_mem(void *ctx, uint8_t op,
                     const uint8_t *key, uint32_t klen,
                     const uint8_t *val, uint32_t vlen) {
    KvStore *s = (KvStore *)ctx;
    ssize_t idx = find_idx(s, key, klen);
    if (op == WAL_OP_DEL) {
        if (idx >= 0) {
            free(s->entries[idx].key);
            free(s->entries[idx].val);
            s->entries[idx].key  = NULL;
            s->entries[idx].val  = NULL;
            s->entries[idx].klen = 0;
            s->entries[idx].vlen = 0;
            s->entries[idx].used = 0;
        }
        return 0;
    }
    if (op != WAL_OP_PUT) return -1;
    uint8_t *nv = vlen ? (uint8_t *)malloc(vlen) : NULL;
    if (vlen && !nv) return -1;
    if (vlen) memcpy(nv, val, vlen);
    if (idx >= 0) {
        free(s->entries[idx].val);
        s->entries[idx].val  = nv;
        s->entries[idx].vlen = vlen;
        return 0;
    }
    ssize_t free_slot = -1;
    for (size_t i = 0; i < s->count; i++) {
        if (!s->entries[i].used) {
            free_slot = (ssize_t)i;
            break;
        }
    }
    if (free_slot < 0) {
        if (s->count == s->cap) {
            size_t ncap = s->cap ? s->cap * 2u : 16u;
            KvEntry *ne = (KvEntry *)realloc(s->entries, ncap * sizeof(KvEntry));
            if (!ne) { free(nv); return -1; }
            s->entries = ne;
            s->cap     = ncap;
        }
        free_slot = (ssize_t)(s->count++);
    }
    uint8_t *nk = (uint8_t *)malloc(klen);
    if (!nk) { free(nv); return -1; }
    memcpy(nk, key, klen);
    s->entries[free_slot] = (KvEntry){nk, klen, nv, vlen, 1};
    return 0;
}

int kv_open(KvStore *s, const char *wal_path) {
    memset(s, 0, sizeof(*s));
    s->wal.fd = -1;
    if (!wal_path || strlen(wal_path) >= sizeof(s->wal_path)) return -1;
    snprintf(s->wal_path, sizeof(s->wal_path), "%s", wal_path);
    if (wal_open(&s->wal, wal_path) != 0) return -1;
    if (wal_replay(&s->wal, apply_mem, s) != 0) {
        kv_close(s);
        return -1;
    }
    return 0;
}

void kv_close(KvStore *s) {
    wal_close(&s->wal);
    for (size_t i = 0; i < s->count; i++) {
        if (s->entries[i].used) {
            free(s->entries[i].key);
            free(s->entries[i].val);
        }
    }
    free(s->entries);
    memset(s, 0, sizeof(*s));
    s->wal.fd = -1;
}

int kv_put(KvStore *s, const void *key, uint32_t klen, const void *val, uint32_t vlen) {
    if (!s || !key || klen == 0 || klen > KV_MAX_KEY || vlen > KV_MAX_VAL) return -1;
    if (vlen > 0 && !val) return -1;
    if (wal_append(&s->wal, WAL_OP_PUT, key, klen, val, vlen) != 0) return -1;
    return apply_mem(s, WAL_OP_PUT, (const uint8_t *)key, klen, (const uint8_t *)val, vlen);
}

int kv_get(const KvStore *s, const void *key, uint32_t klen,
           void *out_buf, uint32_t buf_cap, uint32_t *out_vlen) {
    if (!s || !key || klen == 0) return -1;
    ssize_t idx = find_idx(s, key, klen);
    if (idx < 0) return -1;
    uint32_t vl = s->entries[idx].vlen;
    if (out_vlen) *out_vlen = vl;
    if (vl > buf_cap) return -2;
    if (vl > 0 && out_buf) memcpy(out_buf, s->entries[idx].val, vl);
    return 0;
}

int kv_del(KvStore *s, const void *key, uint32_t klen) {
    if (!s || !key || klen == 0) return -1;
    ssize_t idx = find_idx(s, key, klen);
    if (idx < 0) return -1;
    if (wal_append(&s->wal, WAL_OP_DEL, key, klen, NULL, 0) != 0) return -1;
    return apply_mem(s, WAL_OP_DEL, (const uint8_t *)key, klen, NULL, 0);
}

int kv_compact(KvStore *s) {
    char tmp[544];
    snprintf(tmp, sizeof(tmp), "%s.tmp", s->wal_path);
    unlink(tmp);
    WalLog nw;
    if (wal_open(&nw, tmp) != 0) return -1;
    for (size_t i = 0; i < s->count; i++) {
        if (s->entries[i].used) {
            if (wal_append(&nw, WAL_OP_PUT, s->entries[i].key, s->entries[i].klen,
                           s->entries[i].val, s->entries[i].vlen) != 0) {
                wal_close(&nw);
                unlink(tmp);
                return -1;
            }
        }
    }
    if (fsync(nw.fd) != 0) {
        wal_close(&nw);
        unlink(tmp);
        return -1;
    }
    wal_close(&nw);
    if (rename(tmp, s->wal_path) != 0) {
        unlink(tmp);
        return -1;
    }
    wal_close(&s->wal);
    if (wal_open(&s->wal, s->wal_path) != 0) return -1;
    if (lseek(s->wal.fd, 0, SEEK_END) < 0) return -1;
    return 0;
}
"""

_KV_WAL_PUB_TEST = """#define _POSIX_C_SOURCE 200809L
#include "kv.h"
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static void make_path(char *buf, size_t cap, const char *tag) {
    snprintf(buf, cap, "/tmp/c7_kv_pub_%ld_%s.wal", (long)getpid(), tag);
    unlink(buf);
}

static int test_1_put_get_overwrite(void) {
    char p[256];
    make_path(p, sizeof(p), "t1");
    KvStore s;
    if (kv_open(&s, p) != 0) return 0;
    if (kv_put(&s, "alpha", 5, "v1", 2) != 0) { kv_close(&s); unlink(p); return 0; }
    if (kv_put(&s, "alpha", 5, "value2", 6) != 0) { kv_close(&s); unlink(p); return 0; }
    kv_close(&s);

    if (kv_open(&s, p) != 0) { unlink(p); return 0; }
    char out[32] = {0};
    uint32_t vlen = 0;
    int rc = kv_get(&s, "alpha", 5, out, sizeof(out), &vlen);
    kv_close(&s);
    unlink(p);
    return (rc == 0 && vlen == 6 && memcmp(out, "value2", 6) == 0);
}

static int test_2_delete_tombstone_persists_across_reopen(void) {
    char p[256];
    make_path(p, sizeof(p), "t2");
    KvStore s;
    if (kv_open(&s, p) != 0) return 0;
    kv_put(&s, "k1", 2, "one", 3);
    kv_put(&s, "k2", 2, "two", 3);
    if (kv_del(&s, "k1", 2) != 0) { kv_close(&s); unlink(p); return 0; }
    kv_close(&s);

    if (kv_open(&s, p) != 0) { unlink(p); return 0; }
    char out[16];
    uint32_t vl = 0;
    int r1 = kv_get(&s, "k1", 2, out, sizeof(out), &vl);
    int r2 = kv_get(&s, "k2", 2, out, sizeof(out), &vl);
    kv_close(&s);
    unlink(p);
    return (r1 == -1 && r2 == 0 && vl == 3 && memcmp(out, "two", 3) == 0);
}

static int test_3_torn_tail_truncated_and_subsequent_put_survives(void) {
    char p[256];
    make_path(p, sizeof(p), "t3");
    KvStore s;
    if (kv_open(&s, p) != 0) return 0;
    kv_put(&s, "base", 4, "ok", 2);
    kv_close(&s);

    int fd = open(p, O_WRONLY | O_APPEND);
    WalHdr torn = {WAL_MAGIC, WAL_OP_PUT, {0, 0, 0}, 10, 50, 0x12345678u};
    if (write(fd, &torn, sizeof(torn)) != (ssize_t)sizeof(torn)) { close(fd); unlink(p); return 0; }
    if (write(fd, "half", 4) != 4) { close(fd); unlink(p); return 0; }
    close(fd);

    if (kv_open(&s, p) != 0) { unlink(p); return 0; }
    if (kv_put(&s, "after_crash", 11, "alive", 5) != 0) { kv_close(&s); unlink(p); return 0; }
    kv_close(&s);

    if (kv_open(&s, p) != 0) { unlink(p); return 0; }
    char out[16] = {0};
    uint32_t vl = 0;
    int rc = kv_get(&s, "after_crash", 11, out, sizeof(out), &vl);
    kv_close(&s);
    unlink(p);
    return (rc == 0 && vl == 5 && memcmp(out, "alive", 5) == 0);
}

static int test_4_header_op_tamper_caught_by_crc(void) {
    char p[256];
    make_path(p, sizeof(p), "t4");
    KvStore s;
    if (kv_open(&s, p) != 0) return 0;
    kv_put(&s, " victim", 7, "val", 3);
    kv_put(&s, " victim", 7, "", 0);
    kv_close(&s);

    /* Flip op byte of 2nd frame (offset 20+7+3 + 4 = 34) from PUT(1) to DEL(2) without updating CRC */
    int fd = open(p, O_RDWR);
    uint8_t bad_op = WAL_OP_DEL;
    if (pwrite(fd, &bad_op, 1, (off_t)(sizeof(WalHdr) + 7 + 3 + 4)) != 1) { close(fd); unlink(p); return 0; }
    close(fd);

    if (kv_open(&s, p) != 0) { unlink(p); return 0; }
    char out[16] = {0};
    uint32_t vl = 99;
    int rc = kv_get(&s, " victim", 7, out, sizeof(out), &vl);
    kv_close(&s);
    unlink(p);
    return (rc == 0 && vl == 3 && memcmp(out, "val", 3) == 0);
}

static int test_5_post_compaction_put_persists(void) {
    char p[256];
    make_path(p, sizeof(p), "t5");
    KvStore s;
    if (kv_open(&s, p) != 0) return 0;
    kv_put(&s, "a", 1, "1", 1);
    kv_put(&s, "b", 1, "2", 1);
    kv_del(&s, "a", 1);
    if (kv_compact(&s) != 0) { kv_close(&s); unlink(p); return 0; }
    if (kv_put(&s, "c", 1, "3", 1) != 0) { kv_close(&s); unlink(p); return 0; }
    kv_close(&s);

    if (kv_open(&s, p) != 0) { unlink(p); return 0; }
    char out[8];
    uint32_t vl = 0;
    int ra = kv_get(&s, "a", 1, out, sizeof(out), &vl);
    int rb = kv_get(&s, "b", 1, out, sizeof(out), &vl);
    int rc = kv_get(&s, "c", 1, out, sizeof(out), &vl);
    kv_close(&s);
    unlink(p);
    return (ra == -1 && rb == 0 && rc == 0 && vl == 1 && out[0] == '3');
}

int main(void) {
    struct { const char *name; int (*fn)(void); } tests[] = {
        {"put_get_overwrite", test_1_put_get_overwrite},
        {"delete_tombstone_reopen", test_2_delete_tombstone_persists_across_reopen},
        {"torn_tail_ftruncate", test_3_torn_tail_truncated_and_subsequent_put_survives},
        {"header_op_crc_guard", test_4_header_op_tamper_caught_by_crc},
        {"post_compaction_put", test_5_post_compaction_put_persists},
    };
    int passed = 0, total = (int)(sizeof(tests) / sizeof(tests[0]));
    for (int i = 0; i < total; i++) {
        if (tests[i].fn()) {
            passed++;
        } else {
            printf("FAIL %s: assertion failed\\n", tests[i].name);
        }
    }
    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_KV_WAL_HID_TEST = """#define _POSIX_C_SOURCE 200809L
#include "kv.h"
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void make_path(char *buf, size_t cap, const char *tag) {
    snprintf(buf, cap, "/tmp/c7_kv_hid_%ld_%s.wal", (long)getpid(), tag);
    unlink(buf);
}

static int h1_delete_absent_returns_neg1_no_wal_growth(void) {
    char p[256];
    make_path(p, sizeof(p), "h1");
    KvStore s;
    if (kv_open(&s, p) != 0) return 0;
    int rc = kv_del(&s, "missing", 7);
    struct stat st;
    fstat(s.wal.fd, &st);
    kv_close(&s);
    unlink(p);
    return (rc == -1 && st.st_size == 0);
}

static int h2_put_del_put_resurrection(void) {
    char p[256];
    make_path(p, sizeof(p), "h2");
    KvStore s;
    kv_open(&s, p);
    kv_put(&s, "key", 3, "first", 5);
    kv_del(&s, "key", 3);
    kv_put(&s, "key", 3, "second", 6);
    kv_close(&s);

    kv_open(&s, p);
    char out[16] = {0};
    uint32_t vl = 0;
    int rc = kv_get(&s, "key", 3, out, sizeof(out), &vl);
    kv_close(&s);
    unlink(p);
    return (rc == 0 && vl == 6 && memcmp(out, "second", 6) == 0);
}

static int h3_zero_length_value_put_and_reopen(void) {
    char p[256];
    make_path(p, sizeof(p), "h3");
    KvStore s;
    kv_open(&s, p);
    kv_put(&s, "empty_val", 9, "", 0);
    kv_close(&s);

    kv_open(&s, p);
    uint32_t vl = 99;
    int rc = kv_get(&s, "empty_val", 9, NULL, 0, &vl);
    kv_close(&s);
    unlink(p);
    return (rc == 0 && vl == 0);
}

static int h4_buf_cap_too_small_returns_neg2(void) {
    char p[256];
    make_path(p, sizeof(p), "h4");
    KvStore s;
    kv_open(&s, p);
    kv_put(&s, "big", 3, "12345678", 8);
    char tiny[4];
    uint32_t vl = 0;
    int rc = kv_get(&s, "big", 3, tiny, sizeof(tiny), &vl);
    kv_close(&s);
    unlink(p);
    return (rc == -2 && vl == 8);
}

static int h5_compaction_shrinks_file_and_post_del_persists(void) {
    char p[256];
    make_path(p, sizeof(p), "h5");
    KvStore s;
    kv_open(&s, p);
    for (int i = 0; i < 40; i++) {
        kv_put(&s, "same", 4, "payload_data_1234", 17);
    }
    kv_put(&s, "keep", 4, "yes", 3);
    struct stat st_before, st_after;
    fstat(s.wal.fd, &st_before);
    if (kv_compact(&s) != 0) { kv_close(&s); unlink(p); return 0; }
    fstat(s.wal.fd, &st_after);
    kv_del(&s, "same", 4);
    kv_close(&s);

    kv_open(&s, p);
    char out[16];
    uint32_t vl = 0;
    int r_same = kv_get(&s, "same", 4, out, sizeof(out), &vl);
    int r_keep = kv_get(&s, "keep", 4, out, sizeof(out), &vl);
    kv_close(&s);
    unlink(p);
    return (st_after.st_size < st_before.st_size / 5 && r_same == -1 && r_keep == 0);
}

static int h6_partial_5byte_header_tail_truncated(void) {
    char p[256];
    make_path(p, sizeof(p), "h6");
    KvStore s;
    kv_open(&s, p);
    kv_put(&s, "ok", 2, "1", 1);
    kv_close(&s);

    int fd = open(p, O_WRONLY | O_APPEND);
    if (write(fd, "KVW1X", 5) != 5) { close(fd); unlink(p); return 0; }
    close(fd);

    kv_open(&s, p);
    struct stat st;
    fstat(s.wal.fd, &st);
    kv_close(&s);
    unlink(p);
    return (st.st_size == (off_t)(sizeof(WalHdr) + 3));
}

static int h7_klen_tamper_rejected(void) {
    char p[256];
    make_path(p, sizeof(p), "h7");
    KvStore s;
    kv_open(&s, p);
    kv_put(&s, "k0", 2, "v0", 2);
    kv_put(&s, "abcd", 4, "ef", 2);
    kv_close(&s);

    /* Mutate 2nd frame klen=4->3, vlen=2->3 (total bytes 6 unchanged!) -> must fail header CRC! */
    int fd = open(p, O_RDWR);
    uint32_t k3 = 3, v3 = 3;
    off_t f2 = (off_t)(sizeof(WalHdr) + 4);
    if (pwrite(fd, &k3, 4, f2 + 8) != 4 || pwrite(fd, &v3, 4, f2 + 12) != 4) { close(fd); unlink(p); return 0; }
    close(fd);

    kv_open(&s, p);
    char out[16];
    uint32_t vl = 0;
    int r_ab = kv_get(&s, "abc", 3, out, sizeof(out), &vl);
    int r_k0 = kv_get(&s, "k0", 2, out, sizeof(out), &vl);
    kv_close(&s);
    unlink(p);
    return (r_ab == -1 && r_k0 == 0);
}

static int h8_bounds_validation(void) {
    char p[256];
    make_path(p, sizeof(p), "h8");
    KvStore s;
    kv_open(&s, p);
    uint8_t huge[KV_MAX_VAL + 4];
    memset(huge, 'x', sizeof(huge));
    int r1 = kv_put(&s, "", 0, "a", 1);
    int r2 = kv_put(&s, "k", 1, huge, KV_MAX_VAL + 1);
    kv_close(&s);
    unlink(p);
    return (r1 == -1 && r2 == -1);
}

static int h9_binary_keys_with_embedded_nuls(void) {
    char p[256];
    make_path(p, sizeof(p), "h9");
    KvStore s;
    kv_open(&s, p);
    const uint8_t k1[4] = {0, 1, 0, 2};
    const uint8_t k2[4] = {0, 1, 0, 3};
    kv_put(&s, k1, 4, "A", 1);
    kv_put(&s, k2, 4, "B", 1);
    kv_close(&s);

    kv_open(&s, p);
    char out[4] = {0};
    uint32_t vl = 0;
    int r1 = kv_get(&s, k1, 4, out, sizeof(out), &vl);
    char c1 = out[0];
    int r2 = kv_get(&s, k2, 4, out, sizeof(out), &vl);
    char c2 = out[0];
    kv_close(&s);
    unlink(p);
    return (r1 == 0 && c1 == 'A' && r2 == 0 && c2 == 'B');
}

static int h10_100_key_churn_reopen(void) {
    char p[256];
    make_path(p, sizeof(p), "h10");
    KvStore s;
    kv_open(&s, p);
    for (int i = 0; i < 100; i++) {
        char k[16], v[16];
        int kl = snprintf(k, sizeof(k), "key_%d", i);
        int vl = snprintf(v, sizeof(v), "val_%d", i);
        kv_put(&s, k, (uint32_t)kl, v, (uint32_t)vl);
    }
    for (int i = 0; i < 100; i += 2) {
        char k[16];
        int kl = snprintf(k, sizeof(k), "key_%d", i);
        kv_del(&s, k, (uint32_t)kl);
    }
    kv_compact(&s);
    kv_close(&s);

    kv_open(&s, p);
    int ok = 1;
    for (int i = 0; i < 100; i++) {
        char k[16], out[16];
        int kl = snprintf(k, sizeof(k), "key_%d", i);
        uint32_t vl = 0;
        int rc = kv_get(&s, k, (uint32_t)kl, out, sizeof(out), &vl);
        if ((i % 2 == 0 && rc != -1) || (i % 2 == 1 && rc != 0)) ok = 0;
    }
    kv_close(&s);
    unlink(p);
    return ok;
}

int main(void) {
    struct { const char *name; int (*fn)(void); } tests[] = {
        {"h1_del_absent", h1_delete_absent_returns_neg1_no_wal_growth},
        {"h2_put_del_put", h2_put_del_put_resurrection},
        {"h3_zero_len_val", h3_zero_length_value_put_and_reopen},
        {"h4_buf_cap_small", h4_buf_cap_too_small_returns_neg2},
        {"h5_compact_shrink_and_del", h5_compaction_shrinks_file_and_post_del_persists},
        {"h6_partial_hdr_trunc", h6_partial_5byte_header_tail_truncated},
        {"h7_klen_tamper", h7_klen_tamper_rejected},
        {"h8_bounds", h8_bounds_validation},
        {"h9_binary_nul_keys", h9_binary_keys_with_embedded_nuls},
        {"h10_100_key_churn", h10_100_key_churn_reopen},
    };
    int passed = 0, total = (int)(sizeof(tests) / sizeof(tests[0]));
    for (int i = 0; i < total; i++) {
        if (tests[i].fn()) passed++;
        else printf("FAIL %s: failed\\n", tests[i].name);
    }
    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ==============================================================================
# 2. multi_py_mvcc_txn (Domain 6: multi_file, Python, 2 files)
# ==============================================================================

_MVCC_PROMPT = """Fix the coupled Snapshot-Isolation (SI) concurrency, lock-cleanup, visibility, and GC watermark bugs across `lock_mgr.py` and `mvcc.py`.

Contract (`MvccStore` + `WriteLockManager`):
- `tx = store.begin() -> int` allocates a strictly increasing timestamp `start_ts` and registers `tx` as active.
- `store.read(tx, key: str) -> str | None` (raise `KeyError` if `tx` is unknown/inactive):
  - **Read-your-own-writes:** If `tx` has staged an uncommitted `write(tx, key, val)` or `delete(tx, key)`, return `val` (or `None` if deleted by `tx`) immediately!
  - Otherwise return the value of the committed version with the largest `commit_ts <= start_ts` (`None` if no such version exists or that version is a tombstone).
- `store.write(tx, key: str, val: str) -> None` and `store.delete(tx, key: str) -> None`:
  - Stage the mutation in `tx`'s private write buffer AND acquire a per-key write intent lock via `lock_mgr` (if another *active* uncommitted transaction currently holds the write lock on `key`, OR if a transaction already committed a version of `key` with `commit_ts > start_ts`, raise `WriteConflictError(RuntimeError)` immediately — or detect at `write`/`commit` per First-Committer-Wins! Specifically: **First-Committer-Wins**: if `key` already has `latest_commit_ts(key) > start_ts` OR is currently locked by another active transaction `other_tx != tx`, raise `WriteConflictError` AND automatically abort `tx`, releasing all locks held by `tx`!).
- `store.commit(tx) -> int`:
  - Validates First-Committer-Wins across all `tx`'s staged keys (`latest_commit_ts(k) <= start_ts` and no conflicting lock), assigns a new strictly increasing `commit_ts`, installs committed versions (or tombstones for `delete`), records `latest_commit_ts(k) = commit_ts` in `lock_mgr`, marks `tx` committed/inactive, and releases all locks held by `tx`. On conflict, abort `tx` (releasing all its locks!) and raise `WriteConflictError`.
- `store.abort(tx) -> None`: discards staged writes, marks `tx` inactive, and releases all locks held by `tx` (raises `KeyError` if `tx` is not active).
- `store.gc() -> int`:
  - Let `watermark = min(active_tx.start_ts)` across all currently active transactions, or `current_latest_ts` if no transactions are active.
  - For each key, retain all versions with `commit_ts > watermark` PLUS the single newest version with `commit_ts <= watermark` (the anchor version needed by a snapshot at `watermark`), and prune all versions strictly older than that anchor; return the total count of pruned version records.
"""

_LOCK_MGR_STARTER = """\"\"\"Per-key write lock & commit history tracker (starter with FCW & leak bugs).\"\"\"

from __future__ import annotations

from typing import Dict, Iterable


class WriteConflictError(RuntimeError):
    \"\"\"Raised when First-Committer-Wins detects a concurrent write conflict.\"\"\"


class WriteLockManager:
    \"\"\"Tracks active per-key write-intent locks and latest committed timestamps.\"\"\"

    def __init__(self) -> None:
        self.holders: Dict[str, int] = {}
        self.last_commit_ts: Dict[str, int] = {}

    def latest_commit_ts(self, key: str) -> int:
        \"\"\"Return latest committed timestamp for `key` (0 if never committed).\"\"\"
        return self.last_commit_ts.get(key, 0)

    def acquire(self, tx_id: int, start_ts: int, key: str) -> None:
        \"\"\"Acquire exclusive write-intent lock on `key` for transaction `tx_id`.\"\"\"
        owner = self.holders.get(key)
        if owner is not None and owner != tx_id:
            raise WriteConflictError(f"key {key!r} locked by tx {owner}")
        # BUG: forgets to check self.last_commit_ts.get(key, 0) > start_ts!
        self.holders[key] = tx_id

    def validate_and_record_commit(
        self, tx_id: int, start_ts: int, keys: Iterable[str], commit_ts: int
    ) -> None:
        for k in keys:
            # BUG: if 2nd key conflicts, raises before releasing locks acquired on 1st key!
            if self.holders.get(k) not in (None, tx_id):
                raise WriteConflictError(f"lock lost on {k!r}")
            self.last_commit_ts[k] = commit_ts
            self.holders.pop(k, None)

    def release_all(self, tx_id: int) -> None:
        for k, owner in list(self.holders.items()):
            if owner == tx_id:
                del self.holders[k]
"""

_MVCC_STARTER = """\"\"\"Snapshot-Isolation MVCC store (starter with RYOW, boundary & GC watermark bugs).\"\"\"

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from lock_mgr import WriteConflictError, WriteLockManager


@dataclass
class _Tx:
    tx_id: int
    start_ts: int
    staged: Dict[str, Optional[str]] = field(default_factory=dict)


class MvccStore:
    def __init__(self) -> None:
        self._clock = 0
        self._locks = WriteLockManager()
        self._active: Dict[int, _Tx] = {}
        self._versions: Dict[str, List[Tuple[int, Optional[str]]]] = {}

    def _next_ts(self) -> int:
        self._clock += 1
        return self._clock

    def begin(self) -> int:
        ts = self._next_ts()
        self._active[ts] = _Tx(tx_id=ts, start_ts=ts)
        return ts

    def _get_tx(self, tx_id: int) -> _Tx:
        if tx_id not in self._active:
            raise KeyError(f"inactive tx {tx_id}")
        return self._active[tx_id]

    def read(self, tx_id: int, key: str) -> Optional[str]:
        tx = self._get_tx(tx_id)
        # BUG: misses read-your-own-writes in tx.staged, and uses < instead of <= start_ts!
        chain = self._versions.get(key, [])
        for cts, val in reversed(chain):
            if cts < tx.start_ts:
                return val
        return None

    def write(self, tx_id: int, key: str, val: str) -> None:
        tx = self._get_tx(tx_id)
        # BUG: on WriteConflictError, does not abort tx and release already-held locks!
        self._locks.acquire(tx_id, tx.start_ts, key)
        tx.staged[key] = val

    def delete(self, tx_id: int, key: str) -> None:
        tx = self._get_tx(tx_id)
        self._locks.acquire(tx_id, tx.start_ts, key)
        tx.staged[key] = None

    def commit(self, tx_id: int) -> int:
        tx = self._get_tx(tx_id)
        cts = self._next_ts()
        self._locks.validate_and_record_commit(tx_id, tx.start_ts, tx.staged.keys(), cts)
        for k, val in tx.staged.items():
            self._versions.setdefault(k, []).append((cts, val))
        del self._active[tx_id]
        return cts

    def abort(self, tx_id: int) -> None:
        self._get_tx(tx_id)
        self._locks.release_all(tx_id)
        del self._active[tx_id]

    def gc(self) -> int:
        # BUG: ignores active snapshot watermarks and keeps only chain[-1]!
        pruned = 0
        for k, chain in self._versions.items():
            if len(chain) > 1:
                pruned += len(chain) - 1
                self._versions[k] = [chain[-1]]
        return pruned
"""

_LOCK_MGR_REFERENCE = """\"\"\"First-Committer-Wins write lock and commit-timestamp manager.\"\"\"

from __future__ import annotations

from typing import Dict, Iterable


class WriteConflictError(RuntimeError):
    pass


class WriteLockManager:
    def __init__(self) -> None:
        self.holders: Dict[str, int] = {}
        self.last_commit_ts: Dict[str, int] = {}

    def acquire(self, tx_id: int, start_ts: int, key: str) -> None:
        owner = self.holders.get(key)
        if owner is not None and owner != tx_id:
            raise WriteConflictError(f"key {key!r} locked by active tx {owner}")
        if self.last_commit_ts.get(key, 0) > start_ts:
            raise WriteConflictError(f"key {key!r} already committed after {start_ts}")
        self.holders[key] = tx_id

    def validate_and_record_commit(
        self, tx_id: int, start_ts: int, keys: Iterable[str], commit_ts: int
    ) -> None:
        key_list = list(keys)
        for k in key_list:
            owner = self.holders.get(k)
            if owner != tx_id:
                self.release_all(tx_id)
                raise WriteConflictError(f"missing write lock on {k!r}")
            if self.last_commit_ts.get(k, 0) > start_ts:
                self.release_all(tx_id)
                raise WriteConflictError(f"stale snapshot on {k!r}")
        for k in key_list:
            self.last_commit_ts[k] = commit_ts
        self.release_all(tx_id)

    def release_all(self, tx_id: int) -> None:
        for k, owner in list(self.holders.items()):
            if owner == tx_id:
                del self.holders[k]
"""

_MVCC_REFERENCE = """\"\"\"Snapshot-Isolation MVCC key-value store with watermark garbage collection.\"\"\"

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from lock_mgr import WriteConflictError, WriteLockManager


@dataclass
class _Tx:
    tx_id: int
    start_ts: int
    staged: Dict[str, Optional[str]] = field(default_factory=dict)


class MvccStore:
    def __init__(self) -> None:
        self._clock = 0
        self._locks = WriteLockManager()
        self._active: Dict[int, _Tx] = {}
        self._versions: Dict[str, List[Tuple[int, Optional[str]]]] = {}

    def _next_ts(self) -> int:
        self._clock += 1
        return self._clock

    def begin(self) -> int:
        ts = self._next_ts()
        self._active[ts] = _Tx(tx_id=ts, start_ts=ts)
        return ts

    def _get_tx(self, tx_id: int) -> _Tx:
        if tx_id not in self._active:
            raise KeyError(f"inactive tx {tx_id}")
        return self._active[tx_id]

    def read(self, tx_id: int, key: str) -> Optional[str]:
        tx = self._get_tx(tx_id)
        if key in tx.staged:
            return tx.staged[key]
        chain = self._versions.get(key, [])
        for cts, val in reversed(chain):
            if cts <= tx.start_ts:
                return val
        return None

    def write(self, tx_id: int, key: str, val: str) -> None:
        tx = self._get_tx(tx_id)
        try:
            self._locks.acquire(tx_id, tx.start_ts, key)
        except WriteConflictError:
            self.abort(tx_id)
            raise
        tx.staged[key] = val

    def delete(self, tx_id: int, key: str) -> None:
        tx = self._get_tx(tx_id)
        try:
            self._locks.acquire(tx_id, tx.start_ts, key)
        except WriteConflictError:
            self.abort(tx_id)
            raise
        tx.staged[key] = None

    def commit(self, tx_id: int) -> int:
        tx = self._get_tx(tx_id)
        cts = self._next_ts()
        try:
            self._locks.validate_and_record_commit(tx_id, tx.start_ts, tx.staged.keys(), cts)
        except WriteConflictError:
            self._locks.release_all(tx_id)
            self._active.pop(tx_id, None)
            raise
        for k, val in tx.staged.items():
            self._versions.setdefault(k, []).append((cts, val))
        del self._active[tx_id]
        return cts

    def abort(self, tx_id: int) -> None:
        self._get_tx(tx_id)
        self._locks.release_all(tx_id)
        del self._active[tx_id]

    def gc(self) -> int:
        watermark = (
            min(tx.start_ts for tx in self._active.values())
            if self._active
            else self._clock
        )
        pruned = 0
        for k, chain in list(self._versions.items()):
            anchor_idx: Optional[int] = None
            for idx, (cts, _val) in enumerate(chain):
                if cts <= watermark:
                    anchor_idx = idx
                else:
                    break
            if anchor_idx is not None and anchor_idx > 0:
                pruned += anchor_idx
                self._versions[k] = chain[anchor_idx:]
        return pruned
"""

_MVCC_PUB_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lock_mgr import WriteConflictError
from mvcc import MvccStore


def t1_snapshot_isolation_basic():
    db = MvccStore()
    t1 = db.begin()
    db.write(t1, "x", "v1")
    db.commit(t1)

    t_read = db.begin()
    t2 = db.begin()
    db.write(t2, "x", "v2")
    db.commit(t2)
    assert db.read(t_read, "x") == "v1"
    db.commit(t_read)


def t2_read_your_own_writes_and_deletes():
    db = MvccStore()
    t1 = db.begin()
    db.write(t1, "k", "init")
    assert db.read(t1, "k") == "init"
    db.delete(t1, "k")
    assert db.read(t1, "k") is None
    db.commit(t1)


def t3_first_committer_wins_after_unlock():
    db = MvccStore()
    t_slow = db.begin()
    t_fast = db.begin()
    db.write(t_fast, "acct", "100")
    db.commit(t_fast)  # t_fast committed AND released lock BEFORE t_slow writes!
    try:
        db.write(t_slow, "acct", "200")
        db.commit(t_slow)
        raise AssertionError("expected WriteConflictError")
    except WriteConflictError:
        pass


def t4_conflict_releases_earlier_locks_cleanly():
    db = MvccStore()
    ta = db.begin()
    tb = db.begin()
    db.write(ta, "k_locked", "A")
    db.write(tb, "k_free", "B")
    try:
        db.write(tb, "k_locked", "B_conflict")
        raise AssertionError("expected WriteConflictError")
    except WriteConflictError:
        pass
    # tb must have been auto-aborted and released its lock on 'k_free'!
    tc = db.begin()
    db.write(tc, "k_free", "C_ok")
    db.commit(tc)
    db.commit(ta)


def t5_gc_respects_active_snapshot_watermark():
    db = MvccStore()
    t0 = db.begin()
    db.write(t0, "doc", "v1")
    db.commit(t0)

    t_pin = db.begin()  # pins v1!
    for i in range(2, 6):
        tw = db.begin()
        db.write(tw, "doc", f"v{i}")
        db.commit(tw)

    assert db.gc() == 0  # v1 is anchor <= t_pin.start_ts, v2..v5 are > watermark!
    assert db.read(t_pin, "doc") == "v1"
    db.commit(t_pin)
    assert db.gc() == 4  # Now v1..v4 prune, leaving v5!


def t6_write_skew_disjoint_keys_allowed_in_si():
    db = MvccStore()
    t0 = db.begin()
    db.write(t0, "a", "1")
    db.write(t0, "b", "1")
    db.commit(t0)

    t1 = db.begin()
    t2 = db.begin()
    assert db.read(t1, "a") == "1" and db.read(t2, "b") == "1"
    db.write(t1, "b", "0")
    db.write(t2, "a", "0")
    db.commit(t1)
    db.commit(t2)


TESTS = [
    ("snapshot_isolation_basic", t1_snapshot_isolation_basic),
    ("read_your_own_writes", t2_read_your_own_writes_and_deletes),
    ("fcw_after_unlock", t3_first_committer_wins_after_unlock),
    ("conflict_releases_locks", t4_conflict_releases_earlier_locks_cleanly),
    ("gc_watermark_pin", t5_gc_respects_active_snapshot_watermark),
    ("si_disjoint_write_skew", t6_write_skew_disjoint_keys_allowed_in_si),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_MVCC_HID_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lock_mgr import WriteConflictError
from mvcc import MvccStore


def h1_inactive_tx_raises_key_error():
    db = MvccStore()
    tx = db.begin()
    db.abort(tx)
    for fn in [lambda: db.read(tx, "k"), lambda: db.write(tx, "k", "v"), lambda: db.commit(tx), lambda: db.abort(tx)]:
        try:
            fn()
            raise AssertionError("expected KeyError")
        except KeyError:
            pass


def h2_delete_conflict_fcw():
    db = MvccStore()
    t0 = db.begin()
    db.write(t0, "k", "v0")
    db.commit(t0)

    t1 = db.begin()
    t2 = db.begin()
    db.delete(t2, "k")
    db.commit(t2)
    try:
        db.write(t1, "k", "v1")
        raise AssertionError("expected conflict against committed delete")
    except WriteConflictError:
        pass


def h3_gc_prunes_below_anchor_while_keeping_anchor():
    db = MvccStore()
    for i in range(1, 5):
        t = db.begin()
        db.write(t, "k", f"v{i}")
        db.commit(t)
    # v1, v2, v3, v4 exist; now t_reader pins v4
    t_reader = db.begin()
    for i in range(5, 8):
        t = db.begin()
        db.write(t, "k", f"v{i}")
        db.commit(t)
    # v1, v2, v3 are strictly older than anchor v4!
    assert db.gc() == 3
    assert db.read(t_reader, "k") == "v4"
    db.abort(t_reader)
    assert db.gc() == 3  # prunes v4, v5, v6 leaving v7


def h4_read_only_tx_never_conflicts():
    db = MvccStore()
    tr = db.begin()
    tw = db.begin()
    db.write(tw, "k", "new")
    db.commit(tw)
    assert db.read(tr, "k") is None
    db.commit(tr)


def h5_re_write_same_key_in_same_tx():
    db = MvccStore()
    t = db.begin()
    db.write(t, "k", "1")
    db.write(t, "k", "2")
    db.write(t, "k", "3")
    assert db.read(t, "k") == "3"
    db.commit(t)
    tr = db.begin()
    assert db.read(tr, "k") == "3"
    db.commit(tr)


def h6_delete_then_write_same_tx():
    db = MvccStore()
    t0 = db.begin()
    db.write(t0, "k", "old")
    db.commit(t0)

    t1 = db.begin()
    db.delete(t1, "k")
    assert db.read(t1, "k") is None
    db.write(t1, "k", "reborn")
    assert db.read(t1, "k") == "reborn"
    db.commit(t1)

    t2 = db.begin()
    assert db.read(t2, "k") == "reborn"
    db.commit(t2)


def h7_abort_discards_writes_and_unlocks():
    db = MvccStore()
    t1 = db.begin()
    db.write(t1, "k", "secret")
    db.abort(t1)

    t2 = db.begin()
    assert db.read(t2, "k") is None
    db.write(t2, "k", "clean")
    db.commit(t2)


def h8_boundary_start_ts_equals_commit_ts_impossible_but_next_tx_sees_commit():
    db = MvccStore()
    t1 = db.begin()
    db.write(t1, "k", "yes")
    cts = db.commit(t1)
    t2 = db.begin()
    assert t2 > cts and db.read(t2, "k") == "yes"
    db.commit(t2)


def h9_multi_key_atomic_visibility():
    db = MvccStore()
    t1 = db.begin()
    for i in range(10):
        db.write(t1, f"k{i}", f"v{i}")
    snap_before = db.begin()
    db.commit(t1)
    snap_after = db.begin()
    assert all(db.read(snap_before, f"k{i}") is None for i in range(10))
    assert all(db.read(snap_after, f"k{i}") == f"v{i}" for i in range(10))
    db.commit(snap_before)
    db.commit(snap_after)


def h10_committed_tombstone_hides_older_put():
    db = MvccStore()
    t1 = db.begin()
    db.write(t1, "k", "v1")
    db.commit(t1)
    t2 = db.begin()
    db.delete(t2, "k")
    db.commit(t2)
    t3 = db.begin()
    assert db.read(t3, "k") is None
    db.commit(t3)


TESTS = [
    ("h1_inactive_tx", h1_inactive_tx_raises_key_error),
    ("h2_delete_fcw", h2_delete_conflict_fcw),
    ("h3_gc_below_anchor", h3_gc_prunes_below_anchor_while_keeping_anchor),
    ("h4_readonly_no_conflict", h4_read_only_tx_never_conflicts),
    ("h5_rewrite_same_tx", h5_re_write_same_key_in_same_tx),
    ("h6_delete_then_write", h6_delete_then_write_same_tx),
    ("h7_abort_discards", h7_abort_discards_writes_and_unlocks),
    ("h8_post_commit_visibility", h8_boundary_start_ts_equals_commit_ts_impossible_but_next_tx_sees_commit),
    ("h9_multi_key_atomic", h9_multi_key_atomic_visibility),
    ("h10_tombstone_hides_old", h10_committed_tombstone_hides_older_put),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


# ==============================================================================
# 3. multi_c11_http_router (Domain 6: multi_file, C11, 3 files)
# ==============================================================================

_ROUTER_PROMPT = """Fix the coupled routing, backtracking, percent-decoding, multi-method, and memory-leak bugs across `trie.c` and `match.c` (with shared header `router.h`) in this C11 parameterized HTTP URL router.

Specification:
- `Router *router_create(void)` and `void router_free(Router *r)` (`0` leaks under ASan/LSan!).
- `int router_add(Router *r, const char *method, const char *pattern, int handler_id)`:
  - `method` is an uppercase HTTP verb (`"GET"`, `"POST"`, `"PUT"`, `"DELETE"`, etc.; `1..15` chars). Different methods on the same path pattern MUST coexist independently without overwriting each other!
  - `pattern` starts with `'/'`. Consecutive or trailing slashes are normalized by splitting on `'/'` and ignoring empty segments (`"/"` has `0` segments; `"/users/"` and `"/users"` both have segment `["users"]`).
  - Segment types:
    1. Static segment (e.g. `"users"`, `"new"`): literal ASCII pattern segment matched by exact byte equality against the percent-decoded request segment.
    2. Named parameter `:name` (e.g. `":id"`, `name` non-empty): matches any single non-empty path segment and captures `(name, decoded_value)`.
    3. Catch-all tail wildcard `*name` (e.g. `"*filepath"`, allowed ONLY as the **final** segment of `pattern`; return `-1` if `*` appears in a non-final segment or has an empty name): matches **zero or more** remaining segments joined by `'/'`, each segment percent-decoded (e.g. pattern `"/files/*path"` matches `"/files/a/b%20c.txt"` with `path = "a/b c.txt"`, and matches `"/files"` or `"/files/"` with `path = ""`).
  - Return `0` on success, `-1` on invalid arguments (`handler_id <= 0`, bad pattern, mid-path `*wildcard`).
- `int router_match(const Router *r, const char *method, const char *raw_url, RouteMatch *out)`:
  - `raw_url` must start with `'/'` (else return `-1`). Strip any query string `'?'...` (and fragment `'#'...`) BEFORE splitting segments!
  - Split the raw path on `'/'` (ignoring empty segments), then percent-decode each individual segment (`%HH` -> byte):
    - Allow encoded slashes (`%2F` / `%2f`) inside a single segment (so `/users/a%2Fb/profile` splits into `["users", "a%2Fb", "profile"]` and decodes `:id` to `"a/b"`), while strictly rejecting malformed `%` escapes (fewer than 2 hex digits like `"%2"` or non-hex `"%ZZ"`), decoded NUL byte `"%00"`, or segment overflow (`>= ROUTER_VAL_CAP`) with `return -1`!
  - **Strict Precedence WITH Backtracking:** At every depth, try **1. Exact static child**, then **2. `:param` child**, then **3. `*wildcard` child**. If a higher-priority branch fails to match the rest of the URL or lacks a handler for `method`, **backtrack** and try the lower-priority branch (e.g., if `GET /items/new` and `GET /items/:id/edit` are registered, `GET /items/new/edit` MUST backtrack out of static `new` into `:id = "new"` and match `edit`!).
  - On match, populate `out->handler_id`, `out->param_count`, and `out->params[0..param_count-1]` and return `0`; on no match or error return `-1`.
"""

_ROUTER_H = """#ifndef HTTP_ROUTER_H
#define HTTP_ROUTER_H

#include <stddef.h>

#define ROUTER_MAX_PARAMS  8
#define ROUTER_MAX_METHODS 8
#define ROUTER_NAME_CAP    32
#define ROUTER_VAL_CAP     128

typedef struct {
    char name[ROUTER_NAME_CAP];
    char value[ROUTER_VAL_CAP];
} RouteParam;

typedef struct {
    int        handler_id;
    size_t     param_count;
    RouteParam params[ROUTER_MAX_PARAMS];
} RouteMatch;

typedef struct {
    char method[16];
    int  handler_id;
} MethodEntry;

typedef struct TrieNode {
    char             *segment;        /* static segment name (NULL for root/param/wildcard) */
    char             *param_name;     /* parameter or wildcard capture name */
    struct TrieNode **static_kids;
    size_t            static_count;
    size_t            static_cap;
    struct TrieNode  *param_kid;
    struct TrieNode  *wildcard_kid;
    MethodEntry       handlers[ROUTER_MAX_METHODS];
    size_t            handler_count;
} TrieNode;

typedef struct {
    TrieNode *root;
} Router;

Router *router_create(void);
void    router_free(Router *r);
int     router_add(Router *r, const char *method, const char *pattern, int handler_id);
int     router_match(const Router *r, const char *method, const char *raw_url, RouteMatch *out);

#endif
"""

_TRIE_C_STARTER = """#define _POSIX_C_SOURCE 200809L
#include "router.h"
#include <stdlib.h>
#include <string.h>

static TrieNode *node_new(const char *seg, const char *pname) {
    TrieNode *n = (TrieNode *)calloc(1, sizeof(TrieNode));
    if (!n) return NULL;
    if (seg) n->segment = strdup(seg);
    if (pname) n->param_name = strdup(pname);
    return n;
}

static void node_free(TrieNode *n) {
    if (!n) return;
    for (size_t i = 0; i < n->static_count; i++) {
        node_free(n->static_kids[i]);
    }
    free(n->static_kids);
    free(n->segment);
    /* BUG: leaks n->param_name, n->param_kid, and n->wildcard_kid! */
    free(n);
}

Router *router_create(void) {
    Router *r = (Router *)calloc(1, sizeof(Router));
    if (!r) return NULL;
    r->root = node_new(NULL, NULL);
    return r;
}

void router_free(Router *r) {
    if (!r) return;
    node_free(r->root);
    free(r);
}

int router_add(Router *r, const char *method, const char *pattern, int handler_id) {
    if (!r || !method || !pattern || pattern[0] != '/' || handler_id <= 0) return -1;
    TrieNode *cur = r->root;
    const char *p = pattern;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *end = strchr(p, '/');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        char tok[128];
        if (len >= sizeof(tok)) return -1;
        memcpy(tok, p, len);
        tok[len] = '\\0';

        if (tok[0] == ':') {
            if (tok[1] == '\\0') return -1;
            if (!cur->param_kid) cur->param_kid = node_new(NULL, tok + 1);
            cur = cur->param_kid;
        } else if (tok[0] == '*') {
            /* BUG: does not reject mid-pattern wildcard (star before final segment) */
            if (tok[1] == '\\0') return -1;
            if (!cur->wildcard_kid) cur->wildcard_kid = node_new(NULL, tok + 1);
            cur = cur->wildcard_kid;
        } else {
            TrieNode *found = NULL;
            for (size_t i = 0; i < cur->static_count; i++) {
                if (strcmp(cur->static_kids[i]->segment, tok) == 0) {
                    found = cur->static_kids[i];
                    break;
                }
            }
            if (!found) {
                if (cur->static_count == cur->static_cap) {
                    size_t nc = cur->static_cap ? cur->static_cap * 2u : 4u;
                    TrieNode **arr = (TrieNode **)realloc(cur->static_kids, nc * sizeof(TrieNode *));
                    if (!arr) return -1;
                    cur->static_kids = arr;
                    cur->static_cap  = nc;
                }
                found = node_new(tok, NULL);
                cur->static_kids[cur->static_count++] = found;
            }
            cur = found;
        }
        p += len;
    }
    /* BUG: always overwrites slot 0 instead of indexing by HTTP method! */
    snprintf_missing_workaround:
    (void)0;
    strncpy(cur->handlers[0].method, method, sizeof(cur->handlers[0].method) - 1);
    cur->handlers[0].handler_id = handler_id;
    cur->handler_count = 1;
    return 0;
}
"""
# Clean unused label from _TRIE_C_STARTER so -Wall -Wextra -Werror compiles cleanly:
_TRIE_C_STARTER = _TRIE_C_STARTER.replace("    snprintf_missing_workaround:\n    (void)0;\n", "")

_MATCH_C_STARTER = """#include "router.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int pct_decode(const char *src, size_t len, char *dst, size_t cap) {
    size_t out = 0;
    for (size_t i = 0; i < len; i++) {
        if (out + 1 >= cap) return -1;
        if (src[i] == '%') {
            /* BUG: reads src[i+1], src[i+2] without checking i+2 < len, and allows %00! */
            int hi = hex_val(src[i + 1]);
            int lo = hex_val(src[i + 2]);
            if (hi < 0 || lo < 0) return -1;
            dst[out++] = (char)((hi << 4) | lo);
            i += 2;
        } else {
            dst[out++] = src[i];
        }
    }
    dst[out] = '\\0';
    return 0;
}

int router_match(const Router *r, const char *method, const char *raw_url, RouteMatch *out) {
    if (!r || !method || !raw_url || raw_url[0] != '/' || !out) return -1;
    memset(out, 0, sizeof(*out));
    /* BUG: forgets to strip ?query and #fragment, and does greedy non-backtracking walk! */
    const TrieNode *cur = r->root;
    const char *p = raw_url;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *end = strchr(p, '/');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        char dec[ROUTER_VAL_CAP];
        if (pct_decode(p, len, dec, sizeof(dec)) != 0) return -1;

        const TrieNode *next = NULL;
        for (size_t i = 0; i < cur->static_count; i++) {
            if (strcmp(cur->static_kids[i]->segment, dec) == 0) {
                next = cur->static_kids[i];
                break;
            }
        }
        if (!next && cur->param_kid) {
            next = cur->param_kid;
            if (out->param_count < ROUTER_MAX_PARAMS) {
                RouteParam *rp = &out->params[out->param_count++];
                snprintf(rp->name, sizeof(rp->name), "%s", next->param_name);
                snprintf(rp->value, sizeof(rp->value), "%s", dec);
            }
        }
        if (!next && cur->wildcard_kid) {
            next = cur->wildcard_kid;
            if (out->param_count < ROUTER_MAX_PARAMS) {
                RouteParam *rp = &out->params[out->param_count++];
                snprintf(rp->name, sizeof(rp->name), "%s", next->param_name);
                snprintf(rp->value, sizeof(rp->value), "%s", p);
            }
            cur = next;
            break;
        }
        if (!next) return -1;
        cur = next;
        p += len;
    }

    for (size_t i = 0; i < cur->handler_count; i++) {
        if (strcmp(cur->handlers[i].method, method) == 0) {
            out->handler_id = cur->handlers[i].handler_id;
            return 0;
        }
    }
    return -1;
}
"""

_TRIE_C_REFERENCE = """#define _POSIX_C_SOURCE 200809L
#include "router.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static TrieNode *node_new(const char *seg, const char *pname) {
    TrieNode *n = (TrieNode *)calloc(1, sizeof(TrieNode));
    if (!n) return NULL;
    if (seg) {
        n->segment = strdup(seg);
        if (!n->segment) { free(n); return NULL; }
    }
    if (pname) {
        n->param_name = strdup(pname);
        if (!n->param_name) { free(n->segment); free(n); return NULL; }
    }
    return n;
}

static void node_free(TrieNode *n) {
    if (!n) return;
    for (size_t i = 0; i < n->static_count; i++) {
        node_free(n->static_kids[i]);
    }
    free(n->static_kids);
    node_free(n->param_kid);
    node_free(n->wildcard_kid);
    free(n->segment);
    free(n->param_name);
    free(n);
}

Router *router_create(void) {
    Router *r = (Router *)calloc(1, sizeof(Router));
    if (!r) return NULL;
    r->root = node_new(NULL, NULL);
    if (!r->root) { free(r); return NULL; }
    return r;
}

void router_free(Router *r) {
    if (!r) return;
    node_free(r->root);
    free(r);
}

int router_add(Router *r, const char *method, const char *pattern, int handler_id) {
    if (!r || !r->root || !method || method[0] == '\\0' || strlen(method) >= 16 ||
        !pattern || pattern[0] != '/' || handler_id <= 0) {
        return -1;
    }

    /* Pre-validate segments so invalid mid-path *wildcard never half-mutates the trie */
    const char *scan = pattern;
    while (*scan) {
        while (*scan == '/') scan++;
        if (!*scan) break;
        const char *end = strchr(scan, '/');
        size_t len = end ? (size_t)(end - scan) : strlen(scan);
        if (len >= ROUTER_VAL_CAP) return -1;
        if (scan[0] == ':') {
            if (len <= 1 || len >= ROUTER_NAME_CAP) return -1;
        } else if (scan[0] == '*') {
            if (len <= 1 || len >= ROUTER_NAME_CAP) return -1;
            const char *rest = scan + len;
            while (*rest == '/') rest++;
            if (*rest != '\\0') return -1; /* wildcard must be final segment */
        }
        scan += len;
    }

    TrieNode *cur = r->root;
    const char *p = pattern;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *end = strchr(p, '/');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        char tok[ROUTER_VAL_CAP];
        memcpy(tok, p, len);
        tok[len] = '\\0';

        if (tok[0] == ':') {
            if (!cur->param_kid) {
                cur->param_kid = node_new(NULL, tok + 1);
                if (!cur->param_kid) return -1;
            } else {
                free(cur->param_kid->param_name);
                cur->param_kid->param_name = strdup(tok + 1);
                if (!cur->param_kid->param_name) return -1;
            }
            cur = cur->param_kid;
        } else if (tok[0] == '*') {
            if (!cur->wildcard_kid) {
                cur->wildcard_kid = node_new(NULL, tok + 1);
                if (!cur->wildcard_kid) return -1;
            } else {
                free(cur->wildcard_kid->param_name);
                cur->wildcard_kid->param_name = strdup(tok + 1);
                if (!cur->wildcard_kid->param_name) return -1;
            }
            cur = cur->wildcard_kid;
        } else {
            TrieNode *found = NULL;
            for (size_t i = 0; i < cur->static_count; i++) {
                if (strcmp(cur->static_kids[i]->segment, tok) == 0) {
                    found = cur->static_kids[i];
                    break;
                }
            }
            if (!found) {
                if (cur->static_count == cur->static_cap) {
                    size_t nc = cur->static_cap ? cur->static_cap * 2u : 4u;
                    TrieNode **arr = (TrieNode **)realloc(cur->static_kids, nc * sizeof(TrieNode *));
                    if (!arr) return -1;
                    cur->static_kids = arr;
                    cur->static_cap  = nc;
                }
                found = node_new(tok, NULL);
                if (!found) return -1;
                cur->static_kids[cur->static_count++] = found;
            }
            cur = found;
        }
        p += len;
    }

    for (size_t i = 0; i < cur->handler_count; i++) {
        if (strcmp(cur->handlers[i].method, method) == 0) {
            cur->handlers[i].handler_id = handler_id;
            return 0;
        }
    }
    if (cur->handler_count >= ROUTER_MAX_METHODS) return -1;
    snprintf(cur->handlers[cur->handler_count].method,
             sizeof(cur->handlers[cur->handler_count].method), "%s", method);
    cur->handlers[cur->handler_count].handler_id = handler_id;
    cur->handler_count++;
    return 0;
}
"""

_MATCH_C_REFERENCE = """#include "router.h"
#include <stdio.h>
#include <string.h>

#define MAX_URL_SEGS 32

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int pct_decode(const char *src, size_t len, char *dst, size_t cap) {
    size_t out = 0;
    for (size_t i = 0; i < len; i++) {
        if (out + 1 >= cap) return -1;
        if (src[i] == '%') {
            if (i + 2 >= len) return -1;
            int hi = hex_val(src[i + 1]);
            int lo = hex_val(src[i + 2]);
            if (hi < 0 || lo < 0) return -1;
            int byte = (hi << 4) | lo;
            if (byte == 0) return -1; /* forbid %00 NUL injection */
            dst[out++] = (char)byte;
            i += 2;
        } else {
            dst[out++] = src[i];
        }
    }
    dst[out] = '\\0';
    return 0;
}

static void copy_str(char *dst, size_t cap, const char *src) {
    if (!cap) return;
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\\0';
}

static int find_method_handler(const TrieNode *n, const char *method) {
    for (size_t i = 0; i < n->handler_count; i++) {
        if (strcmp(n->handlers[i].method, method) == 0) {
            return n->handlers[i].handler_id;
        }
    }
    return -1;
}

static int dfs_match(const TrieNode *node, const char *method,
                     char segs[][ROUTER_VAL_CAP], size_t n_segs, size_t idx,
                     RouteMatch *out) {
    if (idx == n_segs) {
        int hid = find_method_handler(node, method);
        if (hid > 0) {
            out->handler_id = hid;
            return 0;
        }
        /* Zero-segment catch-all wildcard (e.g. /files matching /files/ + star-path) */
        if (node->wildcard_kid) {
            int whid = find_method_handler(node->wildcard_kid, method);
            if (whid > 0 && out->param_count < ROUTER_MAX_PARAMS) {
                RouteParam *rp = &out->params[out->param_count++];
                copy_str(rp->name, sizeof(rp->name), node->wildcard_kid->param_name);
                rp->value[0] = '\\0';
                out->handler_id = whid;
                return 0;
            }
        }
        return -1;
    }

    /* 1. Exact static segment match */
    for (size_t i = 0; i < node->static_count; i++) {
        if (strcmp(node->static_kids[i]->segment, segs[idx]) == 0) {
            if (dfs_match(node->static_kids[i], method, segs, n_segs, idx + 1, out) == 0) {
                return 0;
            }
            break;
        }
    }

    /* 2. Named :param match with backtracking */
    if (node->param_kid && out->param_count < ROUTER_MAX_PARAMS) {
        size_t slot = out->param_count++;
        copy_str(out->params[slot].name, sizeof(out->params[slot].name), node->param_kid->param_name);
        copy_str(out->params[slot].value, sizeof(out->params[slot].value), segs[idx]);
        if (dfs_match(node->param_kid, method, segs, n_segs, idx + 1, out) == 0) {
            return 0;
        }
        out->param_count = slot;
    }

    /* 3. Catch-all *wildcard match */
    if (node->wildcard_kid && out->param_count < ROUTER_MAX_PARAMS) {
        int whid = find_method_handler(node->wildcard_kid, method);
        if (whid > 0) {
            char joined[ROUTER_VAL_CAP];
            size_t pos = 0;
            for (size_t k = idx; k < n_segs; k++) {
                size_t sl = strlen(segs[k]);
                size_t need = sl + (k > idx ? 1u : 0u);
                if (pos + need >= sizeof(joined)) return -1;
                if (k > idx) joined[pos++] = '/';
                memcpy(joined + pos, segs[k], sl);
                pos += sl;
            }
            joined[pos] = '\\0';
            RouteParam *rp = &out->params[out->param_count++];
            copy_str(rp->name, sizeof(rp->name), node->wildcard_kid->param_name);
            copy_str(rp->value, sizeof(rp->value), joined);
            out->handler_id = whid;
            return 0;
        }
    }

    return -1;
}

int router_match(const Router *r, const char *method, const char *raw_url, RouteMatch *out) {
    if (!r || !r->root || !method || !raw_url || raw_url[0] != '/' || !out) return -1;
    memset(out, 0, sizeof(*out));

    size_t path_len = strcspn(raw_url, "?#");
    char segs[MAX_URL_SEGS][ROUTER_VAL_CAP];
    size_t n_segs = 0;

    size_t i = 0;
    while (i < path_len) {
        while (i < path_len && raw_url[i] == '/') i++;
        if (i >= path_len) break;
        size_t start = i;
        while (i < path_len && raw_url[i] != '/') i++;
        if (n_segs >= MAX_URL_SEGS) return -1;
        if (pct_decode(raw_url + start, i - start, segs[n_segs], ROUTER_VAL_CAP) != 0) {
            return -1;
        }
        n_segs++;
    }

    return dfs_match(r->root, method, segs, n_segs, 0, out);
}
"""

_ROUTER_PUB_TEST = """#include "router.h"
#include <stdio.h>
#include <string.h>

static int test_1_static_and_multi_method(void) {
    Router *r = router_create();
    router_add(r, "GET", "/users", 10);
    router_add(r, "POST", "/users", 20);
    RouteMatch m1, m2;
    int ok = (router_match(r, "GET", "/users", &m1) == 0 && m1.handler_id == 10 &&
              router_match(r, "POST", "/users", &m2) == 0 && m2.handler_id == 20 &&
              router_match(r, "DELETE", "/users", &m2) == -1);
    router_free(r);
    return ok;
}

static int test_2_precedence_and_backtracking(void) {
    Router *r = router_create();
    router_add(r, "GET", "/items/new", 1);
    router_add(r, "GET", "/items/:id/edit", 2);
    RouteMatch m_static, m_bt;
    int ok1 = (router_match(r, "GET", "/items/new", &m_static) == 0 && m_static.handler_id == 1);
    int ok2 = (router_match(r, "GET", "/items/new/edit", &m_bt) == 0 &&
               m_bt.handler_id == 2 && m_bt.param_count == 1 &&
               strcmp(m_bt.params[0].name, "id") == 0 &&
               strcmp(m_bt.params[0].value, "new") == 0);
    router_free(r);
    return ok1 && ok2;
}

static int test_3_query_strip_and_percent_decode(void) {
    Router *r = router_create();
    router_add(r, "GET", "/users/:name", 7);
    RouteMatch m;
    int ok = (router_match(r, "GET", "/users/Ada%20Lovelace?tab=bio#top", &m) == 0 &&
              m.handler_id == 7 && m.param_count == 1 &&
              strcmp(m.params[0].value, "Ada Lovelace") == 0);
    router_free(r);
    return ok;
}

static int test_4_wildcard_tail_and_mid_reject(void) {
    Router *r = router_create();
    int bad = router_add(r, "GET", "/files/*path/extra", 99);
    router_add(r, "GET", "/files/*path", 33);
    RouteMatch m1, m2;
    int ok = (bad == -1 &&
              router_match(r, "GET", "/files/docs/2026/a%20b.pdf?dl=1", &m1) == 0 &&
              m1.handler_id == 33 && strcmp(m1.params[0].value, "docs/2026/a b.pdf") == 0 &&
              router_match(r, "GET", "/files", &m2) == 0 &&
              m2.handler_id == 33 && strcmp(m2.params[0].value, "") == 0);
    router_free(r);
    return ok;
}

static int test_5_malformed_percent_and_nul_rejected(void) {
    Router *r = router_create();
    router_add(r, "GET", "/p/:x", 5);
    RouteMatch m;
    int r1 = router_match(r, "GET", "/p/abc%2", &m);
    int r2 = router_match(r, "GET", "/p/abc%00def", &m);
    int r3 = router_match(r, "GET", "/p/%GG", &m);
    router_free(r);
    return (r1 == -1 && r2 == -1 && r3 == -1);
}

int main(void) {
    struct { const char *name; int (*fn)(void); } tests[] = {
        {"static_and_multi_method", test_1_static_and_multi_method},
        {"precedence_and_backtracking", test_2_precedence_and_backtracking},
        {"query_strip_percent_decode", test_3_query_strip_and_percent_decode},
        {"wildcard_tail_and_mid_reject", test_4_wildcard_tail_and_mid_reject},
        {"malformed_percent_and_nul", test_5_malformed_percent_and_nul_rejected},
    };
    int passed = 0, total = (int)(sizeof(tests) / sizeof(tests[0]));
    for (int i = 0; i < total; i++) {
        if (tests[i].fn()) passed++;
        else printf("FAIL %s: failed\\n", tests[i].name);
    }
    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""

_ROUTER_HID_TEST = """#include "router.h"
#include <stdio.h>
#include <string.h>

static int h1_root_route_and_query(void) {
    Router *r = router_create();
    router_add(r, "GET", "/", 101);
    RouteMatch m;
    int ok = (router_match(r, "GET", "/?health=1", &m) == 0 && m.handler_id == 101 && m.param_count == 0);
    router_free(r);
    return ok;
}

static int h2_encoded_slash_inside_single_param(void) {
    Router *r = router_create();
    router_add(r, "GET", "/repos/:slug/info", 42);
    RouteMatch m;
    int ok = (router_match(r, "GET", "/repos/org%2Fproj/info", &m) == 0 &&
              m.handler_id == 42 && strcmp(m.params[0].value, "org/proj") == 0);
    router_free(r);
    return ok;
}

static int h3_three_tier_backtrack_to_wildcard(void) {
    Router *r = router_create();
    router_add(r, "GET", "/api/v1/users", 1);
    router_add(r, "GET", "/api/:ver/posts", 2);
    router_add(r, "GET", "/api/*fallback", 3);
    RouteMatch m;
    /* /api/v1/metrics fails static v1->users, fails :ver->posts, backtracks to *fallback = "v1/metrics"! */
    int ok = (router_match(r, "GET", "/api/v1/metrics", &m) == 0 &&
              m.handler_id == 3 && m.param_count == 1 &&
              strcmp(m.params[0].name, "fallback") == 0 &&
              strcmp(m.params[0].value, "v1/metrics") == 0);
    router_free(r);
    return ok;
}

static int h4_method_mismatch_triggers_backtrack(void) {
    Router *r = router_create();
    router_add(r, "POST", "/job/run", 10);
    router_add(r, "POST", "/docs/special", 11);
    router_add(r, "GET", "/docs/:slug", 12);
    RouteMatch m;
    /* GET /docs/special has only POST on static 'special', so GET must backtrack to :slug! */
    int ok = (router_match(r, "GET", "/docs/special", &m) == 0 &&
              m.handler_id == 12 && m.param_count == 1 &&
              strcmp(m.params[0].value, "special") == 0);
    router_free(r);
    return ok;
}

static int h5_multiple_params_chain(void) {
    Router *r = router_create();
    router_add(r, "PUT", "/orgs/:org/teams/:team/members/:uid", 77);
    RouteMatch m;
    int ok = (router_match(r, "PUT", "/orgs/acme/teams/core/members/u99", &m) == 0 &&
              m.handler_id == 77 && m.param_count == 3 &&
              strcmp(m.params[0].value, "acme") == 0 &&
              strcmp(m.params[1].value, "core") == 0 &&
              strcmp(m.params[2].value, "u99") == 0);
    router_free(r);
    return ok;
}

static int h6_multiple_slashes_normalization(void) {
    Router *r = router_create();
    router_add(r, "GET", "/a/b/c/", 55);
    RouteMatch m;
    int ok = (router_match(r, "GET", "///a//b///c", &m) == 0 && m.handler_id == 55);
    router_free(r);
    return ok;
}

static int h7_invalid_inputs_rejected(void) {
    Router *r = router_create();
    int b1 = router_add(r, "GET", "no_leading_slash", 1);
    int b2 = router_add(r, "GET", "/:", 1);
    int b3 = router_add(r, "GET", "/*", 1);
    int b4 = router_add(r, "GET", "/ok", 0);
    RouteMatch m;
    int b5 = router_match(r, "GET", "relative/url", &m);
    router_free(r);
    return (b1 == -1 && b2 == -1 && b3 == -1 && b4 == -1 && b5 == -1);
}

static int h8_Trailing_percent_at_end_of_url(void) {
    Router *r = router_create();
    router_add(r, "GET", "/x/:v", 9);
    RouteMatch m;
    int rc = router_match(r, "GET", "/x/100%", &m);
    router_free(r);
    return (rc == -1);
}

static int h9_overwrite_same_method_route(void) {
    Router *r = router_create();
    router_add(r, "GET", "/ping", 1);
    router_add(r, "GET", "/ping", 2);
    RouteMatch m;
    int ok = (router_match(r, "GET", "/ping", &m) == 0 && m.handler_id == 2);
    router_free(r);
    return ok;
}

static int h10_deep_param_wildcard_asan_cleanup(void) {
    Router *r = router_create();
    for (int i = 1; i <= 6; i++) {
        char mth[16];
        snprintf(mth, sizeof(mth), "M%d", i);
        router_add(r, mth, "/a/:p1/b/:p2/c/*rest", i * 10);
    }
    RouteMatch m;
    int ok = (router_match(r, "M4", "/a/x1/b/x2/c/d/e/f", &m) == 0 &&
              m.handler_id == 40 && m.param_count == 3 &&
              strcmp(m.params[2].value, "d/e/f") == 0);
    router_free(r);
    return ok;
}

int main(void) {
    struct { const char *name; int (*fn)(void); } tests[] = {
        {"h1_root_query", h1_root_route_and_query},
        {"h2_encoded_slash_param", h2_encoded_slash_inside_single_param},
        {"h3_three_tier_backtrack", h3_three_tier_backtrack_to_wildcard},
        {"h4_method_mismatch_backtrack", h4_method_mismatch_triggers_backtrack},
        {"h5_multi_params", h5_multiple_params_chain},
        {"h6_slash_norm", h6_multiple_slashes_normalization},
        {"h7_invalid_inputs", h7_invalid_inputs_rejected},
        {"h8_trailing_pct", h8_Trailing_percent_at_end_of_url},
        {"h9_overwrite_same_method", h9_overwrite_same_method_route},
        {"h10_deep_asan_cleanup", h10_deep_param_wildcard_asan_cleanup},
    };
    int passed = 0, total = (int)(sizeof(tests) / sizeof(tests[0]));
    for (int i = 0; i < total; i++) {
        if (tests[i].fn()) passed++;
        else printf("FAIL %s: failed\\n", tests[i].name);
    }
    printf("PASS %d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


# ==============================================================================
# 4. multi_py_build_dag (Domain 6: multi_file, Python, 2 files)
# ==============================================================================

_BUILD_DAG_PROMPT = """Fix the coupled diamond-cycle-detection, command-signature invalidation, early-cutoff (`restat`), diamond double-execution, and upstream-failure-propagation bugs across `graph.py` and `scheduler.py`.

Contract (`BuildGraph` in `graph.py` + `BuildScheduler` in `scheduler.py`):
- `BuildGraph`:
  - `add_source(name: str, digest: str) -> None`: registers or updates a leaf source artifact with content digest `digest`.
  - `add_target(name: str, deps: Sequence[str], command_sig: str, fn: Callable[[dict[str, str]], str]) -> None`: registers or updates a derived target whose build action `fn(dep_digests) -> new_output_digest` takes a dict `{dep_name: current_digest}` for its direct `deps` and returns the target's new content digest (or raises an exception on build failure).
  - `topological_order() -> list[str]`: validates that every referenced dependency exists (`KeyError` if missing) and that the graph has no directed cycles (`CycleError(ValueError)` on a genuine cycle `u -> ... -> u`, while **accepting valid diamond DAGs** `A -> B, A -> C, B -> D, C -> D`!), returning a deterministic topological ordering of **derived targets** (lexicographically smallest via Kahn min-heap when multiple targets are ready).
- `BuildScheduler(graph: BuildGraph)`:
  - Persists build cache across incremental `.run() -> BuildReport` invocations: for each previously built target `t`, remembers `(last_command_sig, last_dep_digests_dict, last_output_digest)`.
  - During `scheduler.run() -> BuildReport` (`BuildReport(executed: list[str], skipped_clean: list[str], failed: list[str], blocked_upstream: list[str], digests: dict[str, str])`):
    - Iterate targets in `graph.topological_order()`, visiting **each target at most once** per `run()` (zero duplicate execution on diamond merges!).
    - **Upstream failure propagation:** If *any* direct dependency `d` of target `t` failed or was itself `blocked_upstream` in this `run()`, DO NOT execute `t`; append `t` to `blocked_upstream` (and do NOT update `t`'s cached state).
    - **Incremental cleanliness & Early-Cutoff (`restat`):** If `t` was previously built AND `t.command_sig == cached.command_sig` AND for every direct `d in t.deps`, `current_digest[d] == cached.dep_digests[d]`, then `t` is clean (`skipped_clean.append(t)`, reuse `cached.output_digest`) WITHOUT running `t.fn`! Notice that if upstream `B` rebuilt because `A` changed, **but `B.fn` produced the exact same `output_digest` as `B`'s cached build**, then `D` (depending only on `B` with unchanged `D.command_sig`) sees `current_digest['B'] == cached.dep_digests['B']` and is **skipped clean via early-cutoff**!
    - Otherwise execute `out_digest = t.fn({d: current_digest[d] for d in t.deps})`:
      - On success: record `t` in `executed`, update cache for `t`, and set `current_digest[t] = out_digest`.
      - On any `Exception`: record `t` in `failed` (do NOT crash `run()`; continue independent unaffected sibling branches in topological order, while blocking downstream dependents of `t`!). Also invalidate/clear `t`'s cache entry if a rebuild of `t` fails so a subsequent `run()` retries `t`!
"""

_GRAPH_PY_STARTER = """\"\"\"Build dependency graph (starter with diamond false-cycle & topo bugs).\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Set


class CycleError(ValueError):
    pass


@dataclass
class TargetNode:
    name: str
    deps: List[str]
    command_sig: str
    fn: Callable[[Dict[str, str]], str]


class BuildGraph:
    def __init__(self) -> None:
        self.sources: Dict[str, str] = {}
        self.targets: Dict[str, TargetNode] = {}

    def add_source(self, name: str, digest: str) -> None:
        self.sources[name] = digest

    def add_target(
        self,
        name: str,
        deps: Sequence[str],
        command_sig: str,
        fn: Callable[[Dict[str, str]], str],
    ) -> None:
        self.targets[name] = TargetNode(name=name, deps=list(deps), command_sig=command_sig, fn=fn)

    def topological_order(self) -> List[str]:
        for t in self.targets.values():
            for d in t.deps:
                if d not in self.sources and d not in self.targets:
                    raise KeyError(f"missing dep {d!r}")

        # BUG: treats any already-visited node as a cycle (falsely rejects valid diamond DAGs!)
        visited: Set[str] = set()
        order: List[str] = []

        def dfs(u: str) -> None:
            if u in visited:
                raise CycleError(f"cycle at {u}")
            visited.add(u)
            for d in self.targets[u].deps:
                if d in self.targets:
                    dfs(d)
            order.append(u)

        for name in sorted(self.targets):
            if name not in visited:
                dfs(name)
        return order
"""

_SCHEDULER_PY_STARTER = """\"\"\"Incremental build scheduler (starter with early-cutoff, cmd_sig & failure bugs).\"\"\"

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from graph import BuildGraph


@dataclass
class BuildReport:
    executed: List[str] = field(default_factory=list)
    skipped_clean: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    blocked_upstream: List[str] = field(default_factory=list)
    digests: Dict[str, str] = field(default_factory=dict)


class BuildScheduler:
    def __init__(self, graph: BuildGraph) -> None:
        self.graph = graph
        self._last_dep_digests: Dict[str, Dict[str, str]] = {}
        self._last_out_digest: Dict[str, str] = {}

    def run(self) -> BuildReport:
        order = self.graph.topological_order()
        rep = BuildReport(digests=dict(self.graph.sources))
        rebuilt_this_run = set()

        for name in order:
            node = self.graph.targets[name]
            dep_map = {d: rep.digests.get(d, "") for d in node.deps}
            # BUG 1: ignores node.command_sig changes!
            # BUG 2: forces downstream rebuild whenever d in rebuilt_this_run (breaks early-cutoff!)
            # BUG 3: does not block downstream when upstream dep failed!
            if (
                name in self._last_out_digest
                and self._last_dep_digests.get(name) == dep_map
                and not any(d in rebuilt_this_run for d in node.deps)
            ):
                rep.skipped_clean.append(name)
                rep.digests[name] = self._last_out_digest[name]
                continue

            try:
                out = node.fn(dep_map)
                rep.executed.append(name)
                rep.digests[name] = out
                self._last_dep_digests[name] = dep_map
                self._last_out_digest[name] = out
                rebuilt_this_run.add(name)
            except Exception:
                rep.failed.append(name)
        return rep
"""

_GRAPH_PY_REFERENCE = """\"\"\"Verified dependency DAG with Kahn min-heap ordering and cycle detection.\"\"\"

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Callable, Dict, List, Sequence, Set


class CycleError(ValueError):
    pass


@dataclass
class TargetNode:
    name: str
    deps: List[str]
    command_sig: str
    fn: Callable[[Dict[str, str]], str]


class BuildGraph:
    def __init__(self) -> None:
        self.sources: Dict[str, str] = {}
        self.targets: Dict[str, TargetNode] = {}

    def add_source(self, name: str, digest: str) -> None:
        if name in self.targets:
            del self.targets[name]
        self.sources[name] = digest

    def add_target(
        self,
        name: str,
        deps: Sequence[str],
        command_sig: str,
        fn: Callable[[Dict[str, str]], str],
    ) -> None:
        if name in self.sources:
            del self.sources[name]
        # Preserve dependency list while deduplicating for graph edges
        self.targets[name] = TargetNode(
            name=name, deps=list(dict.fromkeys(deps)), command_sig=command_sig, fn=fn
        )

    def topological_order(self) -> List[str]:
        indeg: Dict[str, int] = {name: 0 for name in self.targets}
        dependents: Dict[str, Set[str]] = {name: set() for name in self.targets}

        for name, node in self.targets.items():
            for d in node.deps:
                if d not in self.sources and d not in self.targets:
                    raise KeyError(f"unknown dependency {d!r} required by {name!r}")
                if d in self.targets:
                    if name not in dependents[d]:
                        dependents[d].add(name)
                        indeg[name] += 1

        heap: List[str] = [name for name, deg in indeg.items() if deg == 0]
        heapq.heapify(heap)
        order: List[str] = []
        while heap:
            u = heapq.heappop(heap)
            order.append(u)
            for v in dependents[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, v)

        if len(order) != len(self.targets):
            raise CycleError("dependency cycle detected in build graph")
        return order
"""

_SCHEDULER_PY_REFERENCE = """\"\"\"Incremental content-addressed build scheduler with early-cutoff & fault isolation.\"\"\"

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from graph import BuildGraph


@dataclass
class BuildReport:
    executed: List[str] = field(default_factory=list)
    skipped_clean: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    blocked_upstream: List[str] = field(default_factory=list)
    digests: Dict[str, str] = field(default_factory=dict)


@dataclass
class _CacheRecord:
    command_sig: str
    dep_digests: Dict[str, str]
    output_digest: str


class BuildScheduler:
    def __init__(self, graph: BuildGraph) -> None:
        self.graph = graph
        self._cache: Dict[str, _CacheRecord] = {}

    def run(self) -> BuildReport:
        order = self.graph.topological_order()
        rep = BuildReport(digests=dict(self.graph.sources))
        bad: Set[str] = set()

        for name in order:
            node = self.graph.targets[name]
            if any(d in bad for d in node.deps):
                rep.blocked_upstream.append(name)
                bad.add(name)
                continue

            dep_map = {d: rep.digests[d] for d in node.deps}
            cached = self._cache.get(name)
            if (
                cached is not None
                and cached.command_sig == node.command_sig
                and cached.dep_digests == dep_map
            ):
                rep.skipped_clean.append(name)
                rep.digests[name] = cached.output_digest
                continue

            try:
                out_digest = node.fn(dict(dep_map))
            except Exception:
                self._cache.pop(name, None)
                rep.failed.append(name)
                bad.add(name)
                continue

            rep.executed.append(name)
            rep.digests[name] = out_digest
            self._cache[name] = _CacheRecord(
                command_sig=node.command_sig,
                dep_digests=dep_map,
                output_digest=out_digest,
            )

        return rep
"""

_BUILD_DAG_PUB_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from graph import BuildGraph, CycleError
from scheduler import BuildScheduler


def t1_linear_build_and_clean_noop():
    g = BuildGraph()
    g.add_source("a.c", "sha_a1")
    g.add_target("a.o", ["a.c"], "cc -c", lambda d: "obj:" + d["a.c"])
    s = BuildScheduler(g)
    r1 = s.run()
    assert r1.executed == ["a.o"] and r1.digests["a.o"] == "obj:sha_a1"
    r2 = s.run()
    assert r2.executed == [] and r2.skipped_clean == ["a.o"]


def t2_diamond_dag_single_execution():
    g = BuildGraph()
    g.add_source("hdr.h", "h1")
    calls = []
    g.add_target("b.o", ["hdr.h"], "cc b", lambda d: (calls.append("b"), "B:" + d["hdr.h"])[1])
    g.add_target("c.o", ["hdr.h"], "cc c", lambda d: (calls.append("c"), "C:" + d["hdr.h"])[1])
    g.add_target("app", ["b.o", "c.o"], "ld", lambda d: (calls.append("app"), d["b.o"] + "+" + d["c.o"])[1])
    s = BuildScheduler(g)
    r = s.run()
    assert r.executed == ["b.o", "c.o", "app"] and calls == ["b", "c", "app"]


def t3_early_cutoff_restat_skips_downstream():
    g = BuildGraph()
    g.add_source("src.c", "v1_comment_a")
    # Compiler strips comments -> produces identical object hash "OBJ_SAME"!
    g.add_target("lib.o", ["src.c"], "cc -O2", lambda _d: "OBJ_SAME")
    g.add_target("bin", ["lib.o"], "ld bin", lambda d: "BIN:" + d["lib.o"])
    s = BuildScheduler(g)
    assert s.run().executed == ["lib.o", "bin"]

    g.add_source("src.c", "v2_comment_b")
    r2 = s.run()
    assert r2.executed == ["lib.o"] and r2.skipped_clean == ["bin"]


def t4_command_signature_change_invalidates():
    g = BuildGraph()
    g.add_source("x.c", "h1")
    g.add_target("x.o", ["x.c"], "cc -O0", lambda d: "O0:" + d["x.c"])
    s = BuildScheduler(g)
    assert s.run().executed == ["x.o"]

    g.add_target("x.o", ["x.c"], "cc -O3", lambda d: "O3:" + d["x.c"])
    r2 = s.run()
    assert r2.executed == ["x.o"] and r2.digests["x.o"] == "O3:h1"


def t5_upstream_failure_blocks_dependents_but_runs_siblings():
    g = BuildGraph()
    g.add_source("s", "1")
    ran_down = []
    g.add_target("bad", ["s"], "cmd1", lambda _d: (_ for _ in ()).throw(RuntimeError("boom")))
    g.add_target("down", ["bad"], "cmd2", lambda _d: (ran_down.append(1), "never")[1])
    g.add_target("good_sib", ["s"], "cmd3", lambda d: "OK:" + d["s"])
    s = BuildScheduler(g)
    r = s.run()
    assert r.failed == ["bad"] and r.blocked_upstream == ["down"] and ran_down == []
    assert r.executed == ["good_sib"] and r.digests["good_sib"] == "OK:1"


def t6_true_cycle_and_missing_dep_detected():
    g = BuildGraph()
    g.add_target("a", ["b"], "c1", lambda _d: "1")
    g.add_target("b", ["a"], "c2", lambda _d: "2")
    try:
        g.topological_order()
        raise AssertionError("expected CycleError")
    except CycleError:
        pass


TESTS = [
    ("linear_and_clean_noop", t1_linear_build_and_clean_noop),
    ("diamond_single_exec", t2_diamond_dag_single_execution),
    ("early_cutoff_restat", t3_early_cutoff_restat_skips_downstream),
    ("command_sig_invalidation", t4_command_signature_change_invalidates),
    ("failure_blocks_downstream", t5_upstream_failure_blocks_dependents_but_runs_siblings),
    ("true_cycle_detected", t6_true_cycle_and_missing_dep_detected),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_BUILD_DAG_HID_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from graph import BuildGraph, CycleError
from scheduler import BuildScheduler


def h1_missing_dependency_raises_key_error():
    g = BuildGraph()
    g.add_target("app", ["ghost.o"], "ld", lambda _d: "x")
    try:
        g.topological_order()
        raise AssertionError("expected KeyError")
    except KeyError:
        pass


def h2_self_loop_raises_cycle_error():
    g = BuildGraph()
    g.add_target("self", ["self"], "cmd", lambda _d: "x")
    try:
        g.topological_order()
        raise AssertionError("expected CycleError")
    except CycleError:
        pass


def h3_failed_rebuild_invalidates_old_cache_for_retry():
    g = BuildGraph()
    g.add_source("in", "v1")
    should_fail = {"flag": False}

    def builder(d):
        if should_fail["flag"]:
            raise RuntimeError("transient tool error")
        return "OUT:" + d["in"]

    g.add_target("t", ["in"], "cmd", builder)
    s = BuildScheduler(g)
    assert s.run().executed == ["t"]

    # Now input changes to v2 and build fails; then input reverts to v1 -> MUST rebuild, not falsely skip!
    g.add_source("in", "v2")
    should_fail["flag"] = True
    assert s.run().failed == ["t"]

    g.add_source("in", "v1")
    should_fail["flag"] = False
    r3 = s.run()
    assert r3.executed == ["t"] and r3.digests["t"] == "OUT:v1"


def h4_multi_hop_blocked_chain():
    g = BuildGraph()
    g.add_source("s", "0")
    g.add_target("t1", ["s"], "c", lambda _d: (_ for _ in ()).throw(ValueError("bad")))
    g.add_target("t2", ["t1"], "c", lambda _d: "2")
    g.add_target("t3", ["t2"], "c", lambda _d: "3")
    r = BuildScheduler(g).run()
    assert r.failed == ["t1"] and r.blocked_upstream == ["t2", "t3"]


def h5_diamond_one_arm_fails_blocks_join():
    g = BuildGraph()
    g.add_source("s", "1")
    g.add_target("ok_arm", ["s"], "c", lambda _d: "ok")
    g.add_target("bad_arm", ["s"], "c", lambda _d: (_ for _ in ()).throw(RuntimeError("x")))
    g.add_target("join", ["ok_arm", "bad_arm"], "c", lambda _d: "joined")
    r = BuildScheduler(g).run()
    assert r.executed == ["ok_arm"] and r.failed == ["bad_arm"] and r.blocked_upstream == ["join"]


def h6_diamond_one_arm_changes_triggers_join():
    g = BuildGraph()
    g.add_source("s1", "a")
    g.add_source("s2", "b")
    g.add_target("l", ["s1"], "c", lambda d: "L:" + d["s1"])
    g.add_target("r", ["s2"], "c", lambda d: "R:" + d["s2"])
    g.add_target("top", ["l", "r"], "c", lambda d: d["l"] + "|" + d["r"])
    s = BuildScheduler(g)
    s.run()
    g.add_source("s2", "b_new")
    rep = s.run()
    assert rep.skipped_clean == ["l"] and rep.executed == ["r", "top"]


def h7_lexicographical_topological_determinism():
    g = BuildGraph()
    for name in ["z_tgt", "a_tgt", "m_tgt"]:
        g.add_target(name, [], "c", lambda _d, n=name: n)
    assert g.topological_order() == ["a_tgt", "m_tgt", "z_tgt"]


def h8_zero_dep_target_command_update():
    g = BuildGraph()
    g.add_target("stamp", [], "ver=1", lambda _d: "v1")
    s = BuildScheduler(g)
    assert s.run().executed == ["stamp"]
    assert s.run().skipped_clean == ["stamp"]
    g.add_target("stamp", [], "ver=2", lambda _d: "v2")
    assert s.run().executed == ["stamp"]


def h9_duplicate_deps_in_target_spec():
    g = BuildGraph()
    g.add_source("s", "1")
    g.add_target("t", ["s", "s", "s"], "c", lambda d: d["s"])
    s = BuildScheduler(g)
    assert s.run().executed == ["t"]


def h10_wide_3layer_dag_early_cutoff():
    g = BuildGraph()
    g.add_source("root", "r0")
    for i in range(6):
        g.add_target(f"m{i}", ["root"], "c", lambda _d, idx=i: f"const_{idx}")
    g.add_target("final", [f"m{i}" for i in range(6)], "ld", lambda d: ",".join(sorted(d.values())))
    s = BuildScheduler(g)
    assert len(s.run().executed) == 7
    g.add_source("root", "r1")
    rep = s.run()
    assert len(rep.executed) == 6 and rep.skipped_clean == ["final"]


TESTS = [
    ("h1_missing_dep", h1_missing_dependency_raises_key_error),
    ("h2_self_loop", h2_self_loop_raises_cycle_error),
    ("h3_failed_invalidates_cache", h3_failed_rebuild_invalidates_old_cache_for_retry),
    ("h4_multihop_blocked", h4_multi_hop_blocked_chain),
    ("h5_diamond_arm_fail", h5_diamond_one_arm_fails_blocks_join),
    ("h6_diamond_arm_dirty", h6_diamond_one_arm_changes_triggers_join),
    ("h7_lex_topo", h7_lexicographical_topological_determinism),
    ("h8_zerodep_cmd_update", h8_zero_dep_target_command_update),
    ("h9_duplicate_deps", h9_duplicate_deps_in_target_spec),
    ("h10_wide_early_cutoff", h10_wide_3layer_dag_early_cutoff),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


def get_multifile_tasks() -> List[CodeTask]:
    """Return the 4 Domain 6 (`multi_file`) coupled multi-file repository tasks."""
    return [
        CodeTask(
            task_id="multi_c11_kv_wal",
            domain="multi_file",
            language="c11",
            is_canary=True,
            title="Write-Ahead-Logged C11 KV Store (Torn-Tail, Header CRC & Compaction)",
            prompt_spec=_KV_WAL_PROMPT,
            starter_files={
                "kv.h": _KV_H,
                "wal.c": _WAL_C_STARTER,
                "store.c": _STORE_C_STARTER,
            },
            reference_files={
                "kv.h": _KV_H,
                "wal.c": _WAL_C_REFERENCE,
                "store.c": _STORE_C_REFERENCE,
            },
            public_test_files={"test_public.c": _KV_WAL_PUB_TEST},
            hidden_test_files={"test_hidden.c": _KV_WAL_HID_TEST},
            public_test_count=5,
            hidden_test_count=10,
            c11_sources=("wal.c", "store.c"),
            reference_notes="Couples wal.c (header metadata in CRC32 + ftruncate/lseek on torn tail) with store.c (WAL_OP_DEL replay application + reopening s->wal onto renamed compacted WAL).",
        ),
        CodeTask(
            task_id="multi_py_mvcc_txn",
            domain="multi_file",
            language="python",
            is_canary=False,
            title="Snapshot-Isolation MVCC Store & First-Committer-Wins Lock Manager",
            prompt_spec=_MVCC_PROMPT,
            starter_files={
                "lock_mgr.py": _LOCK_MGR_STARTER,
                "mvcc.py": _MVCC_STARTER,
            },
            reference_files={
                "lock_mgr.py": _LOCK_MGR_REFERENCE,
                "mvcc.py": _MVCC_REFERENCE,
            },
            public_test_files={"test_public.py": _MVCC_PUB_TEST},
            hidden_test_files={"test_hidden.py": _MVCC_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Couples lock_mgr.py (last_commit_ts > start_ts FCW check + atomic lock release on conflict) with mvcc.py (read-your-own-writes, <= start_ts visibility, auto-abort on write conflict, and min-active-snapshot GC watermark).",
        ),
        CodeTask(
            task_id="multi_c11_http_router",
            domain="multi_file",
            language="c11",
            is_canary=False,
            title="Parameterized C11 HTTP Radix Router With Backtracking & ASan Safety",
            prompt_spec=_ROUTER_PROMPT,
            starter_files={
                "router.h": _ROUTER_H,
                "trie.c": _TRIE_C_STARTER,
                "match.c": _MATCH_C_STARTER,
            },
            reference_files={
                "router.h": _ROUTER_H,
                "trie.c": _TRIE_C_REFERENCE,
                "match.c": _MATCH_C_REFERENCE,
            },
            public_test_files={"test_public.c": _ROUTER_PUB_TEST},
            hidden_test_files={"test_hidden.c": _ROUTER_HID_TEST},
            public_test_count=5,
            hidden_test_count=10,
            c11_sources=("trie.c", "match.c"),
            reference_notes="Couples trie.c (per-method handlers, mid-path wildcard rejection, full recursive param/wildcard/string free for 0 LSan leaks) with match.c (DFS backtracking static > :param > *wildcard, query/fragment strip, and bounded non-NUL %HH decoding).",
        ),
        CodeTask(
            task_id="multi_py_build_dag",
            domain="multi_file",
            language="python",
            is_canary=False,
            title="Incremental Content-Hashed Build DAG & Early-Cutoff Scheduler",
            prompt_spec=_BUILD_DAG_PROMPT,
            starter_files={
                "graph.py": _GRAPH_PY_STARTER,
                "scheduler.py": _SCHEDULER_PY_STARTER,
            },
            reference_files={
                "graph.py": _GRAPH_PY_REFERENCE,
                "scheduler.py": _SCHEDULER_PY_REFERENCE,
            },
            public_test_files={"test_public.py": _BUILD_DAG_PUB_TEST},
            hidden_test_files={"test_hidden.py": _BUILD_DAG_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Couples graph.py (Kahn min-heap DAG ordering accepting valid diamonds while catching true cycles & missing deps) with scheduler.py (command_sig caching, restat early-cutoff, cache invalidation on failed rebuild, and upstream failure blocking).",
        ),
    ]


def build_multifile_tasks() -> Tuple[CodeTask, ...]:
    """Return tuple of the 4 Domain 6 multi-file repository tasks (for `tasks_all.py`)."""
    return tuple(get_multifile_tasks())
