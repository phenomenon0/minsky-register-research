// CPU-only ABI test doubles. This target never links to libllama or loads a model.
#include "llama.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct llama_model {};
struct llama_vocab {};
struct llama_adapter_lora {};
struct llama_memory_i {
    int recurrent = -1;
    int attention = -1;
    unsigned value = 0;
    bool restored = false;
};
struct llama_context {
    llama_memory_i mem;
    bool adapter = false;
};
struct ggml_backend_device {};

static std::string fault() {
    const char *mode = std::getenv("PROBE_FAULT");
    return mode ? mode : "";
}

void llama_backend_init() {}
void llama_backend_free() {}
ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type) {
    static ggml_backend_device dummy;
    return &dummy;
}
const char *ggml_backend_dev_description(ggml_backend_dev_t) { return "mock 3090"; }
llama_model_params llama_model_default_params() { return {}; }
llama_context_params llama_context_default_params() { return {}; }
llama_model *llama_model_load_from_file(const char *, llama_model_params p) {
    assert(p.n_gpu_layers == 99 && !p.load_mtp);
    return new llama_model;
}
void llama_model_free(llama_model *m) { delete m; }
bool llama_model_is_hybrid(const llama_model *) { return true; }
llama_adapter_lora *llama_adapter_lora_init(llama_model *, const char *) {
    static llama_adapter_lora adapter;
    return &adapter;
}
int32_t llama_set_adapters_lora(llama_context *c, llama_adapter_lora **a, size_t n, float *scale) {
    assert(n == 1 && a[0] && *scale == 1.0f);
    c->adapter = true;
    return fault() == "attach" ? -1 : 0;
}
llama_context *llama_init_from_model(llama_model *, llama_context_params p) {
    assert(p.n_ctx == 4096 && p.n_batch == 512 && p.n_ubatch == 512 && p.n_seq_max == 1 && !p.n_rs_seq);
    assert(p.type_k == GGML_TYPE_F16 && p.type_v == GGML_TYPE_F16);
    return new llama_context;
}
void llama_free(llama_context *ctx) { delete ctx; }
uint32_t llama_n_ctx(const llama_context *) { return 4096; }
uint32_t llama_n_seq_max(const llama_context *) { return 1; }
const llama_vocab *llama_model_get_vocab(const llama_model *) {
    static llama_vocab vocab;
    return &vocab;
}
int32_t llama_vocab_n_tokens(const llama_vocab *) { return 3; }
int32_t llama_tokenize(const llama_vocab *, const char *text, int32_t n, llama_token *out,
                       int32_t cap, bool, bool) {
    assert(cap >= n);
    std::copy_n(text, n, out);
    return n;
}
llama_memory_t llama_get_memory(const llama_context *c) { return const_cast<llama_memory_t>(&c->mem); }
void llama_memory_clear(llama_memory_t m, bool) { *m = {}; }
llama_pos llama_memory_seq_pos_max(llama_memory_t m, llama_seq_id) {
    return std::min(m->recurrent, m->attention);
}
void llama_synchronize(llama_context *) {}
llama_batch llama_batch_get_one(llama_token *tokens, int32_t n) {
    llama_batch batch{};
    batch.token = tokens;
    batch.n_tokens = n;
    return batch;
}
int32_t llama_decode(llama_context *ctx, llama_batch b) {
    auto &m = ctx->mem;
    assert(m.attention == m.recurrent);
    for (int i = 0; i < b.n_tokens; ++i) m.value = m.value * 31u + unsigned(b.token[i]);
    m.attention += b.n_tokens;
    m.recurrent += b.n_tokens;
    return 0;
}
float *llama_get_logits_ith(llama_context *ctx, int32_t i) {
    assert(i == -1);
    static float logits[3];
    logits[0] = -1.0f - float(ctx->mem.value % 5);
    logits[1] = ctx->adapter ? 1.0f : 0.0f;
    logits[2] = logits[1] + (fault() == "tie" ? 0.00001f : 1.0f);
    if (ctx->mem.restored) {
        if (fault() == "tie") logits[2] -= 0.00002f;
        if (fault() == "drift") logits[0] += 1.0f;
    }
    return logits;
}
size_t llama_state_seq_get_size_ext(llama_context *ctx, llama_seq_id, llama_state_seq_flags flags) {
    return sizeof(int) + sizeof(unsigned) + (flags ? 0 : ctx->mem.attention + 1);
}
size_t llama_state_seq_get_data_ext(llama_context *ctx, uint8_t *buf, size_t n,
                                    llama_seq_id id, llama_state_seq_flags flags) {
    assert(flags == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY && n == llama_state_seq_get_size_ext(ctx, id, flags));
    std::memcpy(buf, &ctx->mem.recurrent, sizeof(int));
    std::memcpy(buf + sizeof(int), &ctx->mem.value, sizeof(unsigned));
    return n;
}
size_t llama_state_seq_set_data_ext(llama_context *ctx, const uint8_t *buf, size_t n,
                                    llama_seq_id, llama_state_seq_flags flags) {
    assert(flags == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    std::memcpy(&ctx->mem.recurrent, buf, sizeof(int));
    std::memcpy(&ctx->mem.value, buf + sizeof(int), sizeof(unsigned));
    ctx->mem.restored = true;
    if (fault() == "corrupt") ctx->mem.value ^= 1;
    return fault() == "short" ? n - 1 : n;
}
bool llama_memory_seq_rm(llama_memory_t m, llama_seq_id id, llama_pos start, llama_pos end) {
    assert(id == 0 && end == -1 && m->restored && m->recurrent == start - 1);
    assert(m->attention == m->recurrent + 256);
    if (fault() != "skip_trim") m->attention = start - 1;
    return true;
}
