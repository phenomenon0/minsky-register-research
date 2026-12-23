// D1 host snapshot experiment on a fixed hybrid llama.cpp context.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Tokens = std::vector<llama_token>;
using Bytes = std::vector<uint8_t>;
using Scores = std::vector<float>;
using Trace = std::vector<Scores>;
constexpr auto partial = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
constexpr int steps = 8;

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Fn>
double timed(llama_context *ctx, Fn fn) {
    llama_synchronize(ctx);
    const auto start = std::chrono::steady_clock::now();
    fn();
    llama_synchronize(ctx);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

Tokens repeated(const llama_vocab *vocab, const std::string &phrase, size_t size) {
    Tokens span(phrase.size() + 8);
    const int n = llama_tokenize(vocab, phrase.data(), phrase.size(), span.data(), span.size(), false, false);
    check(n > 0, "probe tokenization failed");
    Tokens result(size);
    for (size_t i = 0; i < size; ++i) result[i] = span[i % n];
    return result;
}

void feed(llama_context *ctx, Tokens &input) {
    for (size_t i = 0; i < input.size(); i += 512) {
        auto batch = llama_batch_get_one(input.data() + i, std::min<size_t>(512, input.size() - i));
        check(llama_decode(ctx, batch) == 0, "decode failed");
    }
    llama_synchronize(ctx);
}

Bytes snapshot(llama_context *ctx) {
    Bytes data(llama_state_seq_get_size_ext(ctx, 0, partial));
    check(!data.empty() && llama_state_seq_get_data_ext(ctx, data.data(), data.size(), 0, partial)
          == data.size(), "incomplete recurrent checkpoint");
    return data;
}

void restore(llama_context *ctx, const Bytes &data, int parent) {
    // The recurrent tail must be restored BEFORE the partial attention trim.
    check(llama_state_seq_set_data_ext(ctx, data.data(), data.size(), 0, partial) == data.size(),
          "incomplete recurrent restore");
    check(llama_memory_seq_rm(llama_get_memory(ctx), 0, parent + 1, -1), "attention trim failed");
}

struct Winner { int id; double margin; };

Winner winner(const Scores &scores) {
    float best = -std::numeric_limits<float>::infinity(), next = best;
    int id = -1;
    for (size_t i = 0; i < scores.size(); ++i) {
        const float x = scores[i];
        check(std::isfinite(x), "nonfinite logits");
        if (x > best) { next = best; best = x; id = i; }
        else if (x > next) next = x;
    }
    return {id, double(best) - double(next)};
}

double difference(const Scores &a, const Scores &b) {
    check(a.size() == b.size(), "vocabulary changed");
    double result = 0;
    for (size_t i = 0; i < a.size(); ++i) result = std::max(result, std::abs(double(a[i]) - b[i]));
    return result;
}

// Always forward the commit to generate fresh logits after a restore.
Trace continuation(llama_context *ctx, Tokens &commit, int vocab, const Trace *reference) {
    feed(ctx, commit);
    Trace trace;
    for (int i = 0; i < steps; ++i) {
        const float *logits = llama_get_logits_ith(ctx, -1);
        check(logits != nullptr, "missing logits");
        trace.emplace_back(logits, logits + vocab);
        if (i + 1 < steps) {
            Tokens one {winner(reference ? reference->at(i) : trace.back()).id};
            feed(ctx, one);
        }
    }
    winner(trace.back());
    return trace;
}

void probe(llama_context *ctx, const llama_vocab *vocab) {
    const int width = llama_vocab_n_tokens(vocab);
    check(width > 1, "empty vocabulary");
    auto mem = llama_get_memory(ctx);
    check(mem != nullptr, "missing state");
    auto pos = [&]() { return llama_memory_seq_pos_max(mem, 0); };
    auto size = [&]() { return llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE); };
    auto scratch = repeated(vocab, "Temporary inventory: a violet box with a silver cord.\n", 256);
    auto commit = repeated(vocab, "\nArchive record committed. The label on the accepted box reads ", 16);
    std::cout << std::setprecision(12);
    for (const int depth : {256, 2048}) {
        auto prefix = repeated(vocab, "Archive row: an amber box with a cotton cord.\n", depth);
        auto fresh = [&]() { llama_memory_clear(mem, false); feed(ctx, prefix); };
        fresh();
        const Trace reference = continuation(ctx, commit, width, nullptr);
        for (int rep = 0; rep < 4; ++rep) {
            const std::string order = rep % 2 ? "BA" : "AB";
            double push_ms = 0, pop_ms = 0, fresh_ms = 0;
            size_t bytes = 0, full = 0, advanced = 0;
            Trace restored, control;
            int parent = -1, scratch_end = -1, recovered = -1;
            for (char arm : order) {
                fresh();
                const int before = pos();
                check(before == depth - 1, "invalid parent position");
                Bytes saved;
                if (arm == 'A') {
                    parent = before;
                    full = size();
                    push_ms = timed(ctx, [&]() { saved = snapshot(ctx); });
                    bytes = saved.size();
                    check(full > bytes, "expected resident attention memory");
                }
                feed(ctx, scratch);
                check(pos() == before + int(scratch.size()), "invalid scratch position");
                if (arm == 'A') {
                    scratch_end = pos();
                    advanced = size();
                    check(advanced > full, "scratch did not extend attention");
                    pop_ms = timed(ctx, [&]() { restore(ctx, saved, parent); });
                    recovered = pos();
                    check(recovered == parent && size() == full, "scratch still resident");
                    check(snapshot(ctx) == saved, "recurrent bytes changed");
                    restored = continuation(ctx, commit, width, &reference);
                } else {
                    fresh_ms = timed(ctx, fresh);
                    check(pos() == before, "fresh re-prefill position changed");
                    control = continuation(ctx, commit, width, &reference);
                }
                check(pos() == before + int(commit.size()) + steps - 1, "commit position mismatch");
            }
            std::cout << "{\"depth\":" << depth << ",\"order\":\"" << order << "\",\"rep\":" << rep
                      << ",\"parent_pos\":" << parent << ",\"scratch_pos\":" << scratch_end
                      << ",\"restored_pos\":" << recovered << ",\"partial_bytes\":" << bytes
                      << ",\"full_bytes\":" << full << ",\"scratch_full_bytes\":" << advanced
                      << ",\"recurrent_bytes_equal\":true,\"push_ms\":" << push_ms
                      << ",\"restore_ms\":" << pop_ms << ",\"reprefill_ms\":" << fresh_ms
                      << ",\"vocabulary\":" << width << ",\"comparisons\":[";
            for (int i = 0; i < steps; ++i) {
                const Winner a = winner(restored[i]), b = winner(control[i]);
                std::cout << (i ? "," : "") << "{\"match\":" << (a.id == b.id ? "true" : "false")
                          << ",\"restore_margin\":" << a.margin << ",\"fresh_margin\":" << b.margin
                          << ",\"paired_max_abs\":" << difference(restored[i], control[i])
                          << ",\"fresh_max_abs\":" << difference(control[i], reference[i]) << "}";
            }
            std::cout << "]}" << std::endl;
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    int rc = 0;
    try {
        auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        check(gpu && std::string(ggml_backend_dev_description(gpu)).find("3090") != std::string::npos,
              "expected the local 3090");
        auto mp = llama_model_default_params();
        ggml_backend_dev_t devices[] = {gpu, nullptr};
        mp.devices = devices;
        mp.n_gpu_layers = 99;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.load_mtp = false;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        check(model && llama_model_is_hybrid(model.get()), "expected hybrid base");
        const bool adapted = std::string(argv[2]) != "-";
        auto adapter = adapted ? llama_adapter_lora_init(model.get(), argv[2]) : nullptr;
        check(!adapted || adapter, "adapter load failed");
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_seq_max = 1;
        cp.n_rs_seq = 0;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        check(ctx && llama_n_ctx(ctx.get()) == 4096 && llama_n_seq_max(ctx.get()) == 1,
              "unexpected context");
        if (adapted) {
            float scale = 1.0f;
            check(llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale) == 0, "adapter attach failed");
        }
        probe(ctx.get(), llama_model_get_vocab(model.get()));
    } catch (const std::exception &ex) {
        std::cerr << "rollback probe: " << ex.what() << std::endl;
        rc = 1;
    }
    llama_backend_free();
    return rc;
}
