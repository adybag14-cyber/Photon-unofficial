#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <regex>
#include <string>
#include <vector>

#ifdef _WIN32
#define PB_API extern "C" __declspec(dllexport)
#else
#define PB_API extern "C"
#endif

namespace {

std::mutex g_log_mu;
std::string g_log_capture;
bool g_capture_active = false;
bool g_verbose_logs = false;

void pb_log_callback(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (!text) return;
    {
        std::lock_guard<std::mutex> lock(g_log_mu);
        if (g_capture_active) {
            g_log_capture += text;
        }
    }
    if (g_verbose_logs || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

double parse_cuda_kv_mib(const std::string & log_text) {
    // Matches llama.cpp log lines like:
    //   llama_kv_cache:      CUDA0 KV buffer size =   384.00 MiB
    //   llama_kv_cache_iswa: CUDA0 KV buffer size =   ... MiB
    // Sums all CUDA* KV buffer size lines (both global and SWA layers if separate).
    double total_mib = 0.0;
    std::regex re(R"(CUDA\d+\s+KV\s+buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB)", std::regex::icase);
    auto begin = std::sregex_iterator(log_text.begin(), log_text.end(), re);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        try {
            total_mib += std::stod((*it)[1].str());
        } catch (...) {
        }
    }
    return total_mib;
}

double parse_cpu_kv_mib(const std::string & log_text) {
    double total_mib = 0.0;
    std::regex re(R"(CPU\s+KV\s+buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB)", std::regex::icase);
    auto begin = std::sregex_iterator(log_text.begin(), log_text.end(), re);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        try {
            total_mib += std::stod((*it)[1].str());
        } catch (...) {
        }
    }
    return total_mib;
}

struct PBModel {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    int32_t n_embd = 0;
    int32_t n_embd_inp = 0;
    int32_t n_embd_out = 0;
    int32_t n_layer = 0;
    int32_t n_vocab = 0;
    int32_t n_head = 0;
    int32_t n_head_kv = 0;
    int32_t n_ctx_train = 0;
    std::string init_log;
};

struct PBContext {
    PBModel * parent = nullptr;
    llama_context * ctx = nullptr;
    int32_t n_ctx = 0;
    int32_t n_batch = 0;
    int32_t n_ubatch = 0;
    double cuda_kv_mib = 0.0;
    double cpu_kv_mib = 0.0;
    std::string init_log;
};

static inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return best_id;
}

} // namespace

PB_API void pb_init(const char * backend_dir, int verbose) {
    g_verbose_logs = (verbose != 0);
    llama_log_set(pb_log_callback, nullptr);
    if (backend_dir && backend_dir[0] != '\0') {
        ggml_backend_load_all_from_path(backend_dir);
    } else {
        ggml_backend_load_all();
    }
    llama_backend_init();
}

PB_API void pb_free() {
    llama_backend_free();
}

PB_API void pb_set_verbose(int verbose) {
    g_verbose_logs = (verbose != 0);
}

PB_API void * pb_load_model(const char * path_model, int32_t n_gpu_layers) {
    if (!path_model) return nullptr;
    {
        std::lock_guard<std::mutex> lock(g_log_mu);
        g_log_capture.clear();
        g_capture_active = true;
    }

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mtp = false;

    llama_model * model = llama_model_load_from_file(path_model, mparams);

    std::string captured;
    {
        std::lock_guard<std::mutex> lock(g_log_mu);
        g_capture_active = false;
        captured = g_log_capture;
    }

    if (!model) {
        std::fprintf(stderr, "[photon_bridge] Failed to load model: %s\n", path_model);
        return nullptr;
    }

    auto * h = new PBModel();
    h->model = model;
    h->vocab = llama_model_get_vocab(model);
    h->n_embd = llama_model_n_embd(model);
    h->n_embd_inp = llama_model_n_embd_inp(model);
    h->n_embd_out = llama_model_n_embd_out(model);
    h->n_layer = llama_model_n_layer(model);
    h->n_vocab = llama_vocab_n_tokens(h->vocab);
    h->n_head = llama_model_n_head(model);
    h->n_head_kv = llama_model_n_head_kv(model);
    h->n_ctx_train = llama_model_n_ctx_train(model);
    h->init_log = std::move(captured);
    return h;
}

PB_API void pb_free_model(void * model_handle) {
    auto * h = static_cast<PBModel *>(model_handle);
    if (!h) return;
    if (h->model) llama_model_free(h->model);
    delete h;
}

PB_API void pb_model_info(
    void * model_handle,
    int32_t * out_n_embd,
    int32_t * out_n_layer,
    int32_t * out_n_vocab,
    int32_t * out_n_head,
    int32_t * out_n_head_kv,
    int32_t * out_n_ctx_train
) {
    auto * h = static_cast<PBModel *>(model_handle);
    if (!h) return;
    if (out_n_embd) *out_n_embd = h->n_embd;
    if (out_n_layer) *out_n_layer = h->n_layer;
    if (out_n_vocab) *out_n_vocab = h->n_vocab;
    if (out_n_head) *out_n_head = h->n_head;
    if (out_n_head_kv) *out_n_head_kv = h->n_head_kv;
    if (out_n_ctx_train) *out_n_ctx_train = h->n_ctx_train;
}

PB_API void * pb_create_context(
    void * model_handle,
    uint32_t n_ctx,
    uint32_t n_batch,
    uint32_t n_ubatch,
    int32_t n_threads,
    int32_t flash_attn,
    int32_t kv_type_k,
    int32_t kv_type_v,
    int32_t swa_full
) {
    auto * m = static_cast<PBModel *>(model_handle);
    if (!m || !m->model) return nullptr;

    {
        std::lock_guard<std::mutex> lock(g_log_mu);
        g_log_capture.clear();
        g_capture_active = true;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_batch > 0 ? n_batch : 2048;
    cparams.n_ubatch = n_ubatch > 0 ? n_ubatch : 512;
    cparams.n_seq_max = 1;
    cparams.n_threads = n_threads > 0 ? n_threads : 8;
    cparams.n_threads_batch = n_threads > 0 ? n_threads : 8;
    cparams.flash_attn_type = (flash_attn > 0) ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                             : (flash_attn == 0 ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO);
    if (kv_type_k >= 0) cparams.type_k = static_cast<ggml_type>(kv_type_k);
    if (kv_type_v >= 0) cparams.type_v = static_cast<ggml_type>(kv_type_v);
    cparams.offload_kqv = true;
    cparams.op_offload = true;
    cparams.swa_full = (swa_full != 0);
    cparams.no_perf = false;

    llama_context * ctx = llama_init_from_model(m->model, cparams);

    std::string captured;
    {
        std::lock_guard<std::mutex> lock(g_log_mu);
        g_capture_active = false;
        captured = g_log_capture;
    }

    if (!ctx) {
        std::fprintf(stderr, "[photon_bridge] Failed to create context (n_ctx=%u)\n", n_ctx);
        return nullptr;
    }

    auto * ch = new PBContext();
    ch->parent = m;
    ch->ctx = ctx;
    ch->n_ctx = static_cast<int32_t>(llama_n_ctx(ctx));
    ch->n_batch = static_cast<int32_t>(llama_n_batch(ctx));
    ch->n_ubatch = static_cast<int32_t>(llama_n_ubatch(ctx));
    ch->cuda_kv_mib = parse_cuda_kv_mib(captured);
    ch->cpu_kv_mib = parse_cpu_kv_mib(captured);
    ch->init_log = std::move(captured);
    return ch;
}

PB_API void pb_free_context(void * ctx_handle) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch) return;
    if (ch->ctx) llama_free(ch->ctx);
    delete ch;
}

PB_API double pb_get_cuda_kv_mib(void * ctx_handle) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    return ch ? ch->cuda_kv_mib : 0.0;
}

PB_API double pb_get_cpu_kv_mib(void * ctx_handle) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    return ch ? ch->cpu_kv_mib : 0.0;
}

PB_API int32_t pb_get_ctx_n_ctx(void * ctx_handle) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    return ch ? ch->n_ctx : 0;
}

PB_API int32_t pb_get_ctx_init_log(void * ctx_handle, char * out_buf, int32_t max_len) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch || !out_buf || max_len <= 0) return -1;
    int32_t n = std::min<int32_t>(static_cast<int32_t>(ch->init_log.size()), max_len - 1);
    std::memcpy(out_buf, ch->init_log.data(), n);
    out_buf[n] = '\0';
    return n;
}

PB_API void pb_clear_kv(void * ctx_handle) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch || !ch->ctx) return;
    llama_memory_clear(llama_get_memory(ch->ctx), true);
}

PB_API int32_t pb_tokenize(
    void * model_handle,
    const char * text,
    int32_t text_len,
    int32_t * out_tokens,
    int32_t max_tokens,
    int32_t add_special,
    int32_t parse_special
) {
    auto * m = static_cast<PBModel *>(model_handle);
    if (!m || !m->vocab || !text) return -1;
    return llama_tokenize(
        m->vocab, text, text_len,
        reinterpret_cast<llama_token *>(out_tokens), max_tokens,
        add_special != 0, parse_special != 0
    );
}

PB_API int32_t pb_detokenize(
    void * model_handle,
    const int32_t * tokens,
    int32_t n_tokens,
    char * out_buf,
    int32_t max_buf,
    int32_t remove_special,
    int32_t unparse_special
) {
    auto * m = static_cast<PBModel *>(model_handle);
    if (!m || !m->vocab || !tokens || n_tokens <= 0) return 0;
    return llama_detokenize(
        m->vocab,
        reinterpret_cast<const llama_token *>(tokens), n_tokens,
        out_buf, max_buf,
        remove_special != 0, unparse_special != 0
    );
}

PB_API int32_t pb_is_eog(void * model_handle, int32_t token) {
    auto * m = static_cast<PBModel *>(model_handle);
    if (!m || !m->vocab) return 0;
    return llama_vocab_is_eog(m->vocab, static_cast<llama_token>(token)) ? 1 : 0;
}

PB_API int32_t pb_get_chat_template(void * model_handle, char * out_buf, int32_t max_len) {
    auto * m = static_cast<PBModel *>(model_handle);
    if (!m || !m->model || !out_buf || max_len <= 0) return -1;
    const char * tmpl = llama_model_chat_template(m->model, nullptr);
    if (!tmpl) return 0;
    int32_t n = std::min<int32_t>(static_cast<int32_t>(std::strlen(tmpl)), max_len - 1);
    std::memcpy(out_buf, tmpl, n);
    out_buf[n] = '\0';
    return n;
}

// Prefill an array of token IDs starting at KV position pos_start.
// Only requests logits for the final token when need_last_logits != 0.
PB_API int32_t pb_prefill_tokens(
    void * ctx_handle,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t pos_start,
    int32_t need_last_logits,
    double * out_ms
) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch || !ch->ctx || !tokens || n_tokens <= 0) return -1;

    auto t0 = std::chrono::steady_clock::now();
    const int32_t max_b = std::max<int32_t>(1, ch->n_batch);
    llama_batch batch = llama_batch_init(std::min(n_tokens, max_b), 0, 1);

    int32_t rc = 0;
    for (int32_t off = 0; off < n_tokens; off += max_b) {
        int32_t cur = std::min(max_b, n_tokens - off);
        batch.n_tokens = cur;
        for (int32_t i = 0; i < cur; ++i) {
            batch.token[i] = static_cast<llama_token>(tokens[off + i]);
            batch.pos[i] = pos_start + off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            bool is_final = (off + i == n_tokens - 1);
            batch.logits[i] = (need_last_logits && is_final) ? 1 : 0;
        }
        rc = llama_decode(ch->ctx, batch);
        if (rc != 0) break;
    }

    if (rc == 0) {
        llama_synchronize(ch->ctx);
    }
    llama_batch_free(batch);
    if (out_ms) *out_ms = elapsed_ms(t0);
    return rc;
}

// Prefill continuous float32 embedding vectors (e.g., PHOTON compressed latents) directly into KV cache!
PB_API int32_t pb_prefill_embd(
    void * ctx_handle,
    const float * embd_f32,
    int32_t n_rows,
    int32_t n_embd,
    int32_t pos_start,
    int32_t need_last_logits,
    double * out_ms
) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch || !ch->ctx || !embd_f32 || n_rows <= 0) return -1;
    if (n_embd != ch->parent->n_embd_inp) return -2;

    auto t0 = std::chrono::steady_clock::now();
    const int32_t max_b = std::max<int32_t>(1, ch->n_batch);
    llama_batch batch = llama_batch_init(std::min(n_rows, max_b), n_embd, 1);

    int32_t rc = 0;
    for (int32_t off = 0; off < n_rows; off += max_b) {
        int32_t cur = std::min(max_b, n_rows - off);
        batch.n_tokens = cur;
        std::memcpy(batch.embd, embd_f32 + static_cast<size_t>(off) * n_embd, static_cast<size_t>(cur) * n_embd * sizeof(float));
        for (int32_t i = 0; i < cur; ++i) {
            batch.pos[i] = pos_start + off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            bool is_final = (off + i == n_rows - 1);
            batch.logits[i] = (need_last_logits && is_final) ? 1 : 0;
        }
        rc = llama_decode(ch->ctx, batch);
        if (rc != 0) break;
    }

    if (rc == 0) {
        llama_synchronize(ch->ctx);
    }
    llama_batch_free(batch);
    if (out_ms) *out_ms = elapsed_ms(t0);
    return rc;
}

PB_API int32_t pb_sample_greedy(void * ctx_handle) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch || !ch->ctx) return -1;
    const float * logits = llama_get_logits_ith(ch->ctx, -1);
    if (!logits) return -1;
    return argmax_logits(logits, ch->parent->n_vocab);
}

PB_API int32_t pb_get_last_logits(void * ctx_handle, float * out_logits, int32_t max_vocab) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch || !ch->ctx || !out_logits || max_vocab <= 0) return -1;
    const float * logits = llama_get_logits_ith(ch->ctx, -1);
    if (!logits) return -1;
    int32_t n = std::min(max_vocab, ch->parent->n_vocab);
    if (n <= 0) return -1;
    std::memcpy(out_logits, logits, static_cast<size_t>(n) * sizeof(float));
    return n;
}

PB_API void pb_set_embeddings_mode(void * ctx_handle, int32_t enabled) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch || !ch->ctx) return;
    llama_set_embeddings(ch->ctx, enabled != 0);
}

// Extract deep hidden-state embedding for the last token of a short sequence (teacher self-distillation).
// Always returns < 0 on any error (including non-zero positive llama_decode status) and restores embeddings=false.
PB_API int32_t pb_extract_last_embedding(
    void * ctx_handle,
    const int32_t * tokens,
    int32_t n_tokens,
    float * out_embd,
    int32_t max_embd
) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch || !ch->ctx || !tokens || n_tokens <= 0 || !out_embd || max_embd <= 0) return -1;
    llama_memory_clear(llama_get_memory(ch->ctx), true);
    llama_set_embeddings(ch->ctx, true);

    const int32_t max_b = std::max<int32_t>(1, ch->n_batch);
    llama_batch batch = llama_batch_init(std::min(n_tokens, max_b), 0, 1);
    int32_t rc = 0;
    for (int32_t off = 0; off < n_tokens; off += max_b) {
        int32_t cur = std::min(max_b, n_tokens - off);
        batch.n_tokens = cur;
        for (int32_t i = 0; i < cur; ++i) {
            batch.token[i] = static_cast<llama_token>(tokens[off + i]);
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (off + i == n_tokens - 1) ? 1 : 0;
        }
        rc = llama_decode(ch->ctx, batch);
        if (rc != 0) break;
    }
    llama_batch_free(batch);
    if (rc != 0) {
        llama_set_embeddings(ch->ctx, false);
        return (rc > 0) ? (-10 - rc) : rc;
    }

    const float * emb = llama_get_embeddings_ith(ch->ctx, -1);
    int32_t ret = -2;
    if (emb) {
        int32_t n = std::min(max_embd, ch->parent->n_embd_out);
        if (n > 0) {
            std::memcpy(out_embd, emb, static_cast<size_t>(n) * sizeof(float));
            ret = n;
        }
    }
    llama_set_embeddings(ch->ctx, false);
    return ret;
}

// Native C++ decode loop after prefill has already produced the logits for the first token.
// - If forced_tokens != nullptr and n_forced > 0: feeds forced_tokens[0..n_forced-1] (matching Note Part 1 fixed-output benchmark).
// - Otherwise: greedily samples (temp <= 0) or samples via llama_sampler chain until EOG or max_new_tokens.
// Returns 0 on success.
PB_API int32_t pb_decode_loop(
    void * ctx_handle,
    int32_t pos_start,
    int32_t max_new_tokens,
    const int32_t * forced_tokens,
    int32_t n_forced,
    float temp,
    int32_t top_k,
    float top_p,
    uint32_t seed,
    int32_t stop_on_eog,
    int32_t * out_tokens,
    int32_t * out_n_generated,
    double * out_decode_ms
) {
    auto * ch = static_cast<PBContext *>(ctx_handle);
    if (!ch || !ch->ctx || !out_tokens || !out_n_generated) return -1;

    const int32_t n_vocab = ch->parent->n_vocab;
    const auto * vocab = ch->parent->vocab;
    const int32_t limit = (forced_tokens && n_forced > 0) ? std::min(max_new_tokens, n_forced) : max_new_tokens;
    if (limit <= 0) {
        *out_n_generated = 0;
        if (out_decode_ms) *out_decode_ms = 0.0;
        return 0;
    }

    llama_sampler * smpl = nullptr;
    if (!forced_tokens && temp > 0.0f) {
        auto sparams = llama_sampler_chain_default_params();
        smpl = llama_sampler_chain_init(sparams);
        if (top_k > 0) llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
        if (top_p > 0.0f && top_p < 1.0f) llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
    }

    llama_batch batch = llama_batch_init(1, 0, 1);
    batch.n_tokens = 1;
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0] = 1;

    int32_t generated = 0;
    int32_t pos = pos_start;
    int32_t rc = 0;

    // First token is sampled directly from prefill logits (already computed before decode loop).
    llama_token next_tok = 0;
    if (forced_tokens && n_forced > 0) {
        next_tok = static_cast<llama_token>(forced_tokens[0]);
    } else if (smpl) {
        next_tok = llama_sampler_sample(smpl, ch->ctx, -1);
    } else {
        const float * logits = llama_get_logits_ith(ch->ctx, -1);
        if (!logits) {
            rc = -2;
        } else {
            next_tok = argmax_logits(logits, n_vocab);
        }
    }

    auto t0 = std::chrono::steady_clock::now();

    if (rc == 0) {
        out_tokens[generated++] = static_cast<int32_t>(next_tok);

        while (generated < limit) {
            if (stop_on_eog && !forced_tokens && llama_vocab_is_eog(vocab, next_tok)) {
                break;
            }
            if (pos >= ch->n_ctx) {
                break;
            }

            batch.token[0] = next_tok;
            batch.pos[0] = pos++;
            rc = llama_decode(ch->ctx, batch);
            if (rc != 0) break;

            if (forced_tokens && n_forced > 0) {
                next_tok = static_cast<llama_token>(forced_tokens[generated]);
            } else if (smpl) {
                next_tok = llama_sampler_sample(smpl, ch->ctx, -1);
            } else {
                const float * logits = llama_get_logits_ith(ch->ctx, -1);
                if (!logits) { rc = -2; break; }
                next_tok = argmax_logits(logits, n_vocab);
            }
            out_tokens[generated++] = static_cast<int32_t>(next_tok);
        }
        if (rc == 0) {
            llama_synchronize(ch->ctx);
        }
    }

    double ms = elapsed_ms(t0);
    llama_batch_free(batch);
    if (smpl) llama_sampler_free(smpl);

    *out_n_generated = generated;
    if (out_decode_ms) *out_decode_ms = ms;
    return rc;
}
