#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define PV5_API extern "C" __declspec(dllexport)
#else
#define PV5_API extern "C"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

typedef int (*cudaMemcpy_fn)(void * dst, const void * src, size_t count, int kind);
typedef int (*cudaDeviceSynchronize_fn)(void);
static cudaMemcpy_fn g_cudaMemcpy = nullptr;
static cudaDeviceSynchronize_fn g_cudaDeviceSync = nullptr;
static constexpr int CUDA_MEMCPY_D2D = 3;

static bool resolve_cuda_fns() {
    if (g_cudaMemcpy && g_cudaDeviceSync) return true;
#ifdef _WIN32
    HMODULE h = GetModuleHandleA("cudart64_12.dll");
    if (!h) h = LoadLibraryA("cudart64_12.dll");
    if (h) {
        g_cudaMemcpy = reinterpret_cast<cudaMemcpy_fn>(GetProcAddress(h, "cudaMemcpy"));
        g_cudaDeviceSync = reinterpret_cast<cudaDeviceSynchronize_fn>(GetProcAddress(h, "cudaDeviceSynchronize"));
    }
#endif
    return (g_cudaMemcpy != nullptr);
}

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR && text) std::fputs(text, stderr);
}

struct PV5Context {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_context * ctx = nullptr;
    llama_sampler * greedy_chain = nullptr;
    llama_sampler * sample_chain = nullptr;
    float cur_temp = 0.0f;
    std::vector<int32_t> kv_toks;
    int32_t n_ctx = 0;
    int32_t n_ubatch = 0;
    int32_t n_embd = 0;
    int32_t n_vocab = 0;

    // Zero-materialization GPU hidden-state hook state
    bool capture_active = false;
    int32_t capture_expected_m = 0;
    void * capture_dst_gpu = nullptr; // [max_m, n_embd] float32 on CUDA0 (owned by PyTorch!)
    int32_t captured_m = 0;
    bool captured_ok = false;

    // Recurrent-state / partial-state snapshot buffer on GPU/host for rollback safety
    std::vector<uint8_t> partial_state_buf;
    // Prompt-prefix partial-state checkpoint (prefer ON_DEVICE GPU D2D <1ms; fallback host RAM) for instant multi-turn reuse!
    std::vector<uint8_t> ckpt_buf;
    int32_t ckpt_flags = 0;
    std::vector<int32_t> ckpt_toks;
    // Persistent Host-RAM FULL-state prefix KV cache (LRU-3, 0 MiB GPU VRAM!) for ~18ms cross-session / post-title restore!
    struct FullPrefixEntry {
        std::vector<int32_t> toks;
        std::vector<uint8_t> ctx_buf;
        std::vector<uint8_t> dft_buf;
        std::vector<float> dft_ctx_embd;
        std::vector<llama_pos> dft_ctx_pos;
        uint64_t last_use = 0;
    };
    std::vector<FullPrefixEntry> prefix_cache;
    uint64_t prefix_use_clock = 0;
    int32_t prefix_cache_hits = 0;
    double last_prefix_restore_ms = 0.0;
    // Active stop tokens checked inside pv5_dspark_step so KV cache stops strictly BEFORE stop_tok!
    std::vector<int32_t> stop_toks;

    // Native Zero-Copy DSpark-Q4_0 GPU-resident neural drafter (Tier-2 for novel/edit/preamble tokens!)
    llama_model * dft_model = nullptr;
    const llama_vocab * dft_vocab = nullptr;
    llama_context * dft_ctx = nullptr;
    llama_sampler * dft_greedy = nullptr;
    llama_batch_ext * dft_batch_inject = nullptr;
    llama_batch_ext * dft_batch_draft = nullptr;
    int32_t dft_block_size = 0;
    int32_t dft_n_draft = 0;
    llama_token dft_mask_tok = 0;
    bool dft_sample_from_anchor = true;
    bool dft_has_markov = false;
    bool dft_causal = false;
    bool dft_use_dev_features = false;
    int32_t dft_n_embd_dec = 0;
    int32_t dft_n_embd_enc = 0;
    const int32_t * dft_target_lids = nullptr;
    uint32_t dft_target_lids_n = 0;
    size_t dft_ctx_rows = 0;
    std::vector<float> dft_ctx_embd;
    std::vector<llama_pos> dft_ctx_pos;
    std::vector<float> dft_block_state;
    std::vector<float> dft_features_buf;
    double dft_inject_ms_acc = 0.0;
    double dft_draft_ms_acc = 0.0;
};

static bool pv5_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<PV5Context *>(user_data);
    if (!st || !st->capture_active || !st->capture_dst_gpu) {
        return false;
    }
    const bool is_post_norm = (
        t->op == GGML_OP_MUL
        && t->type == GGML_TYPE_F32
        && t->ne[0] == st->n_embd
        && t->ne[1] == st->capture_expected_m
        && t->src[0] != nullptr
        && std::strcmp(t->src[0]->name, "norm") == 0
    );
    if (ask) {
        return is_post_norm;
    }
    if (is_post_norm && t->data != nullptr && g_cudaMemcpy != nullptr) {
        size_t nbytes = (size_t)st->n_embd * (size_t)st->capture_expected_m * sizeof(float);
        int err = g_cudaMemcpy(st->capture_dst_gpu, t->data, nbytes, CUDA_MEMCPY_D2D);
        if (err == 0) {
            st->captured_m = st->capture_expected_m;
            st->captured_ok = true;
        }
    }
    return true;
}

static void dspark_store_ctx_features(PV5Context * st, int32_t pos0, int32_t n_chunk) {
    if (!st->dft_has_markov || !st->dft_ctx || n_chunk <= 0) return;
    const float * state = llama_get_embeddings_nextn(st->dft_ctx);
    if (!state) return;
    const llama_pos last_pos = pos0 + n_chunk - 1;
    const llama_pos pos_min = std::max(0, last_pos - st->dft_block_size);
    for (int32_t i = 0; i < n_chunk; ++i) {
        const llama_pos pos = pos0 + i;
        if (pos < pos_min) continue;
        const size_t slot = (size_t)pos % st->dft_ctx_rows;
        std::memcpy(
            st->dft_ctx_embd.data() + slot * (size_t)st->dft_n_embd_dec,
            state + (size_t)i * (size_t)st->dft_n_embd_dec,
            (size_t)st->dft_n_embd_dec * sizeof(float)
        );
        st->dft_ctx_pos[slot] = pos;
    }
}

static const float * dspark_get_ctx_state(const PV5Context * st, llama_pos pos) {
    if (pos < 0 || !st->dft_has_markov || st->dft_ctx_rows == 0) return nullptr;
    const size_t slot = (size_t)pos % st->dft_ctx_rows;
    return (st->dft_ctx_pos[slot] == pos) ? (st->dft_ctx_embd.data() + slot * (size_t)st->dft_n_embd_dec) : nullptr;
}

// Inject `n_rows` target layer-input rows (0 .. n_rows-1) from the MOST RECENT target decode into `dft_ctx`!
static bool dspark_inject_rows(PV5Context * st, int32_t pos0, int32_t n_rows) {
    if (!st->dft_ctx || n_rows <= 0) return true;
    auto t0 = std::chrono::steady_clock::now();
    // Always trim any prior noise-block or rolled-back KV cells at >= pos0 so positions stay strictly consecutive!
    llama_memory_seq_rm(llama_get_memory(st->dft_ctx), 0, pos0, -1);
    const int32_t ubatch = (int32_t)llama_n_ubatch(st->dft_ctx);
    for (int32_t off = 0; off < n_rows; off += ubatch) {
        const int32_t n_chunk = std::min(ubatch, n_rows - off);
        llama_batch_ext_clear(st->dft_batch_inject);
        if (st->dft_use_dev_features) {
            for (int32_t i = 0; i < n_chunk; ++i) {
                const int32_t row = off + i;
                const llama_pos p = pos0 + row;
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                int32_t idx = llama_batch_ext_add_embd_row(st->dft_batch_inject, 0, row);
                if (idx < 0) return false;
                llama_batch_ext_set_pos(st->dft_batch_inject, idx, pos_arr);
                llama_batch_ext_set_output_logits(st->dft_batch_inject, idx, false);
            }
        } else {
            st->dft_features_buf.resize((size_t)n_chunk * (size_t)st->dft_n_embd_enc);
            for (uint32_t k = 0; k < st->dft_target_lids_n; ++k) {
                const float * layer = llama_get_embeddings_layer_inp(st->ctx, (uint32_t)st->dft_target_lids[k]);
                if (!layer) return false;
                for (int32_t i = 0; i < n_chunk; ++i) {
                    float * dst = st->dft_features_buf.data() + (size_t)i * (size_t)st->dft_n_embd_enc + (size_t)k * (size_t)st->n_embd;
                    const float * src = layer + (size_t)(off + i) * (size_t)st->n_embd;
                    std::memcpy(dst, src, (size_t)st->n_embd * sizeof(float));
                }
            }
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos p = pos0 + off + i;
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                llama_embd emb{ st->dft_features_buf.data() + (size_t)i * (size_t)st->dft_n_embd_enc, 1, (size_t)st->dft_n_embd_enc };
                int32_t idx = llama_batch_ext_add_embd(st->dft_batch_inject, 0, emb);
                if (idx < 0) return false;
                llama_batch_ext_set_pos(st->dft_batch_inject, idx, pos_arr);
                llama_batch_ext_set_output_logits(st->dft_batch_inject, idx, false);
            }
        }
        int32_t rc = llama_process(st->dft_ctx, LLAMA_PROCESS_TYPE_DECODE, st->dft_batch_inject);
        if (rc != 0) return false;
        dspark_store_ctx_features(st, pos0 + off, n_chunk);
    }
    st->dft_inject_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

static void dspark_free(PV5Context * st) {
    if (st->dft_batch_inject) { llama_batch_ext_free(st->dft_batch_inject); st->dft_batch_inject = nullptr; }
    if (st->dft_batch_draft)  { llama_batch_ext_free(st->dft_batch_draft);  st->dft_batch_draft = nullptr; }
    if (st->dft_ctx) {
        if (st->dft_greedy) llama_set_sampler(st->dft_ctx, 0, nullptr);
        llama_free(st->dft_ctx);
        st->dft_ctx = nullptr;
    }
    if (st->dft_greedy) { llama_sampler_free(st->dft_greedy); st->dft_greedy = nullptr; }
    if (st->dft_model)  { llama_model_free(st->dft_model);    st->dft_model = nullptr; }
    st->dft_vocab = nullptr;
    st->dft_n_draft = 0;
}

} // namespace

PV5_API void pv5_init(const char * backend_dir) {
    llama_log_set(quiet_log, nullptr);
    if (backend_dir && backend_dir[0] != '\0') {
        ggml_backend_load_all_from_path(backend_dir);
    } else {
        ggml_backend_load_all();
    }
    llama_backend_init();
    resolve_cuda_fns();
}

PV5_API void pv5_free_backend() {
    llama_backend_free();
}

PV5_API int32_t pv5_extract_output_weight_f16(
    const char * gguf_path,
    uint16_t * dst_f16,
    int32_t max_rows,
    int32_t * out_n_cols
) {
    struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ nullptr };
    struct gguf_context * gctx = gguf_init_from_file(gguf_path, gp);
    if (!gctx) return -1;
    int64_t tid = gguf_find_tensor(gctx, "output.weight");
    if (tid < 0) { gguf_free(gctx); return -2; }
    enum ggml_type stype = gguf_get_tensor_type(gctx, tid);
    const int64_t * ne = gguf_get_tensor_ne(gctx, tid);
    int64_t n_cols = ne[0];
    int64_t n_rows = ne[1];
    if (out_n_cols) *out_n_cols = (int32_t)n_cols;
    int64_t copy_rows = (n_rows < max_rows) ? n_rows : max_rows;
    size_t data_off = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, tid);
    gguf_free(gctx);

    FILE * f = std::fopen(gguf_path, "rb");
    if (!f) return -3;
    _fseeki64(f, (int64_t)data_off, SEEK_SET);
    const struct ggml_type_traits * traits = ggml_get_type_traits(stype);
    const size_t src_row_bytes = ggml_row_size(stype, n_cols);
    std::vector<uint8_t> raw_row(src_row_bytes);
    std::vector<float> f32_row((size_t)n_cols);

    for (int64_t r = 0; r < copy_rows; ++r) {
        if (std::fread(raw_row.data(), 1, src_row_bytes, f) != src_row_bytes) {
            std::fclose(f);
            return -4;
        }
        if (stype == GGML_TYPE_F16) {
            std::memcpy(dst_f16 + (size_t)r * (size_t)n_cols, raw_row.data(), (size_t)n_cols * 2);
        } else {
            traits->to_float(raw_row.data(), f32_row.data(), n_cols);
            ggml_fp32_to_fp16_row(f32_row.data(), reinterpret_cast<ggml_fp16_t *>(dst_f16 + (size_t)r * (size_t)n_cols), n_cols);
        }
    }
    std::fclose(f);
    return (int32_t)copy_rows;
}

PV5_API void * pv5_create(
    const char * model_path,
    int32_t n_ctx,
    int32_t n_ubatch,
    int32_t kv_type,
    int32_t override_experts,
    int32_t override_loops,
    int32_t n_rs_seq
) {
    resolve_cuda_fns();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    mparams.load_mtp = false;

    std::vector<llama_model_kv_override> kvs;
    if (override_experts > 0) {
        llama_model_kv_override ov{};
        ov.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        std::snprintf(ov.key, sizeof(ov.key), "inkling2_loop.expert_used_count");
        ov.val_i64 = override_experts;
        kvs.push_back(ov);
    }
    if (override_loops > 0) {
        llama_model_kv_override ov{};
        ov.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        std::snprintf(ov.key, sizeof(ov.key), "inkling2_loop.loop.count");
        ov.val_i64 = override_loops;
        kvs.push_back(ov);
    }
    if (!kvs.empty()) {
        llama_model_kv_override end{};
        end.key[0] = '\0';
        kvs.push_back(end);
        mparams.kv_overrides = kvs.data();
    }

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) return nullptr;

    auto * st = new PV5Context();
    st->model = model;
    st->vocab = llama_model_get_vocab(model);
    st->n_embd = llama_model_n_embd(model);
    st->n_vocab = llama_vocab_n_tokens(st->vocab);
    st->n_ctx = n_ctx;
    st->n_ubatch = n_ubatch;

    auto cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)n_ctx;
    cparams.n_batch = (uint32_t)std::max(2048, n_ubatch);
    cparams.n_ubatch = (uint32_t)n_ubatch;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = (n_rs_seq > 0) ? (uint32_t)std::min(n_rs_seq, n_ubatch - 1) : 0u;
    cparams.n_outputs_max = 32;
    cparams.n_outputs_max_per_seq = 32;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = (kv_type == 1) ? GGML_TYPE_Q8_0 : ((kv_type == 2) ? GGML_TYPE_Q4_0 : GGML_TYPE_F16);
    cparams.type_v = cparams.type_k;
    cparams.swa_full = false;
    cparams.no_perf = true;
    cparams.cb_eval = pv5_eval_cb;
    cparams.cb_eval_user_data = st;

    auto sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    st->greedy_chain = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(st->greedy_chain, llama_sampler_init_greedy());
    llama_sampler_seq_config scfg{};
    scfg.seq_id = 0;
    scfg.sampler = st->greedy_chain;
    cparams.samplers = &scfg;
    cparams.n_samplers = 1;

    st->ctx = llama_init_from_model(model, cparams);
    if (!st->ctx) {
        llama_sampler_free(st->greedy_chain);
        llama_model_free(model);
        delete st;
        return nullptr;
    }
    return st;
}

// Attach native zero-copy GPU DSpark-Q4_0 neural drafter to an active PV5Context!
// Returns `n_draft` (>0, e.g. 5 or 7) on success, or <=0 on failure.
PV5_API int32_t pv5_attach_dspark(void * handle, const char * dspark_model_path, int32_t n_draft_override) {
    auto * st = static_cast<PV5Context *>(handle);
    if (!st || !st->ctx || !dspark_model_path || !dspark_model_path[0]) return -1;
    dspark_free(st);

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mtp = false;
    st->dft_model = llama_model_load_from_file(dspark_model_path, mp);
    if (!st->dft_model) return -2;

    st->dft_vocab = llama_model_get_vocab(st->dft_model);
    st->dft_target_lids = llama_model_target_layer_ids(st->dft_model);
    st->dft_target_lids_n = llama_model_target_layer_ids_n(st->dft_model);
    if (!st->dft_target_lids || st->dft_target_lids_n == 0) {
        dspark_free(st);
        return -3;
    }

    st->dft_n_embd_dec = llama_model_n_embd(st->dft_model);
    st->dft_n_embd_enc = (int32_t)st->dft_target_lids_n * st->n_embd;
    st->dft_block_size = 6;
    st->dft_sample_from_anchor = true;
    st->dft_has_markov = false;
    st->dft_causal = false;
    {
        char buf[64] = {};
        if (llama_model_meta_val_str(st->dft_model, "dflash.block_size", buf, sizeof(buf)) >= 0) {
            st->dft_block_size = std::max(2, std::atoi(buf));
        }
        if (llama_model_meta_val_str(st->dft_model, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
            st->dft_sample_from_anchor = (std::strcmp(buf, "true") == 0);
        }
        if (llama_model_meta_val_str(st->dft_model, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
            st->dft_has_markov = (std::strcmp(buf, "true") == 0);
        }
        if (llama_model_meta_val_str(st->dft_model, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
            st->dft_causal = (std::strcmp(buf, "true") == 0);
        }
    }
    st->dft_mask_tok = llama_vocab_mask(st->dft_vocab);
    int32_t max_draft = st->dft_sample_from_anchor ? st->dft_block_size : (st->dft_block_size - 1);
    st->dft_n_draft = (n_draft_override > 0) ? std::min(max_draft, n_draft_override) : max_draft;

    // Enable target layer-input feature extraction on GPU device buffer!
    for (uint32_t k = 0; k < st->dft_target_lids_n; ++k) {
        llama_set_embeddings_layer_inp(st->ctx, (uint32_t)st->dft_target_lids[k], true);
    }
    bool ascending = true;
    for (uint32_t k = 1; k < st->dft_target_lids_n; ++k) {
        if (st->dft_target_lids[k - 1] >= st->dft_target_lids[k]) ascending = false;
    }
    if (ascending) {
        llama_set_embeddings_layer_inp_dev(st->ctx, true);
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)st->n_ctx;
    cp.n_batch = (uint32_t)std::max(2048, st->n_ubatch);
    cp.n_ubatch = (uint32_t)st->n_ubatch;
    cp.n_seq_max = 1;
    cp.n_outputs_max = 16;
    cp.n_outputs_max_per_seq = 16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_Q8_0;
    // CRITICAL: DSpark has 2 SWA layers (pattern [True, False, True], W=1025) + Markov context!
    // Keeping swa_full=true (+~260 MiB VRAM on 3-layer Q8_0 draft) makes seq_rm 100% lossless at ANY position
    // so multi-turn Hermes tool loops NEVER corrupt DSpark KV or fall back to pv5_step1!
    cp.swa_full = true;
    cp.no_perf = true;
    cp.ctx_other = st->ctx;

    auto sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    st->dft_greedy = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(st->dft_greedy, llama_sampler_init_greedy());
    llama_sampler_seq_config dcfg{};
    dcfg.seq_id = 0;
    dcfg.sampler = st->dft_greedy;
    cp.samplers = &dcfg;
    cp.n_samplers = 1;

    st->dft_ctx = llama_init_from_model(st->dft_model, cp);
    if (!st->dft_ctx) {
        dspark_free(st);
        return -4;
    }

    st->dft_use_dev_features = ascending && llama_supports_embd_row(st->dft_ctx);
    if (!st->dft_use_dev_features) {
        llama_set_embeddings_layer_inp_dev(st->ctx, false);
    }

    llama_set_embeddings_nextn(st->dft_ctx, true, !st->dft_has_markov);
    llama_set_causal_attn(st->dft_ctx, st->dft_causal);

    st->dft_batch_inject = llama_batch_ext_init(st->dft_ctx);
    st->dft_batch_draft = llama_batch_ext_init(st->dft_ctx);

    if (st->dft_has_markov) {
        st->dft_ctx_rows = (size_t)st->dft_block_size + 2;
        st->dft_ctx_embd.assign(st->dft_ctx_rows * (size_t)st->dft_n_embd_dec, 0.0f);
        st->dft_ctx_pos.assign(st->dft_ctx_rows, -1);
    }
    return st->dft_n_draft;
}

PV5_API void pv5_destroy(void * handle) {
    auto * st = static_cast<PV5Context *>(handle);
    if (!st) return;
    dspark_free(st);
    if (st->ctx) {
        llama_set_sampler(st->ctx, 0, nullptr);
        llama_free(st->ctx);
    }
    if (st->sample_chain) llama_sampler_free(st->sample_chain);
    if (st->greedy_chain) llama_sampler_free(st->greedy_chain);
    if (st->model) llama_model_free(st->model);
    delete st;
}

PV5_API void pv5_set_sampling(
    void * handle,
    float temp,
    int32_t top_k,
    float top_p,
    float min_p,
    uint32_t seed
) {
    auto * st = static_cast<PV5Context *>(handle);
    if (!st || !st->ctx) return;
    if (temp <= 0.0f && st->cur_temp <= 0.0f && st->sample_chain == nullptr) {
        // Already attached to the active greedy chain — never re-attach an already backend-initialized chain!
        return;
    }
    auto sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    llama_sampler * next_chain = llama_sampler_chain_init(sp);
    if (temp <= 0.0f) {
        llama_sampler_chain_add(next_chain, llama_sampler_init_greedy());
    } else {
        if (top_k > 0) {
            llama_sampler_chain_add(next_chain, llama_sampler_init_top_k(top_k));
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            llama_sampler_chain_add(next_chain, llama_sampler_init_top_p(top_p, 1));
        }
        if (min_p > 0.0f) {
            llama_sampler_chain_add(next_chain, llama_sampler_init_min_p(min_p, 1));
        }
        llama_sampler_chain_add(next_chain, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(next_chain, llama_sampler_init_dist(seed));
    }
    llama_set_sampler(st->ctx, 0, next_chain);
    if (st->sample_chain) {
        llama_sampler_free(st->sample_chain);
        st->sample_chain = nullptr;
    }
    if (temp <= 0.0f) {
        if (st->greedy_chain) {
            llama_sampler_free(st->greedy_chain);
        }
        st->greedy_chain = next_chain;
        st->cur_temp = 0.0f;
    } else {
        st->sample_chain = next_chain;
        st->cur_temp = temp;
    }
}

PV5_API int32_t pv5_kv_len(void * handle) {
    return (int32_t)static_cast<PV5Context *>(handle)->kv_toks.size();
}

PV5_API void pv5_set_stop_tokens(void * handle, const int32_t * toks, int32_t n_toks) {
    auto * st = static_cast<PV5Context *>(handle);
    if (!st) return;
    st->stop_toks.clear();
    if (toks && n_toks > 0) {
        st->stop_toks.assign(toks, toks + n_toks);
    }
}

PV5_API int32_t pv5_n_embd(void * handle) { return static_cast<PV5Context *>(handle)->n_embd; }
PV5_API int32_t pv5_n_vocab(void * handle) { return static_cast<PV5Context *>(handle)->n_vocab; }
PV5_API int32_t pv5_eos_token(void * handle) { return llama_vocab_eos(static_cast<PV5Context *>(handle)->vocab); }
PV5_API double pv5_dspark_inject_ms(void * handle) { return static_cast<PV5Context *>(handle)->dft_inject_ms_acc; }
PV5_API double pv5_dspark_draft_ms(void * handle) { return static_cast<PV5Context *>(handle)->dft_draft_ms_acc; }
PV5_API int32_t pv5_prefix_cache_hits(void * handle) { return static_cast<PV5Context *>(handle)->prefix_cache_hits; }
PV5_API double pv5_last_prefix_restore_ms(void * handle) { return static_cast<PV5Context *>(handle)->last_prefix_restore_ms; }

PV5_API int32_t pv5_tokenize(void * handle, const char * text, int32_t text_len, int32_t * out_toks, int32_t max_toks, int add_special, int parse_special) {
    auto * st = static_cast<PV5Context *>(handle);
    return llama_tokenize(st->vocab, text, text_len, out_toks, max_toks, add_special != 0, parse_special != 0);
}

PV5_API int32_t pv5_detokenize(void * handle, const int32_t * toks, int32_t n_toks, char * out_buf, int32_t max_bytes, int special) {
    auto * st = static_cast<PV5Context *>(handle);
    return llama_detokenize(st->vocab, toks, n_toks, out_buf, max_bytes, false, special != 0);
}

PV5_API void pv5_kv_clear(void * handle) {
    auto * st = static_cast<PV5Context *>(handle);
    llama_memory_clear(llama_get_memory(st->ctx), true);
    st->kv_toks.clear();
    // Always invalidate partial-state checkpoint on full KV clear (global attention layers are now gone!)
    st->ckpt_buf.clear();
    st->ckpt_flags = 0;
    st->ckpt_toks.clear();
    if (st->dft_ctx) {
        llama_memory_clear(llama_get_memory(st->dft_ctx), true);
        std::fill(st->dft_ctx_pos.begin(), st->dft_ctx_pos.end(), (llama_pos)-1);
        st->dft_inject_ms_acc = 0.0;
        st->dft_draft_ms_acc = 0.0;
    }
}

PV5_API int32_t pv5_kv_seq_rm(void * handle, int32_t pos0, int32_t pos1) {
    auto * st = static_cast<PV5Context *>(handle);
    bool ok = llama_memory_seq_rm(llama_get_memory(st->ctx), 0, pos0, pos1);
    if (ok && pos1 < 0 && pos0 >= 0 && (size_t)pos0 <= st->kv_toks.size()) {
        st->kv_toks.resize((size_t)pos0);
    }
    return ok ? 1 : 0;
}

PV5_API int32_t pv5_dspark_sync_rows(void * handle, int32_t pos0, int32_t n_rows) {
    auto * st = static_cast<PV5Context *>(handle);
    if (!st->dft_ctx || n_rows <= 0) return 1;
    return dspark_inject_rows(st, pos0, n_rows) ? 1 : -1;
}

PV5_API int32_t pv5_save_partial_state(void * handle) {
    auto * st = static_cast<PV5Context *>(handle);
    llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
    size_t sz = llama_state_seq_get_size_ext(st->ctx, 0, flags);
    if (sz == 0) {
        flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        sz = llama_state_seq_get_size_ext(st->ctx, 0, flags);
    }
    if (sz == 0) return 0;
    // llama.h L935: calling get_data_ext with ON_DEVICE invalidates any prior ON_DEVICE snapshot for seq 0!
    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && (st->ckpt_flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)) {
        st->ckpt_buf.clear();
        st->ckpt_flags = 0;
        st->ckpt_toks.clear();
    }
    st->partial_state_buf.resize(sz);
    size_t got = llama_state_seq_get_data_ext(st->ctx, st->partial_state_buf.data(), sz, 0, flags);
    return (got > 0) ? (int32_t)flags : -1;
}

PV5_API int32_t pv5_restore_partial_state(void * handle, int32_t flags) {
    auto * st = static_cast<PV5Context *>(handle);
    if (st->partial_state_buf.empty() || flags <= 0) return 0;
    size_t got = llama_state_seq_set_data_ext(
        st->ctx, st->partial_state_buf.data(), st->partial_state_buf.size(), 0, (llama_state_seq_flags)flags
    );
    return (got > 0) ? 1 : 0;
}

PV5_API int32_t pv5_prefill(void * handle, const int32_t * toks, int32_t n_toks, int32_t pos0) {
    auto * st = static_cast<PV5Context *>(handle);
    st->capture_active = false;
    int32_t ubatch = st->n_ubatch;
    llama_batch b = llama_batch_init(ubatch, 0, 1);
    for (int32_t off = 0; off < n_toks; off += ubatch) {
        int32_t cur = std::min(ubatch, n_toks - off);
        for (int32_t i = 0; i < cur; ++i) {
            b.token[i] = toks[off + i];
            b.pos[i] = pos0 + off + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = ((off + i) == (n_toks - 1)) ? 1 : 0;
        }
        b.n_tokens = cur;
        int rc = llama_decode(st->ctx, b);
        if (rc != 0) {
            llama_batch_free(b);
            return -rc - 1000;
        }
        if (st->dft_ctx) {
            dspark_inject_rows(st, pos0 + off, cur);
        }
    }
    llama_batch_free(b);
    if (pos0 >= 0 && n_toks > 0) {
        st->kv_toks.resize((size_t)(pos0 + n_toks));
        std::memcpy(st->kv_toks.data() + pos0, toks, (size_t)n_toks * sizeof(int32_t));
    }
    llama_token next_tok = llama_get_sampled_token_ith(st->ctx, -1);
    return (int32_t)next_tok;
}

static bool pv5_save_full_prefix_entry(PV5Context * st, const int32_t * toks, int32_t n_toks) {
    if (!st || !st->ctx || !toks || n_toks < 1024) return false;
    // Skip if exact same prefix is already cached in Host RAM!
    for (auto & e : st->prefix_cache) {
        if ((int32_t)e.toks.size() == n_toks
            && std::memcmp(e.toks.data(), toks, (size_t)n_toks * sizeof(int32_t)) == 0) {
            e.last_use = ++st->prefix_use_clock;
            return true;
        }
    }
    const size_t kMaxEntryBytes = (size_t)1536ULL * 1024ULL * 1024ULL; // 1.5 GiB host RAM safety cap
    size_t ctx_sz = llama_state_seq_get_size(st->ctx, 0);
    if (ctx_sz == 0 || ctx_sz > kMaxEntryBytes) return false;
    size_t dft_sz = st->dft_ctx ? llama_state_seq_get_size(st->dft_ctx, 0) : 0;
    if (st->dft_ctx && (dft_sz == 0 || ctx_sz + dft_sz > kMaxEntryBytes)) return false;

    PV5Context::FullPrefixEntry entry;
    entry.toks.assign(toks, toks + n_toks);
    entry.ctx_buf.resize(ctx_sz);
    size_t got_ctx = llama_state_seq_get_data(st->ctx, entry.ctx_buf.data(), ctx_sz, 0);
    if (got_ctx == 0) return false;
    entry.ctx_buf.resize(got_ctx);

    if (st->dft_ctx) {
        entry.dft_buf.resize(dft_sz);
        size_t got_dft = llama_state_seq_get_data(st->dft_ctx, entry.dft_buf.data(), dft_sz, 0);
        if (got_dft == 0) return false;
        entry.dft_buf.resize(got_dft);
        entry.dft_ctx_embd = st->dft_ctx_embd;
        entry.dft_ctx_pos = st->dft_ctx_pos;
    }
    entry.last_use = ++st->prefix_use_clock;

    // LRU max 6 entries in Host RAM (0 MiB GPU VRAM! Holds Hermes CLI + AIAgent + active PHOTON Epochs + coding sessions)
    const size_t kMaxEntries = 6;
    if (st->prefix_cache.size() >= kMaxEntries) {
        size_t evict_i = 0;
        for (size_t i = 1; i < st->prefix_cache.size(); ++i) {
            if (st->prefix_cache[i].last_use < st->prefix_cache[evict_i].last_use) {
                evict_i = i;
            }
        }
        st->prefix_cache[evict_i] = std::move(entry);
    } else {
        st->prefix_cache.push_back(std::move(entry));
    }
    return true;
}

static bool pv5_restore_full_prefix_entry(PV5Context * st, size_t idx) {
    if (!st || !st->ctx || idx >= st->prefix_cache.size()) return false;
    auto t0 = std::chrono::steady_clock::now();
    auto & e = st->prefix_cache[idx];

    // Clear live GPU KV + partial ckpt (NEVER clears prefix_cache!)
    llama_memory_clear(llama_get_memory(st->ctx), true);
    st->kv_toks.clear();
    st->ckpt_buf.clear();
    st->ckpt_flags = 0;
    st->ckpt_toks.clear();
    if (st->dft_ctx) {
        llama_memory_clear(llama_get_memory(st->dft_ctx), true);
        std::fill(st->dft_ctx_pos.begin(), st->dft_ctx_pos.end(), (llama_pos)-1);
    }

    size_t got_ctx = llama_state_seq_set_data(st->ctx, e.ctx_buf.data(), e.ctx_buf.size(), 0);
    if (got_ctx == 0) {
        llama_memory_clear(llama_get_memory(st->ctx), true);
        return false;
    }
    if (st->dft_ctx) {
        if (e.dft_buf.empty()) {
            llama_memory_clear(llama_get_memory(st->ctx), true);
            return false;
        }
        size_t got_dft = llama_state_seq_set_data(st->dft_ctx, e.dft_buf.data(), e.dft_buf.size(), 0);
        if (got_dft == 0) {
            llama_memory_clear(llama_get_memory(st->ctx), true);
            llama_memory_clear(llama_get_memory(st->dft_ctx), true);
            return false;
        }
        st->dft_ctx_embd = e.dft_ctx_embd;
        st->dft_ctx_pos = e.dft_ctx_pos;
    }
    st->kv_toks = e.toks;
    e.last_use = ++st->prefix_use_clock;
    st->prefix_cache_hits += 1;
    st->last_prefix_restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// 5-Level Prefix-Reusing KV-Cached Prefill:
//   L1: Live GPU pure append (~12 ms Dual-Phase resume!)
//   L2: Live GPU seq_rm on ctx + swa_full dft_ctx (<1 ms multi-turn tool reuse!)
//   L3: Live GPU ON_DEVICE partial-state turn checkpoint (<1 ms GPU D2D!)
//   L4: Persistent Host-RAM FULL-state prefix cache (~18 ms for 12.7K Hermes prefix, 0 MiB VRAM!)
//   L5: Cold prefill + automatic savepoints into L4 (sys_prefix_len) and L3 (n_toks - 2)!
PV5_API int32_t pv5_prefill_cached_ex(
    void * handle,
    const int32_t * toks,
    int32_t n_toks,
    int32_t sys_prefix_len,
    int32_t * out_cache_n
) {
    auto * st = static_cast<PV5Context *>(handle);
    if (!st || !st->ctx || !toks || n_toks <= 0) return -1;
    st->last_prefix_restore_ms = 0.0;

    int32_t prev_n = (int32_t)st->kv_toks.size();
    int32_t common = 0;
    int32_t lim = std::min(prev_n, n_toks);
    while (common < lim && st->kv_toks[common] == toks[common]) {
        ++common;
    }
    // Always evaluate at least 1 trailing token so the sampler emits a fresh next_tok!
    if (common >= n_toks && n_toks > 0) {
        common = n_toks - 1;
    }

    // Check if our Persistent Host-RAM FULL-State Prefix Cache has a strictly longer match than live GPU!
    int32_t best_pfx_idx = -1;
    int32_t best_pfx_len = 0;
    for (size_t i = 0; i < st->prefix_cache.size(); ++i) {
        int32_t elen = (int32_t)st->prefix_cache[i].toks.size();
        if (elen > best_pfx_len && elen < n_toks
            && std::memcmp(st->prefix_cache[i].toks.data(), toks, (size_t)elen * sizeof(int32_t)) == 0) {
            best_pfx_len = elen;
            best_pfx_idx = (int32_t)i;
        }
    }

    if (best_pfx_idx >= 0 && best_pfx_len > common) {
        // L4 HIT: Host-RAM FULL-state restore beats current live GPU KV! (e.g. new Hermes session or post-title return!)
        if (pv5_restore_full_prefix_entry(st, (size_t)best_pfx_idx)) {
            common = best_pfx_len;
        } else {
            pv5_kv_clear(handle);
            common = 0;
        }
    } else if (common < prev_n) {
        bool trimmed = false;
        // L2: Live GPU seq_rm on BOTH ctx AND swa_full dft_ctx (never allow silent dft_ctx desync!)
        if (common > 0 && llama_memory_seq_rm(llama_get_memory(st->ctx), 0, common, -1)) {
            bool dft_ok = true;
            if (st->dft_ctx) {
                dft_ok = llama_memory_seq_rm(llama_get_memory(st->dft_ctx), 0, common, -1);
            }
            if (dft_ok) {
                st->kv_toks.resize((size_t)common);
                trimmed = true;
            }
        }
        // L3: Live GPU ON_DEVICE (or host fallback) partial-state turn checkpoint!
        // INVARIANT: PARTIAL_ONLY only restores SWA+Recurrent, so global KV MUST STILL hold ckpt_toks[0..ckpt_n-1]!
        if (!trimmed && !st->ckpt_buf.empty() && st->ckpt_flags > 0 && !st->ckpt_toks.empty()) {
            int32_t ckpt_n = (int32_t)st->ckpt_toks.size();
            if (ckpt_n > 0
                && ckpt_n <= prev_n
                && ckpt_n < n_toks
                && ckpt_n >= best_pfx_len
                && std::memcmp(st->kv_toks.data(), st->ckpt_toks.data(), (size_t)ckpt_n * sizeof(int32_t)) == 0
                && std::memcmp(st->ckpt_toks.data(), toks, (size_t)ckpt_n * sizeof(int32_t)) == 0) {
                size_t got = llama_state_seq_set_data_ext(
                    st->ctx,
                    st->ckpt_buf.data(),
                    st->ckpt_buf.size(),
                    0,
                    (llama_state_seq_flags)st->ckpt_flags
                );
                if (got > 0 && llama_memory_seq_rm(llama_get_memory(st->ctx), 0, ckpt_n, -1)) {
                    bool dft_ok = true;
                    if (st->dft_ctx) {
                        dft_ok = llama_memory_seq_rm(llama_get_memory(st->dft_ctx), 0, ckpt_n, -1);
                    }
                    if (dft_ok) {
                        st->kv_toks = st->ckpt_toks;
                        common = ckpt_n;
                        trimmed = true;
                    }
                }
            }
        }
        // L4 fallback if live GPU seq_rm and L3 ckpt both failed (e.g. long turn > n_rs_seq after ON_DEVICE overwrite!)
        if (!trimmed && best_pfx_idx >= 0) {
            if (pv5_restore_full_prefix_entry(st, (size_t)best_pfx_idx)) {
                common = best_pfx_len;
                trimmed = true;
            }
        }
        if (!trimmed) {
            pv5_kv_clear(handle);
            common = 0;
        }
    }
    if (out_cache_n) *out_cache_n = common;

    // Savepoint 1 (L4): Persist reusable static system/tool/epoch prefix into Host RAM (0 MiB GPU VRAM)!
    if (sys_prefix_len >= 1024 && sys_prefix_len <= n_toks - 2 && common < sys_prefix_len) {
        int32_t rc_pfx = pv5_prefill(handle, toks + common, sys_prefix_len - common, common);
        if (rc_pfx < 0) return rc_pfx;
        pv5_save_full_prefix_entry(st, toks, sys_prefix_len);
        common = sys_prefix_len;
    }

    // Savepoint 2 (L3 + n_rs_seq boundary):
    // ALWAYS split right before the final 2 opener tokens whenever adding >= 16 new tokens so llama.cpp's
    // n_rs_seq ring buffer automatically records an exact 0ms recurrent snapshot at `n_toks - 2`, giving
    // 100% live GPU L2 seq_rm hits on EVERY subsequent tool turn (~80-150 new tok instead of L4 700-1200!).
    // Also persist an ultra-fast GPU ON_DEVICE (<1ms D2D) turn checkpoint whenever adding >= 128 new tokens!
    const int32_t ckpt_pos = n_toks - 2;
    if (n_toks >= 512 && ckpt_pos > common && (n_toks - common) >= 16) {
        int32_t rc1 = pv5_prefill(handle, toks + common, ckpt_pos - common, common);
        if (rc1 < 0) return rc1;
        if ((n_toks - common) >= 128) {
            llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
            size_t sz = llama_state_seq_get_size_ext(st->ctx, 0, flags);
            if (sz == 0) {
                flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                sz = llama_state_seq_get_size_ext(st->ctx, 0, flags);
            }
            if (sz > 0 && sz <= (size_t)(256 * 1024 * 1024)) {
                st->ckpt_buf.resize(sz);
                size_t got = llama_state_seq_get_data_ext(st->ctx, st->ckpt_buf.data(), sz, 0, flags);
                if (got > 0) {
                    st->ckpt_flags = (int32_t)flags;
                    st->ckpt_toks.assign(toks, toks + ckpt_pos);
                } else {
                    st->ckpt_buf.clear();
                    st->ckpt_flags = 0;
                    st->ckpt_toks.clear();
                }
            }
        }
        return pv5_prefill(handle, toks + ckpt_pos, 2, ckpt_pos);
    }
    return pv5_prefill(handle, toks + common, n_toks - common, common);
}

// Backwards-compatible wrapper
PV5_API int32_t pv5_prefill_cached(
    void * handle,
    const int32_t * toks,
    int32_t n_toks,
    int32_t * out_cache_n
) {
    return pv5_prefill_cached_ex(handle, toks, n_toks, 0, out_cache_n);
}

PV5_API int32_t pv5_step1(void * handle, int32_t tok, int32_t pos) {
    auto * st = static_cast<PV5Context *>(handle);
    st->capture_active = false;
    llama_batch b = llama_batch_init(1, 0, 1);
    b.token[0] = tok;
    b.pos[0] = pos;
    b.n_seq_id[0] = 1;
    b.seq_id[0][0] = 0;
    b.logits[0] = 1;
    b.n_tokens = 1;
    int rc = llama_decode(st->ctx, b);
    llama_batch_free(b);
    if (rc != 0) return -rc - 1000;
    if (pos >= 0) {
        st->kv_toks.resize((size_t)(pos + 1));
        st->kv_toks[(size_t)pos] = tok;
    }
    if (st->dft_ctx) {
        dspark_inject_rows(st, pos, 1);
    }
    return (int32_t)llama_get_sampled_token_ith(st->ctx, 0);
}

// Native C++ Tier-2 DSpark-Q4_0 Step (draft n=5..7 neural tokens on GPU -> verify M=6..8 on target GPU greedy -> instant rollback -> inject accepted!)
// Writes `n_acc` accepted draft tokens + `next_tok` at `out_toks[0 .. n_acc]` (so total `1 + n_acc` output tokens:
// `out_toks[0..n_acc-1]` are accepted draft tokens to commit right after `cur_tok`, and `out_toks[n_acc]` is the new `cur_tok`!).
// Returns `1 + n_acc` (>= 1) on success, or <= 0 on error.
PV5_API int32_t pv5_dspark_step(
    void * handle,
    int32_t cur_tok,
    int32_t pos0,
    int32_t max_draft_allowed,
    int32_t * out_toks,
    int32_t * out_draft_n
) {
    auto * st = static_cast<PV5Context *>(handle);
    if (!st->dft_ctx || st->dft_n_draft <= 0 || max_draft_allowed <= 0) {
        int32_t nxt = pv5_step1(handle, cur_tok, pos0);
        if (nxt < 0) return nxt;
        out_toks[0] = nxt;
        if (out_draft_n) *out_draft_n = 0;
        return 1;
    }

    const float * state = st->dft_has_markov ? dspark_get_ctx_state(st, pos0 - 1) : nullptr;
    if (st->dft_has_markov && !state) {
        int32_t nxt = pv5_step1(handle, cur_tok, pos0);
        if (nxt < 0) return nxt;
        out_toks[0] = nxt;
        if (out_draft_n) *out_draft_n = 0;
        return 1;
    }

    const int32_t n_draft = std::min(st->dft_n_draft, max_draft_allowed);
    const int32_t n_block = n_draft + (st->dft_sample_from_anchor ? 0 : 1);
    if (pos0 + n_block >= st->n_ctx) {
        int32_t nxt = pv5_step1(handle, cur_tok, pos0);
        if (nxt < 0) return nxt;
        out_toks[0] = nxt;
        if (out_draft_n) *out_draft_n = 0;
        return 1;
    }

    // 1. Draft `n_draft` neural tokens on GPU via 3-layer DSpark-Q4_0 (~1.5 ms!)
    auto td0 = std::chrono::steady_clock::now();
    llama_batch_ext_clear(st->dft_batch_draft);
    if (state) {
        st->dft_block_state.assign((size_t)n_block * (size_t)st->dft_n_embd_dec, 0.0f);
        std::memcpy(st->dft_block_state.data(), state, (size_t)st->dft_n_embd_dec * sizeof(float));
    }
    for (int32_t i = 0; i < n_block; ++i) {
        llama_token tk = (i == 0) ? (llama_token)cur_tok : st->dft_mask_tok;
        int32_t idx = llama_batch_ext_add_token(st->dft_batch_draft, 0, tk);
        llama_pos p = pos0 + i;
        llama_batch_ext_set_pos(st->dft_batch_draft, idx, &p);
        llama_batch_ext_set_output_logits(st->dft_batch_draft, idx, true);
        if (state) {
            llama_embd emb{ st->dft_block_state.data() + (size_t)i * (size_t)st->dft_n_embd_dec, 1, (size_t)st->dft_n_embd_dec };
            llama_batch_ext_set_embd_state(st->dft_batch_draft, idx, emb);
        }
    }
    int drc = llama_process(st->dft_ctx, LLAMA_PROCESS_TYPE_DECODE, st->dft_batch_draft);
    st->dft_draft_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    if (drc != 0) {
        int32_t nxt = pv5_step1(handle, cur_tok, pos0);
        if (nxt < 0) return nxt;
        out_toks[0] = nxt;
        if (out_draft_n) *out_draft_n = 0;
        return 1;
    }

    int32_t i_draft_beg = st->dft_sample_from_anchor ? 0 : 1;
    int32_t dtoks[32];
    for (int32_t i = 0; i < n_draft; ++i) {
        dtoks[i] = (int32_t)llama_get_sampled_token_ith(st->dft_ctx, i_draft_beg + i);
    }
    // Remove temporary noise-block cells from dft_ctx KV cache immediately after sampling draft tokens!
    llama_memory_seq_rm(llama_get_memory(st->dft_ctx), 0, pos0, -1);

    // 2. Verify `[cur_tok, d0, ..., d_{n_draft-1}]` on target using native GPU backend greedy (~18 ms!)
    const int32_t M = 1 + n_draft;
    st->capture_active = false;
    llama_batch b = llama_batch_init(M, 0, 1);
    for (int32_t i = 0; i < M; ++i) {
        b.token[i] = (i == 0) ? cur_tok : dtoks[i - 1];
        b.pos[i] = pos0 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = M;
    int rc = llama_decode(st->ctx, b);
    llama_batch_free(b);
    if (rc != 0) return -rc - 1000;

    auto is_stop_tok = [&](int32_t tk) -> bool {
        for (int32_t s : st->stop_toks) {
            if (s == tk) return true;
        }
        return false;
    };
    int32_t n_acc = 0;
    int32_t next_tok = 0;
    for (int32_t i = 0; i < n_draft; ++i) {
        int32_t pred = (int32_t)llama_get_sampled_token_ith(st->ctx, i);
        if (is_stop_tok(pred)) {
            // Stop strictly BEFORE stop_tok so KV cache never commits past <|end_message|> (enables ~14ms Dual-Phase!)
            next_tok = pred;
            break;
        }
        if (pred == dtoks[i]) {
            out_toks[n_acc++] = pred;
        } else {
            next_tok = pred;
            break;
        }
    }
    if (n_acc == n_draft) {
        next_tok = (int32_t)llama_get_sampled_token_ith(st->ctx, n_draft);
    }
    out_toks[n_acc] = next_tok;
    if (out_draft_n) *out_draft_n = n_draft;

    // 3. Roll back rejected target KV positions (`pos0 + 1 + n_acc .. end`) — instant 0 ms with n_rs_seq >= 16!
    if (n_acc < n_draft) {
        llama_memory_seq_rm(llama_get_memory(st->ctx), 0, pos0 + 1 + n_acc, -1);
    }
    // Keep exact KV token log synchronized for instant pv5_prefill_cached hits!
    st->kv_toks.resize((size_t)(pos0 + 1 + n_acc));
    st->kv_toks[(size_t)pos0] = cur_tok;
    for (int32_t i = 0; i < n_acc; ++i) {
        st->kv_toks[(size_t)(pos0 + 1 + i)] = out_toks[i];
    }
    // 4. Inject ONLY the `1 + n_acc` accepted target feature rows into `dft_ctx`!
    dspark_inject_rows(st, pos0, 1 + n_acc);
    return 1 + n_acc;
}

PV5_API int32_t pv5_decode_capture_hidden(
    void * handle,
    const int32_t * toks,
    int32_t M,
    int32_t pos0,
    void * dst_gpu_ptr,
    int32_t * out_last_tok
) {
    auto * st = static_cast<PV5Context *>(handle);
    if (M <= 0 || M > st->n_ubatch) return -1;
    st->capture_active = true;
    st->capture_expected_m = M;
    st->capture_dst_gpu = dst_gpu_ptr;
    st->captured_m = 0;
    st->captured_ok = false;

    llama_batch b = llama_batch_init(M, 0, 1);
    for (int32_t i = 0; i < M; ++i) {
        b.token[i] = toks[i];
        b.pos[i] = pos0 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i == M - 1) ? 1 : 0;
    }
    b.n_tokens = M;
    int rc = llama_decode(st->ctx, b);
    llama_batch_free(b);
    st->capture_active = false;
    if (rc != 0) return -100 - rc;

    if (pos0 >= 0) {
        st->kv_toks.resize((size_t)(pos0 + M));
        std::memcpy(st->kv_toks.data() + pos0, toks, (size_t)M * sizeof(int32_t));
    }
    llama_token last_tok = llama_get_sampled_token_ith(st->ctx, -1);
    if (out_last_tok) *out_last_tok = (int32_t)last_tok;
    return st->captured_ok ? 1 : -2;
}
