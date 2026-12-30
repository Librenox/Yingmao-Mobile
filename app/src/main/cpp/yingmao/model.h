// Модель Mur (GLA + GQA + RoPE + RMSNorm + SwiGLU + n-gram PLE) на CPU.
// CPU-бэкенд: пул потоков, AVX2+FMA (runtime dispatch), q8-весабольших матриц, fallback на f32/scalar.
#pragma once
#include <algorithm>
#include <cmath>
#include <list>
#include <memory>
#include <unordered_map>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu.h"
#include "murpack.h"
#include "vulkan_backend.h"

struct MurConfig {
    int vocab_size = 0, hidden_size = 0, num_hidden_layers = 0;
    int num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0;
    int intermediate_size = 0;
    int linear_attention_heads = 0, linear_head_dim = 0;
    int linear_conv_kernel = 4, linear_chunk_size = 64;
    int full_attention_interval = 4;
    double rope_theta = 1000000.0, rms_norm_eps = 1e-6, embedding_scale = 1.0;
    bool tie_word_embeddings = true;
    bool has_ple = false;
    int ple_max_n = 3, ple_heads = 8, ple_buckets = 65536, ple_dim = 16;
    bool is_moe = false;
    int moe_num_experts = 0, moe_top_k = 1, moe_intermediate_size = 0, moe_shared_intermediate_size = 0;

    static MurConfig from_json(const JVal& c) {
        MurConfig m;
        m.vocab_size = (int)c.at("vocab_size").i();
        m.hidden_size = (int)c.at("hidden_size").i();
        m.num_hidden_layers = (int)c.at("num_hidden_layers").i();
        m.num_attention_heads = (int)c.at("num_attention_heads").i();
        m.num_key_value_heads = (int)c.at("num_key_value_heads").i();
        m.head_dim = (int)c.at("head_dim").i();
        m.intermediate_size = (int)c.at("intermediate_size").i();
        m.linear_attention_heads = (int)c.at("linear_attention_heads").i();
        m.linear_head_dim = (int)c.at("linear_head_dim").i();
        if (c.has("linear_conv_kernel")) m.linear_conv_kernel = (int)c.at("linear_conv_kernel").i();
        if (c.has("linear_chunk_size")) m.linear_chunk_size = (int)c.at("linear_chunk_size").i();
        if (c.has("full_attention_interval")) m.full_attention_interval = (int)c.at("full_attention_interval").i();
        if (c.has("rope_theta")) m.rope_theta = c.at("rope_theta").d();
        if (c.has("rms_norm_eps")) m.rms_norm_eps = c.at("rms_norm_eps").d();
        if (c.has("embedding_scale")) m.embedding_scale = c.at("embedding_scale").d();
        if (c.has("tie_word_embeddings")) m.tie_word_embeddings = c.at("tie_word_embeddings").b;
        if (c.has("ffn_type") && c.at("ffn_type").s() == "moe") {
            m.is_moe = true;
            m.moe_num_experts = (int)c.at("moe_num_experts").i();
            m.moe_top_k = (int)c.at("moe_top_k").i();
            m.moe_intermediate_size = (int)c.at("moe_intermediate_size").i();
            if (c.has("moe_shared_intermediate_size")) m.moe_shared_intermediate_size = (int)c.at("moe_shared_intermediate_size").i();
        }
        if (c.has("ngram_ple") && c.at("ngram_ple").type == JVal::OBJ) {
            const JVal& p = c.at("ngram_ple");
            m.has_ple = true;
            m.ple_max_n = (int)p.at("max_n").i();
            m.ple_heads = (int)p.at("heads").i();
            m.ple_buckets = (int)p.at("buckets").i();
            m.ple_dim = (int)p.at("dim").i();
        }
        return m;
    }
};

struct MurWeights {
    ym::QMat embed;                 // [vocab, hidden] (эмбеддинг и lm_head, tied)
    std::vector<float> norm;        // [hidden]
    std::vector<float> ple_table;   // [heads*buckets, ple_dim]
    std::vector<float> ple_proj;    // [hidden, heads*ple_dim]

    struct Layer {
        bool is_full = false;
        float block_scale = 1.0f;
        std::vector<float> attn_norm, ffn_norm;
        ym::QMat wq, wk, wv, wo;
        std::vector<float> q_norm, k_norm;
        // linear:
        std::vector<float> gate_w, gate_b, conv_w, conv_b;
        // ffn (dense SwiGLU):
        ym::QMat w1, w3, w2;
        // ffn (MoE): роутер + эксперты (каждый — SwiGLU), опционально общий эксперт
        bool moe = false;
        bool experts_lazy = false;
        int layer_idx = -1;
        int n_experts = 0, top_k = 1;
        ym::QMat moe_gate;  // [E, D]
        struct Expert { ym::QMat w1, w3, w2; };
        std::vector<Expert> experts;
        bool has_shared = false;
        Expert shared;
        // Fusion (только GPU-путь): qkv = [wq; wk; wv], w13 = [w1; w3] — меньше dispatch-ей на токен.
        ym::QMat wqkv, w13;
    };
    std::vector<Layer> layers;
};

struct MurState {
    int pos = 0;
    // full-attention слои: KV-кэш [pos, n_kv, head_dim]
    std::vector<std::vector<float>> k_cache, v_cache;
    // linear слои: рекуррентное состояние [H, D, D] и хвост conv [3*H*D*(k-1)]
    std::vector<std::vector<float>> gla_state, conv_tail;
    std::vector<int> ple_tail;  // последние (max_n-1) токенов
};

typedef std::vector<std::vector<float>> Trace;

class MurModel {
public:
    MurConfig cfg;
    MurWeights w;
    int n_kv_cache = 0;
    Trace* trace = nullptr;

    // Настройки CPU-бэкенда (выставить до load()).
    int wbits = 8;           // 8 = q8, 4 = q4, 0 = f32 (режимы --q8/--q4/--f32)
    int threads = 0;         // 0 = авто (env YINGMAO_THREADS / число ядер, до 8)
    bool gpu = false;        // Vulkan-бэкенд для больших matvec (--gpu)
    bool gpu_full = false;   // полностью GPU-проход (все слои одним command buffer на токен, --gpu-full)
    // Ленивые эксперты MoE (потоковое чтение из mmap-файла, без загрузки всех экспертов в RAM/VRAM)
    const MurPack* mp_ptr = nullptr;
    std::unordered_map<std::string, std::shared_ptr<MurWeights::Layer::Expert>> exp_cache;
    std::list<std::string> exp_lru;
    size_t exp_cache_max = 64;
    size_t vram_budget_bytes = 0;  // YINGMAO_MOE_VRAM_MB: лимит VRAM под кэш экспертов MoE
    size_t vram_used_bytes = 0;

    static size_t qmat_bytes(const ym::QMat& m) {
        size_t b = (size_t)m.O * m.I;  // q8: 1 байт/вес
        b += (size_t)m.O * (m.I / 32) * sizeof(float);
        return b;
    }
    void free_expert_gpu(MurWeights::Layer::Expert& ex) {
        for (ym::QMat* m : {&ex.w1, &ex.w3, &ex.w2}) {
            if (m->gpu_id >= 0) {
                size_t b = qmat_bytes(*m);
                vk.free_mat(m->gpu_id);
                m->gpu_id = -1;
                vram_used_bytes = vram_used_bytes > b ? vram_used_bytes - b : 0;
            }
        }
    }
    void evict_expert_lru() {
        if (exp_lru.empty()) return;
        std::string old = exp_lru.front();
        exp_lru.pop_front();
        auto it = exp_cache.find(old);
        if (it != exp_cache.end()) {
            free_expert_gpu(*it->second);
            exp_cache.erase(it);
        }
    }

    MurWeights::Layer::Expert& get_lazy_expert(const std::string& prefix, int Ie, int D) {
        auto it = exp_cache.find(prefix);
        if (it != exp_cache.end()) {
            exp_lru.remove(prefix);
            exp_lru.push_back(prefix);
            return *it->second;
        }
        auto ex = std::make_shared<MurWeights::Layer::Expert>();
        auto make = [&](const std::string& name, int O, int I) {
            ym::QMat m;
            auto v = mp_ptr->q8_view(name);
            if (wbits == 8 && (I % 32) == 0 && v.valid && v.nb == (long long)O * (I / 32)) {
                std::vector<float> sc((size_t)v.nb);
                for (long long b = 0; b < v.nb; b++) sc[(size_t)b] = f16_to_f32(v.scales[b]);
                m.init_q8_view(v.q, v.scales, std::move(sc), O, I);
            } else {
                auto f = mp_ptr->get_f32(name);
                if ((long long)f.size() != (long long)O * I)
                    throw std::runtime_error("MoE: нет/неверный тензор " + name);
                if (wbits == 8 && (I % 32) == 0) m.init_q8(f.data(), O, I);
                else if (wbits == 4 && (I % 32) == 0) m.init_q4(f.data(), O, I);
                else m.init_f32(std::move(f), O, I);
            }
            return m;
        };
        ex->w1 = make(prefix + "w1.weight", Ie, D);
        ex->w3 = make(prefix + "w3.weight", Ie, D);
        ex->w2 = make(prefix + "w2.weight", D, Ie);
#if defined(YINGMAO_VULKAN)
        if (vk.ready() && vram_budget_bytes > 0 && wbits == 8) {
            size_t need = qmat_bytes(ex->w1) + qmat_bytes(ex->w3) + qmat_bytes(ex->w2);
            while (!exp_lru.empty() && vram_used_bytes + need > vram_budget_bytes) evict_expert_lru();
            if (vram_used_bytes + need <= vram_budget_bytes) {
                for (ym::QMat* m : {&ex->w1, &ex->w3, &ex->w2}) {
                    if (m->q_ext) {
                        m->gpu_id = vk.upload(*m);
                        if (m->gpu_id >= 0) vram_used_bytes += qmat_bytes(*m);
                    }
                }
            }
        }
#endif
        exp_cache[prefix] = ex;
        exp_lru.push_back(prefix);
        while (exp_cache.size() > exp_cache_max) evict_expert_lru();
        return *ex;
    }
    ym::CpuInfo cpu;
    ym::ThreadPool pool;
    ym::VkBackend vk;

    std::vector<float> req(const MurPack& mp, const std::string& name, size_t expect) const {
        auto v = mp.get_f32(name);
        if (v.size() != expect)
            throw std::runtime_error("тензор " + name + ": размер " + std::to_string(v.size()) + " != " + std::to_string(expect));
        return v;
    }

    ym::QMat req_mat(const MurPack& mp, const std::string& name, int O, int I, bool upload = true) {
        ym::QMat m;
        std::vector<int8_t> q8;
        std::vector<float> sc;
        if (wbits == 8 && (I % 32) == 0 && mp.get_q8(name, q8, sc)) {
            // .mur уже в q8_0 — берём веса как есть, без распаковки/переквантизации
            if ((long long)q8.size() != (long long)O * I) throw std::runtime_error("q8_0: размер не совпал с ожидаемым: " + name);
            m.init_q8_raw(std::move(q8), std::move(sc), O, I);
        } else {
            auto v = req(mp, name, (size_t)O * I);
            if (wbits == 8 && (I % 32) == 0) m.init_q8(v.data(), O, I);
            else if (wbits == 4 && (I % 32) == 0) m.init_q4(v.data(), O, I);
            else m.init_f32(std::move(v), O, I);
        }
#if defined(YINGMAO_VULKAN)
        if (upload && vk.ready()) m.gpu_id = vk.upload(m);
#else
        (void)upload;
#endif
        return m;
    }

    // Конкатенация матриц с одинаковым I по строкам (для GPU-fusion). Исходные матрицы освобождаются.
    ym::QMat fuse_mats(std::vector<ym::QMat*> ms) {
        ym::QMat out;
        int O = 0, I = ms[0]->I;
        for (auto* m : ms) O += m->O;
        out.O = O; out.I = I; out.mode = ms[0]->mode;
        if (out.mode == ym::WMode::Q8) {
            size_t total_rows = (size_t)O, nb = (size_t)I / 32;
            out.q.reserve(total_rows * I);
            out.scale.reserve(total_rows * nb);
            for (auto* m : ms) {
                out.q.insert(out.q.end(), m->q.begin(), m->q.end());
                out.scale.insert(out.scale.end(), m->scale.begin(), m->scale.end());
            }
        } else if (out.mode == ym::WMode::Q4) {
            for (auto* m : ms) {
                out.q4.insert(out.q4.end(), m->q4.begin(), m->q4.end());
                out.scale.insert(out.scale.end(), m->scale.begin(), m->scale.end());
            }
        } else {
            out.f.reserve((size_t)O * I);
            for (auto* m : ms) out.f.insert(out.f.end(), m->f.begin(), m->f.end());
        }
        for (auto* m : ms) *m = ym::QMat();
#if defined(YINGMAO_VULKAN)
        if (vk.ready()) out.gpu_id = vk.upload(out);
#endif
        return out;
    }

    void mul(float* y, const ym::QMat& W, const float* x) {
#if defined(YINGMAO_VULKAN)
        if (vk.ready() && W.gpu_id >= 0) {
            vk.matvec(y, W.gpu_id, x);
            return;
        }
#endif
        ym::matvec_q(y, W, x, pool, ym::kernels());
    }

    // ------------------------- полностью GPU-проход -------------------------
    struct GpuLayer {
        int aux = -1, kc = -1, vc = -1, state = -1, tail = -1, gate_mat = -1, gate_pipe = 0;
        uint32_t attn_off = 0, ffn_off = 0, qn_off = 0, kn_off = 0, convw_off = 0, convb_off = 0, gb_off = 0, bs_off = 0;
    };
    std::vector<GpuLayer> gl_;
    int g_x = -1, g_norm = -1, g_x1 = -1, g_ao = -1, g_ab = -1, g_qkv = -1, g_conv = -1, g_gate = -1, g_final_w = -1;
    int g_hout = -1, g_logits = -1, g_lout = -1, g_h = -1;
    int g_max_ctx = 8192;
    bool gpu_full_ready = false;
    bool g_logits_ready = false;

    void build_gpu_full() {
        const MurConfig& c = cfg;
        const int D = c.hidden_size, L = c.num_hidden_layers, I = c.intermediate_size;
        const int H = c.num_attention_heads, KV = c.num_key_value_heads, hd = c.head_dim;
        const int Hl = c.linear_attention_heads, hdl = c.linear_head_dim, k = c.linear_conv_kernel;
        const int HD = Hl * hdl, C = 3 * HD;
        if (hd != 64 || hdl != 64) throw std::runtime_error("gpu-full: поддержка только head_dim=64");
        const char* ce = std::getenv("YINGMAO_CTX");
        g_max_ctx = (ce && *ce) ? std::atoi(ce) : 8192;
        if (g_max_ctx < 8) g_max_ctx = 8;
        if (g_max_ctx > 32768) g_max_ctx = 32768;
        g_x = vk.create_raw((size_t)D * 4, true);
        g_norm = vk.create_raw((size_t)D * 4, false);
        g_x1 = vk.create_raw((size_t)D * 4, false);
        g_ao = vk.create_raw((size_t)std::max(H * hd, HD) * 4, false);
        g_ab = vk.create_raw((size_t)2 * I * 4, false);
        g_qkv = vk.create_raw((size_t)std::max((H + 2 * KV) * hd, C) * 4, false);
        g_conv = vk.create_raw((size_t)C * 4, false);
        g_gate = vk.create_raw((size_t)Hl * 4, false);
        g_final_w = vk.create_raw((size_t)D * 4, false);
        vk.upload_raw(g_final_w, w.norm.data(), (size_t)D * 4);
        g_hout = vk.create_raw((size_t)D * 4, true);
        g_h = vk.create_raw((size_t)D * 4, true);
        g_logits = vk.create_raw((size_t)c.vocab_size * 4, false);
        g_lout = vk.create_raw((size_t)c.vocab_size * 4, true);
        gl_.assign(L, GpuLayer());
        std::vector<int> zero_ids;
        for (int i = 0; i < L; i++) {
            auto& l = w.layers[i];
            auto& g = gl_[i];
            std::vector<float> aux;
            auto push = [&](const std::vector<float>& v) -> uint32_t {
                uint32_t off = (uint32_t)aux.size();
                aux.insert(aux.end(), v.begin(), v.end());
                return off;
            };
            g.attn_off = push(l.attn_norm);
            g.ffn_off = push(l.ffn_norm);
            if (l.is_full) {
                g.qn_off = push(l.q_norm);
                g.kn_off = push(l.k_norm);
                g.bs_off = push({l.block_scale});
                g.kc = vk.create_raw((size_t)g_max_ctx * KV * hd * 4, false);
                g.vc = vk.create_raw((size_t)g_max_ctx * KV * hd * 4, false);
            } else {
                g.convw_off = push(l.conv_w);
                g.convb_off = push(l.conv_b);
                g.qn_off = push(l.q_norm);
                g.kn_off = push(l.k_norm);
                g.gb_off = push(l.gate_b);
                g.bs_off = push({l.block_scale});
                g.state = vk.create_raw((size_t)Hl * hdl * hdl * 4, false);
                g.tail = vk.create_raw((size_t)C * (k - 1) * 4, false);
                zero_ids.push_back(g.state);
                zero_ids.push_back(g.tail);
                ym::QMat gm;
                if (wbits == 8 && (D % 32) == 0) gm.init_q8(l.gate_w.data(), Hl, D);
                else if (wbits == 4 && (D % 32) == 0) gm.init_q4(l.gate_w.data(), Hl, D);
                else gm.init_f32(std::vector<float>(l.gate_w), Hl, D);
                g.gate_mat = vk.upload(gm);
                g.gate_pipe = gm.mode == ym::WMode::Q8 ? ym::P_Q8 : (gm.mode == ym::WMode::Q4 ? ym::P_Q4 : ym::P_F32);
            }
            g.aux = vk.create_raw(aux.size() * 4, false);
            vk.upload_raw(g.aux, aux.data(), aux.size() * 4);
        }
        (void)zero_ids;
        gpu_full_ready = true;
    }

    struct PcRms { uint32_t woff, D; float eps, pad; };
    struct PcAdd { uint32_t D, pad; };
    struct PcSilu { uint32_t I, pad; };
    struct PcFinal { uint32_t D, bsoff; };
    struct PcQk { uint32_t H, KV, hd, pos; float theta; uint32_t qnoff, knoff; float eps; };
    struct PcAttn { uint32_t H, KV, hd, rep, T; float scale; uint32_t pad0, pad1; };
    struct PcConv { uint32_t HD, hd, k, cwoff, cboff, pad0, pad1, pad2; };
    struct PcGla { uint32_t hd, qnoff, knoff, gboff; float scale, eps; uint32_t HD, pad1; };
    struct PcMat { uint32_t O, I, nb, pad; };

    void gpu_mat(const ym::QMat& W, int xbuf, int ybuf) {
        int pipe = W.mode == ym::WMode::Q8 ? ym::P_Q8 : (W.mode == ym::WMode::Q4 ? ym::P_Q4 : ym::P_F32);
        PcMat pc{(uint32_t)W.O, (uint32_t)W.I, (uint32_t)(W.I / 32), 0};
        vk.frame_dispatch(pipe, {vk.mat_w(W.gpu_id), vk.mat_s(W.gpu_id), vk.raw_b(xbuf), vk.raw_b(ybuf)},
                          &pc, sizeof(pc), (uint32_t)W.O);
    }
    void gpu_rms(int inbuf, int wbuf, uint32_t woff, int outbuf, uint32_t D) {
        PcRms pc{woff, D, (float)cfg.rms_norm_eps, 0};
        vk.frame_dispatch(ym::P_RMS, {vk.raw_b(inbuf), vk.raw_b(wbuf), vk.raw_b(outbuf)}, &pc, sizeof(pc), 1);
    }

    void forward_token_gpu(int token, MurState& st, float* out_hidden) {
        if (!gpu_full_ready) throw std::runtime_error("gpu-full не инициализирован");
        if (st.pos >= g_max_ctx) throw std::runtime_error("контекст превысил лимит gpu-full (" + std::to_string(g_max_ctx) + ")");
        const MurConfig& c = cfg;
        const int D = c.hidden_size, I = c.intermediate_size, L = c.num_hidden_layers;
        const int H = c.num_attention_heads, KV = c.num_key_value_heads, hd = c.head_dim;
        const int Hl = c.linear_attention_heads, hdl = c.linear_head_dim, kk = c.linear_conv_kernel;
        const int HD = Hl * hdl, C = 3 * HD;
        if (st.pos == 0) {
            std::vector<int> z;
            for (auto& g : gl_) { if (g.state >= 0) z.push_back(g.state); if (g.tail >= 0) z.push_back(g.tail); }
            vk.fill_zero(z);
        }
        // эмбеддинг + PLE (CPU, как в обычном пути)
        std::vector<float> x(D, 0.0f);
        w.embed.row_to_f32(token, x.data());
        if (c.embedding_scale != 1.0) {
            float es = (float)c.embedding_scale;
            for (int d = 0; d < D; d++) x[d] *= es;
        }
        if (c.has_ple) {
            int m = c.ple_max_n - 1;
            std::vector<int> ids(m + 1);
            for (int q = 0; q < m; q++) ids[q] = st.ple_tail.empty() ? 0 : st.ple_tail[q];
            ids[m] = token;
            int fd = c.ple_heads * c.ple_dim;
            std::vector<float> flat(fd, 0.0f);
            for (int n = 2; n <= c.ple_max_n; n++) {
                int start = c.ple_max_n - 1 - (n - 1);
                for (int head = 0; head < c.ple_heads; head++) {
                    long long hh = 0;
                    long long n_seed = (long long)n * 104729 + 3;
                    long long head_seed = (long long)head * 7919 + 17;
                    for (int pos = 0; pos < n; pos++) {
                        long long tok = ids[start + pos];
                        hh = (hh * 1000003LL + tok + n_seed + head_seed) % c.ple_buckets;
                    }
                    long long idx = (long long)head * c.ple_buckets + hh;
                    const float* trow = &w.ple_table[(size_t)idx * c.ple_dim];
                    float* frow = &flat[head * c.ple_dim];
                    for (int d = 0; d < c.ple_dim; d++) frow[d] += trow[d];
                }
            }
            std::vector<float> pl(D);
            matvec_f32(pl.data(), w.ple_proj.data(), flat.data(), D, fd);
            for (int d = 0; d < D; d++) x[d] += pl[d];
            if (!st.ple_tail.empty()) {
                for (int q = 0; q + 1 < (int)st.ple_tail.size(); q++) st.ple_tail[q] = st.ple_tail[q + 1];
                st.ple_tail.back() = token;
            }
        }
        if (trace) trace->push_back(x);
        std::vector<float> lastx = x;
        vk.upload_raw(g_x, x.data(), (size_t)D * 4);
        const char* dbg_dir = std::getenv("YM_DBG_DUMP");
        std::vector<float> tmp_dbg(2 * I);
        auto dbg_dump = [&](const char* name, int rawid, size_t n) {
            if (!dbg_dir) return;
            vk.download_raw(rawid, tmp_dbg.data(), n * 4);
            std::string fn = std::string(dbg_dir) + "/" + name + ".bin";
            FILE* f = std::fopen(fn.c_str(), "wb");
            if (f) { std::fwrite(tmp_dbg.data(), 4, n, f); std::fclose(f); }
        };
        vk.frame_begin();
        const float inv_sqrt_hd = 1.0f / std::sqrt((float)hd);
        const int rep = H / KV;
        for (int li = 0; li < L; li++) {
            const auto& l = w.layers[li];
            const auto& g = gl_[li];
            if (l.block_scale == 0.0f) {
                // слой-заглушка: выход x_new = x + (attn+f)*0 = x — пропускаем целиком
                if (trace) trace->push_back(lastx);
                continue;
            }
            gpu_rms(g_x, g.aux, g.attn_off, g_norm, D);
            if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_normed", g_norm, D); vk.frame_begin(); }
            gpu_mat(l.wqkv, g_norm, g_qkv);
            if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_qkv", g_qkv, 3 * HD); vk.frame_begin(); }
            if (l.is_full) {
                PcQk qk{(uint32_t)H, (uint32_t)KV, (uint32_t)hd, (uint32_t)st.pos, (float)c.rope_theta,
                        g.qn_off, g.kn_off, (float)c.rms_norm_eps};
                vk.frame_dispatch(ym::P_QK, {vk.raw_b(g_qkv), vk.raw_b(g.aux), vk.raw_b(g.kc), vk.raw_b(g.vc)},
                                  &qk, sizeof(qk), (uint32_t)(H + KV));
                PcAttn at{(uint32_t)H, (uint32_t)KV, (uint32_t)hd, (uint32_t)rep, (uint32_t)(st.pos + 1),
                          inv_sqrt_hd, 0, 0};
                vk.frame_dispatch(ym::P_ATTN, {vk.raw_b(g_qkv), vk.raw_b(g.kc), vk.raw_b(g.vc), vk.raw_b(g_ao)},
                                  &at, sizeof(at), (uint32_t)H);
                gpu_mat(l.wo, g_ao, g_norm);  // attn_out -> g_norm (normed больше не нужен)
                PcAdd pa{(uint32_t)D, 0};
                vk.frame_dispatch(ym::P_ADD, {vk.raw_b(g_x), vk.raw_b(g_norm), vk.raw_b(g_x1), vk.raw_b(g_ao)}, &pa, sizeof(pa),
                                  (D + 255) / 256);
                gpu_rms(g_x1, g.aux, g.ffn_off, g_norm, D);
            } else {
                PcConv pc{(uint32_t)HD, (uint32_t)hdl, (uint32_t)kk, g.convw_off, g.convb_off, 0, 0, 0};
                vk.frame_dispatch(ym::P_CONV, {vk.raw_b(g_qkv), vk.raw_b(g.aux), vk.raw_b(g_conv), vk.raw_b(g.tail)},
                                  &pc, sizeof(pc), ((uint32_t)C + 255) / 256);
                if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_conv", g_conv, (size_t)C); vk.frame_begin(); }
                // gate_proj: g_norm (D) -> g_gate (Hl)
                {
                    PcMat pm{(uint32_t)Hl, (uint32_t)D, (uint32_t)(D / 32), 0};
                    vk.frame_dispatch(g.gate_pipe,
                                      {vk.mat_w(g.gate_mat), vk.mat_s(g.gate_mat), vk.raw_b(g_norm), vk.raw_b(g_gate)},
                                      &pm, sizeof(pm), (uint32_t)Hl);
                }
                if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_gate", g_gate, (size_t)Hl); vk.frame_begin(); }
                PcGla pg{(uint32_t)hdl, g.qn_off, g.kn_off, g.gb_off, inv_sqrt_hd, (float)c.rms_norm_eps, (uint32_t)HD, 0};
                vk.frame_dispatch(ym::P_GLA, {vk.raw_b(g_conv), vk.raw_b(g.aux), vk.raw_b(g_gate),
                                              vk.raw_b(g.state), vk.raw_b(g_ao)}, &pg, sizeof(pg), (uint32_t)Hl);
                if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_gla", g_ao, (size_t)HD); vk.frame_begin(); }
                gpu_mat(l.wo, g_ao, g_norm);
                if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_wo", g_norm, (size_t)D); vk.frame_begin(); }
                PcAdd pa{(uint32_t)D, 0};
                vk.frame_dispatch(ym::P_ADD, {vk.raw_b(g_x), vk.raw_b(g_norm), vk.raw_b(g_x1), vk.raw_b(g_ao)}, &pa, sizeof(pa),
                                  (D + 255) / 256);
                gpu_rms(g_x1, g.aux, g.ffn_off, g_norm, D);
            }
            if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_ffn_norm", g_norm, (size_t)D); dbg_dump("l0_x1", g_x1, (size_t)D); vk.frame_begin(); }
            gpu_mat(l.w13, g_norm, g_ab);
            if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_ab", g_ab, (size_t)2 * I); vk.frame_begin(); }
            {
                PcSilu ps{(uint32_t)I, 0};
                vk.frame_dispatch(ym::P_SILU, {vk.raw_b(g_ab)}, &ps, sizeof(ps), ((uint32_t)I + 255) / 256);
            }
            if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_silu", g_ab, (size_t)I); vk.frame_begin(); }
            gpu_mat(l.w2, g_ab, g_x1);  // f -> g_x1 (D)
            if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_f", g_x1, (size_t)D); vk.frame_begin(); }
            {
                PcFinal pf{(uint32_t)D, g.bs_off};
                vk.frame_dispatch(ym::P_FINAL, {vk.raw_b(g_x), vk.raw_b(g_ao), vk.raw_b(g_x1), vk.raw_b(g.aux)},
                                  &pf, sizeof(pf), (D + 255) / 256);
            }
            if (li == 0 && dbg_dir) { vk.frame_end(); dbg_dump("l0_final", g_x, (size_t)D); vk.frame_begin(); }
            if (trace) {
                vk.frame_end();
                vk.download_raw(g_x, lastx.data(), (size_t)D * 4);
                trace->push_back(lastx);
                vk.frame_begin();
            }
        }
        // финальная норма
        {
            PcRms pc{0, (uint32_t)D, (float)c.rms_norm_eps, 0};
            vk.frame_dispatch(ym::P_RMS, {vk.raw_b(g_x), vk.raw_b(g_final_w), vk.raw_b(g_norm)}, &pc, sizeof(pc), 1);
        }
        vk.copy_raw(g_hout, g_norm, (size_t)D * 4);
        // логиты считаем в том же command buffer, чтобы не делать второй submit на токен
        gpu_mat(w.embed, g_norm, g_logits);
        vk.copy_raw(g_lout, g_logits, (size_t)c.vocab_size * 4);
        vk.frame_end();
        st.pos++;
        g_logits_ready = true;
        if (out_hidden) vk.read_host_raw(g_hout, out_hidden, (size_t)D * 4);
    }

    void load(const MurPack& mp) {
        cpu = ym::detect_cpu();
        if (threads > 0) cpu.threads = threads;
        ym::kernels().init(cpu);
        pool.init(cpu.threads - 1);
#if defined(YINGMAO_VULKAN)
        if (gpu) {
            std::string err;
            if (!vk.init(err)) throw std::runtime_error("Vulkan: " + err);
        }
#endif

        cfg = MurConfig::from_json(mp.header.at("config"));
        mp_ptr = &mp;
        bool lazy_moe = false;
        if (cfg.is_moe) {
            const char* le = std::getenv("YINGMAO_LAZY_MOE");
            lazy_moe = (le && *le && *le != '0') || mp.data_size() > (2ULL << 30);
            const char* ce = std::getenv("YINGMAO_MOE_CACHE");
            if (ce && *ce) exp_cache_max = (size_t)std::max(1, std::atoi(ce));
            const char* ve = std::getenv("YINGMAO_MOE_VRAM_MB");
            if (ve && *ve) vram_budget_bytes = (size_t)std::max(0, std::atoi(ve)) * 1024ULL * 1024ULL;
        }
        int D = cfg.hidden_size, V = cfg.vocab_size, L = cfg.num_hidden_layers;
        w.embed = req_mat(mp, "model.embed_tokens.weight", V, D);
        w.norm = req(mp, "model.norm.weight", (size_t)D);
        if (cfg.has_ple) {
            w.ple_table = req(mp, "model.ngram_ple.table.weight", (size_t)cfg.ple_heads * cfg.ple_buckets * cfg.ple_dim);
            w.ple_proj = req(mp, "model.ngram_ple.proj.weight", (size_t)D * cfg.ple_heads * cfg.ple_dim);
        }
        w.layers.assign(L, MurWeights::Layer());
        const bool use_gpu = vk.ready() && vk.device_ready();
        for (int i = 0; i < L; i++) {
            std::string p = "model.layers." + std::to_string(i) + ".";
            auto& l = w.layers[i];
            l.is_full = (i % std::max(1, cfg.full_attention_interval)) == (std::max(1, cfg.full_attention_interval) - 1);
            l.attn_norm = req(mp, p + "attn_norm.weight", (size_t)D);
            l.ffn_norm = req(mp, p + "ffn_norm.weight", (size_t)D);
            auto bs = mp.get_f32(p + "block_scale");
            l.block_scale = bs.empty() ? 1.0f : bs[0];
            if (l.is_full) {
                int H = cfg.num_attention_heads, KV = cfg.num_key_value_heads, hd = cfg.head_dim;
                l.wq = req_mat(mp, p + "attn.q_proj.weight", H * hd, D, !use_gpu);
                l.wk = req_mat(mp, p + "attn.k_proj.weight", KV * hd, D, !use_gpu);
                l.wv = req_mat(mp, p + "attn.v_proj.weight", KV * hd, D, !use_gpu);
                l.wo = req_mat(mp, p + "attn.o_proj.weight", D, H * hd);
                l.q_norm = req(mp, p + "attn.q_norm.weight", (size_t)hd);
                l.k_norm = req(mp, p + "attn.k_norm.weight", (size_t)hd);
            } else {
                int H = cfg.linear_attention_heads, hd = cfg.linear_head_dim, k = cfg.linear_conv_kernel;
                l.wq = req_mat(mp, p + "attn.q_proj.weight", H * hd, D, !use_gpu);
                l.wk = req_mat(mp, p + "attn.k_proj.weight", H * hd, D, !use_gpu);
                l.wv = req_mat(mp, p + "attn.v_proj.weight", H * hd, D, !use_gpu);
                l.wo = req_mat(mp, p + "attn.o_proj.weight", D, H * hd);
                l.gate_w = req(mp, p + "attn.gate_proj.weight", (size_t)H * D);
                l.gate_b = req(mp, p + "attn.gate_proj.bias", (size_t)H);
                l.conv_w = req(mp, p + "attn.conv.weight", (size_t)3 * H * hd * k);
                l.conv_b = req(mp, p + "attn.conv.bias", (size_t)3 * H * hd);
                l.q_norm = req(mp, p + "attn.q_norm.weight", (size_t)hd);
                l.k_norm = req(mp, p + "attn.k_norm.weight", (size_t)hd);
            }
            int I = cfg.intermediate_size;
            if (cfg.is_moe) {
                l.moe = true;
                l.layer_idx = i;
                l.n_experts = cfg.moe_num_experts;
                l.top_k = cfg.moe_top_k;
                int Ie = cfg.moe_intermediate_size;
                l.moe_gate = req_mat(mp, p + "ffn.gate.weight", l.n_experts, D);
                l.experts_lazy = lazy_moe;
                if (!lazy_moe) {
                    l.experts.resize(l.n_experts);
                    for (int e = 0; e < l.n_experts; e++) {
                        std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                        auto& ex = l.experts[e];
                        ex.w1 = req_mat(mp, ep + "w1.weight", Ie, D);
                        ex.w3 = req_mat(mp, ep + "w3.weight", Ie, D);
                        ex.w2 = req_mat(mp, ep + "w2.weight", D, Ie);
                    }
                }
                if (cfg.moe_shared_intermediate_size > 0 && mp.find(p + "ffn.shared.w1.weight")) {
                    int Is = cfg.moe_shared_intermediate_size;
                    l.has_shared = true;
                    if (!lazy_moe) {
                        l.shared.w1 = req_mat(mp, p + "ffn.shared.w1.weight", Is, D);
                        l.shared.w3 = req_mat(mp, p + "ffn.shared.w3.weight", Is, D);
                        l.shared.w2 = req_mat(mp, p + "ffn.shared.w2.weight", D, Is);
                    }
                }
                I = 0;
            } else {
                l.w1 = req_mat(mp, p + "ffn.w1.weight", I, D, !use_gpu);
                l.w3 = req_mat(mp, p + "ffn.w3.weight", I, D, !use_gpu);
                l.w2 = req_mat(mp, p + "ffn.w2.weight", D, I);
            }
            if (use_gpu) {
                l.wqkv = fuse_mats({&l.wq, &l.wk, &l.wv});
                if (!l.moe) l.w13 = fuse_mats({&l.w1, &l.w3});
            }
        }
#if defined(YINGMAO_VULKAN)
        if (use_gpu && gpu_full) {
            if (cfg.is_moe) std::fprintf(stderr, "[GPU] MoE: full-GPU проход пока не поддержан, работаю гибридом (matvec экспертов на GPU)\n");
            else build_gpu_full();
        }
#endif
    }

    MurState new_state() const {
        MurState s;
        s.k_cache.resize(cfg.num_hidden_layers);
        s.v_cache.resize(cfg.num_hidden_layers);
        s.gla_state.resize(cfg.num_hidden_layers);
        s.conv_tail.resize(cfg.num_hidden_layers);
        for (int i = 0; i < cfg.num_hidden_layers; i++) {
            const auto& l = w.layers[i];
            if (!l.is_full) {
                int H = cfg.linear_attention_heads, hd = cfg.linear_head_dim, k = cfg.linear_conv_kernel;
                s.gla_state[i].assign((size_t)H * hd * hd, 0.0f);
                s.conv_tail[i].assign((size_t)3 * H * hd * (k - 1), 0.0f);
            }
        }
        s.ple_tail.assign(std::max(0, cfg.ple_max_n - 1), 0);
        return s;
    }

    static void rmsnorm(std::vector<float>& out, const float* x, const float* weight, int D, double eps) {
        double ss = 0.0;
        for (int i = 0; i < D; i++) ss += (double)x[i] * x[i];
        float r = (float)(1.0 / std::sqrt(ss / D + eps));
        out.resize(D);
        for (int i = 0; i < D; i++) out[i] = x[i] * r * weight[i];
    }
    static void rmsnorm_inplace(float* x, const float* weight, int D, double eps) {
        double ss = 0.0;
        for (int i = 0; i < D; i++) ss += (double)x[i] * x[i];
        float r = (float)(1.0 / std::sqrt(ss / D + eps));
        for (int i = 0; i < D; i++) x[i] = x[i] * r * weight[i];
    }
    // Малое f32-матвек (gate_proj, ple_proj): y[o] = sum_i W[o*I+i] * x[i]
    void matvec_f32(float* y, const float* W, const float* x, int O, int I) const {
        const auto& k = ym::kernels();
        for (int o = 0; o < O; o++) y[o] = k.dot_f32(W + (size_t)o * I, x, I);
    }
    static float silu(float x) { return x / (1.0f + std::exp(-x)); }
    static float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
    static float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f)); }

    // Батчевый префилл (dense, CPU matvec с 4-токенным q8-ядром): обрабатывает промпт за один проход по весам.
    // Полностью эквивалентен последовательности forward_token, но в разы быстрее на длинных промптах.
    void forward_prefill(const std::vector<int>& toks, MurState& st, float* last_hidden) {
        const MurConfig& c = cfg;
        const int D = c.hidden_size, L = c.num_hidden_layers, T = (int)toks.size();
        if (T <= 0) return;
        const auto& kk = ym::kernels();
        const ym::ThreadPool& pool_const = pool;
        (void)pool_const;
        // --- эмбеддинг + PLE (последовательно: PLE зависит от хвоста токенов) ---
        std::vector<float> X((size_t)T * D);
        for (int t = 0; t < T; t++) {
            int token = toks[t];
            float* xr = &X[(size_t)t * D];
            w.embed.row_to_f32(token, xr);
            if (c.embedding_scale != 1.0f) {
                float es = (float)c.embedding_scale;
                for (int d = 0; d < D; d++) xr[d] *= es;
            }
            if (c.has_ple) {
                int m = c.ple_max_n - 1;
                std::vector<int> ids(m + 1);
                for (int q = 0; q < m; q++) ids[q] = st.ple_tail.empty() ? 0 : st.ple_tail[q];
                ids[m] = token;
                int fd = c.ple_heads * c.ple_dim;
                std::vector<float> flat(fd, 0.0f);
                for (int n = 2; n <= c.ple_max_n; n++) {
                    int start = c.ple_max_n - 1 - (n - 1);
                    for (int head = 0; head < c.ple_heads; head++) {
                        long long hh = 0;
                        long long n_seed = (long long)n * 104729 + 3;
                        long long head_seed = (long long)head * 7919 + 17;
                        for (int pos = 0; pos < n; pos++) {
                            long long tok = ids[start + pos];
                            hh = (hh * 1000003LL + tok + n_seed + head_seed) % c.ple_buckets;
                        }
                        long long idx = (long long)head * c.ple_buckets + hh;
                        const float* trow = &w.ple_table[(size_t)idx * c.ple_dim];
                        float* frow = &flat[head * c.ple_dim];
                        for (int d = 0; d < c.ple_dim; d++) frow[d] += trow[d];
                    }
                }
                std::vector<float> pl(D);
                matvec_f32(pl.data(), w.ple_proj.data(), flat.data(), D, fd);
                for (int d = 0; d < D; d++) xr[d] += pl[d];
                if (!st.ple_tail.empty()) {
                    for (int q = 0; q + 1 < (int)st.ple_tail.size(); q++) st.ple_tail[q] = st.ple_tail[q + 1];
                    st.ple_tail.back() = token;
                }
            }
            if (trace) trace->push_back(std::vector<float>(xr, xr + D));
        }
        const int pos0 = st.pos;
        const int half = c.head_dim / 2;
        std::vector<float> rope_cos((size_t)T * half), rope_sin((size_t)T * half);
        for (int t = 0; t < T; t++) {
            int pos = pos0 + t;
            for (int j = 0; j < half; j++) {
                double inv = 1.0 / std::pow(c.rope_theta, (2.0 * j) / c.head_dim);
                double ang = pos * inv;
                rope_cos[(size_t)t * half + j] = (float)std::cos(ang);
                rope_sin[(size_t)t * half + j] = (float)std::sin(ang);
            }
        }
        std::vector<float> NORM((size_t)T * D), ATTNO((size_t)T * D), X1((size_t)T * D), FF((size_t)T * D);
        auto norm_rows = [&](const std::vector<float>& in, const float* wgt, std::vector<float>& out) {
            for (int t = 0; t < T; t++) rmsnorm_inplace(out.data() + (size_t)t * D, wgt, D, c.rms_norm_eps);
            (void)in;
        };
        for (int li = 0; li < L; li++) {
            const auto& l = w.layers[li];
            // NORM = rmsnorm(X, attn_norm)
            std::vector<float> ntmp(D);
            for (int t = 0; t < T; t++) {
                rmsnorm(ntmp, &X[(size_t)t * D], l.attn_norm.data(), D, c.rms_norm_eps);
                std::memcpy(&NORM[(size_t)t * D], ntmp.data(), (size_t)D * 4);
            }
            const bool use_fused = !l.wqkv.q.empty() || !l.wqkv.f.empty() || !l.wqkv.q4.empty();
            if (l.is_full) {
                const int H = c.num_attention_heads, KV = c.num_key_value_heads, hd = c.head_dim;
                const int Hhd = H * hd, KVhd = KV * hd, rep = H / KV;
                std::vector<float> QKV;
                std::vector<float> Q, K, V;
                if (use_fused) {
                    int O = Hhd + 2 * KVhd;
                    QKV.resize((size_t)T * O);
                    ym::matvec_q_batch(QKV.data(), l.wqkv, NORM.data(), T, pool, kk);
                } else {
                    Q.resize((size_t)T * Hhd); K.resize((size_t)T * KVhd); V.resize((size_t)T * KVhd);
                    ym::matvec_q_batch(Q.data(), l.wq, NORM.data(), T, pool, kk);
                    ym::matvec_q_batch(K.data(), l.wk, NORM.data(), T, pool, kk);
                    ym::matvec_q_batch(V.data(), l.wv, NORM.data(), T, pool, kk);
                }
                auto& kc = st.k_cache[li];
                auto& vc = st.v_cache[li];
                int stride = KVhd;
                kc.resize((size_t)(pos0 + T) * stride);
                vc.resize((size_t)(pos0 + T) * stride);
                // QK-norm + RoPE + запись KV
                for (int t = 0; t < T; t++) {
                    float* q; const float* k; const float* v;
                    if (use_fused) {
                        int O = Hhd + 2 * KVhd;
                        float* row = &QKV[(size_t)t * O];
                        q = row; k = row + Hhd; v = row + Hhd + KVhd;
                    } else {
                        q = &Q[(size_t)t * Hhd]; k = &K[(size_t)t * KVhd]; v = &V[(size_t)t * KVhd];
                    }
                    for (int h = 0; h < H; h++) rmsnorm_inplace(q + h * hd, l.q_norm.data(), hd, c.rms_norm_eps);
                    for (int h = 0; h < KV; h++) rmsnorm_inplace(const_cast<float*>(k) + h * KVhd / KV, l.k_norm.data(), hd, c.rms_norm_eps);
                    auto rope_apply = [&](float* p) {
                        for (int j = 0; j < half; j++) {
                            float x1 = p[2 * j], x2 = p[2 * j + 1];
                            float cc = rope_cos[(size_t)t * half + j], ss = rope_sin[(size_t)t * half + j];
                            p[2 * j] = x1 * cc - x2 * ss;
                            p[2 * j + 1] = x1 * ss + x2 * cc;
                        }
                    };
                    for (int h = 0; h < H; h++) rope_apply(q + h * hd);
                    for (int h = 0; h < KV; h++) rope_apply(const_cast<float*>(k) + h * hd);
                    std::memcpy(&kc[(size_t)(pos0 + t) * stride], k, (size_t)KVhd * 4);
                    std::memcpy(&vc[(size_t)(pos0 + t) * stride], v, (size_t)KVhd * 4);
                }
                // причинное внимание для каждого (t, h)
                const int HD = H * hd;
                std::vector<float>& AO = ATTNO;
                for (int t = 0; t < T; t++) std::memset(&AO[(size_t)t * D], 0, 0);
                std::vector<float> AObuf((size_t)T * HD, 0.0f);
                const float scale = 1.0f / std::sqrt((float)hd);
                auto do_th = [&](int task) {
                    int t = task / H, h = task % H;
                    int kvh = h / rep;
                    int len = pos0 + t + 1;
                    const float* qh;
                    if (use_fused) {
                        int O = Hhd + 2 * KVhd;
                        qh = &QKV[(size_t)t * O + h * hd];
                    } else qh = &Q[(size_t)t * Hhd + h * hd];
                    std::vector<float> sc(len);
                    float mx = -1e30f;
                    for (int p = 0; p < len; p++) {
                        const float* kp = &kc[(size_t)p * stride + (size_t)kvh * hd];
                        float s = 0.0f;
                        for (int d = 0; d < hd; d++) s += qh[d] * kp[d];
                        s *= scale;
                        sc[p] = s;
                        if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (int p = 0; p < len; p++) { sc[p] = std::exp(sc[p] - mx); sum += sc[p]; }
                    float inv = 1.0f / sum;
                    float* outh = &AObuf[(size_t)t * HD + h * hd];
                    for (int p = 0; p < len; p++) {
                        float a = sc[p] * inv;
                        const float* vp = &vc[(size_t)p * stride + (size_t)kvh * hd];
                        for (int d = 0; d < hd; d++) outh[d] += a * vp[d];
                    }
                };
                if (T * H > 4 && pool.size() > 0) pool.run(T * H, do_th);
                else for (int task = 0; task < T * H; task++) do_th(task);
                // attn_out = wo @ AObuf -> ATTNO
                ym::matvec_q_batch(ATTNO.data(), l.wo, AObuf.data(), T, pool, kk);
            } else {
                const int H = c.linear_attention_heads, hd = c.linear_head_dim, kcv = c.linear_conv_kernel;
                const int HD = H * hd, C = 3 * HD;
                std::vector<float> QKV;
                if (use_fused) {
                    QKV.resize((size_t)T * C);
                    ym::matvec_q_batch(QKV.data(), l.wqkv, NORM.data(), T, pool, kk);
                } else {
                    QKV.resize((size_t)T * C);
                    std::vector<float> Q((size_t)T * HD), K((size_t)T * HD), V((size_t)T * HD);
                    ym::matvec_q_batch(Q.data(), l.wq, NORM.data(), T, pool, kk);
                    ym::matvec_q_batch(K.data(), l.wk, NORM.data(), T, pool, kk);
                    ym::matvec_q_batch(V.data(), l.wv, NORM.data(), T, pool, kk);
                    for (int t = 0; t < T; t++) {
                        std::memcpy(&QKV[(size_t)t * C], &Q[(size_t)t * HD], (size_t)HD * 4);
                        std::memcpy(&QKV[(size_t)t * C + HD], &K[(size_t)t * HD], (size_t)HD * 4);
                        std::memcpy(&QKV[(size_t)t * C + 2 * HD], &V[(size_t)t * HD], (size_t)HD * 4);
                    }
                }
                std::vector<float> AObuf((size_t)T * HD, 0.0f);
                auto& tail = st.conv_tail[li];
                auto& state = st.gla_state[li];
                const int km1 = kcv - 1;
                std::vector<float> qkv(3 * HD), conv_out(C), qn(HD), kn(HD);
                const float scale = 1.0f / std::sqrt((float)hd);
                for (int t = 0; t < T; t++) {
                    const float* row = &QKV[(size_t)t * C];
                    // интерлиньяж [h][q|k|v][d]
                    for (int h = 0; h < H; h++) {
                        std::memcpy(&qkv[(size_t)h * 3 * hd], row + h * hd, (size_t)hd * 4);
                        std::memcpy(&qkv[(size_t)h * 3 * hd + hd], row + HD + h * hd, (size_t)hd * 4);
                        std::memcpy(&qkv[(size_t)h * 3 * hd + 2 * hd], row + 2 * HD + h * hd, (size_t)hd * 4);
                    }
                    for (int ch = 0; ch < C; ch++) {
                        float s = l.conv_b[ch];
                        const float* cw = &l.conv_w[(size_t)ch * kcv];
                        for (int j = 0; j < km1; j++) s += cw[j] * tail[(size_t)ch * km1 + j];
                        s += cw[km1] * qkv[ch];
                        conv_out[ch] = gelu(s);
                    }
                    for (int ch = 0; ch < C; ch++) {
                        float* tr = &tail[(size_t)ch * km1];
                        for (int j = 0; j + 1 < km1; j++) tr[j] = tr[j + 1];
                        if (km1 > 0) tr[km1 - 1] = qkv[ch];
                    }
                    for (int d = 0; d < HD; d++) { qn[d] = conv_out[d]; kn[d] = conv_out[HD + d]; }
                    for (int h = 0; h < H; h++) {
                        rmsnorm_inplace(&qn[h * hd], l.q_norm.data(), hd, c.rms_norm_eps);
                        rmsnorm_inplace(&kn[h * hd], l.k_norm.data(), hd, c.rms_norm_eps);
                    }
                    const float* normed_t = &NORM[(size_t)t * D];
                    for (int h = 0; h < H; h++) {
                        float gx = l.gate_b[h];
                        const float* gw = &l.gate_w[(size_t)h * D];
                        for (int d = 0; d < D; d++) gx += gw[d] * normed_t[d];
                        float a = std::exp(-softplus(gx));
                        float* Sh = &state[(size_t)h * hd * hd];
                        const float* qh = &qn[h * hd];
                        const float* kh = &kn[h * hd];
                        const float* vh = &conv_out[2 * HD + h * hd];
                        for (int i = 0; i < hd; i++)
                            for (int j = 0; j < hd; j++)
                                Sh[i * hd + j] = Sh[i * hd + j] * a + kh[i] * vh[j];
                        float* oh = &AObuf[(size_t)t * HD + h * hd];
                        for (int j = 0; j < hd; j++) {
                            float ss = 0.0f;
                            for (int i = 0; i < hd; i++) ss += qh[i] * Sh[i * hd + j];
                            oh[j] = ss * scale;
                        }
                    }
                }
                ym::matvec_q_batch(ATTNO.data(), l.wo, AObuf.data(), T, pool, kk);
            }
            // x1 = X + ATTNO; NORM = rmsnorm(x1, ffn_norm)
            for (size_t idx = 0; idx < (size_t)T * D; idx++) X1[idx] = X[idx] + ATTNO[idx];
            for (int t = 0; t < T; t++) {
                rmsnorm(ntmp, &X1[(size_t)t * D], l.ffn_norm.data(), D, c.rms_norm_eps);
                std::memcpy(&NORM[(size_t)t * D], ntmp.data(), (size_t)D * 4);
            }
            if (l.moe) {
                // MoE-префилл: роутер по всем токенам, группировка токенов по экспертам, батчевые matvec на эксперта
                const int E = l.n_experts, Ie = c.moe_intermediate_size;
                std::vector<float> RL((size_t)T * E);
                ym::matvec_q_batch(RL.data(), l.moe_gate, NORM.data(), T, pool, kk);
                std::vector<std::vector<int>> groups(E);
                std::vector<float> gweights((size_t)T * E, 0.0f);
                for (int t = 0; t < T; t++) {
                    float* r = &RL[(size_t)t * E];
                    float mx = r[0];
                    for (int e = 1; e < E; e++) mx = std::max(mx, r[e]);
                    double sum = 0.0;
                    std::vector<float> pr(E);
                    for (int e = 0; e < E; e++) { pr[e] = std::exp(r[e] - mx); sum += pr[e]; }
                    for (int e = 0; e < E; e++) pr[e] = (float)(pr[e] / sum);
                    int ksel = std::min(l.top_k, E);
                    std::vector<int> idx(E);
                    for (int e = 0; e < E; e++) idx[e] = e;
                    std::partial_sort(idx.begin(), idx.begin() + ksel, idx.end(), [&](int a, int b) { return pr[a] > pr[b]; });
                    float wsum = 0.0f;
                    for (int si = 0; si < ksel; si++) wsum += pr[idx[si]];
                    if (wsum < 1e-9f) wsum = 1e-9f;
                    for (int si = 0; si < ksel; si++) {
                        int e = idx[si];
                        groups[e].push_back(t);
                        gweights[(size_t)t * E + e] = pr[e] / wsum;
                    }
                }
                std::memset(FF.data(), 0, (size_t)T * D * sizeof(float));
                auto run_group = [&](const MurWeights::Layer::Expert& exm, const std::vector<int>& ts, int eidx, bool shared) {
                    int n = (int)ts.size();
                    if (n == 0) return;
                    std::vector<float> Xin((size_t)n * D);
                    for (int j = 0; j < n; j++) std::memcpy(&Xin[(size_t)j * D], &NORM[(size_t)ts[j] * D], (size_t)D * 4);
                    std::vector<float> A((size_t)n * Ie), B((size_t)n * Ie), O((size_t)n * D);
                    ym::matvec_q_batch(A.data(), exm.w1, Xin.data(), n, pool, kk);
                    ym::matvec_q_batch(B.data(), exm.w3, Xin.data(), n, pool, kk);
                    for (size_t i = 0; i < (size_t)n * Ie; i++) A[i] = silu(A[i]) * B[i];
                    ym::matvec_q_batch(O.data(), exm.w2, A.data(), n, pool, kk);
                    for (int j = 0; j < n; j++) {
                        float w = shared ? 1.0f : gweights[(size_t)ts[j] * E + eidx];
                        float* dst = &FF[(size_t)ts[j] * D];
                        const float* src = &O[(size_t)j * D];
                        for (int d = 0; d < D; d++) dst[d] += w * src[d];
                    }
                };
                std::vector<int> all_t(T);
                for (int t = 0; t < T; t++) all_t[t] = t;
                if (l.has_shared) {
                    if (l.experts_lazy) {
                        std::string prefix = "model.layers." + std::to_string(l.layer_idx) + ".ffn.shared.";
                        run_group(get_lazy_expert(prefix, c.moe_shared_intermediate_size, D), all_t, -1, true);
                    } else run_group(l.shared, all_t, -1, true);
                }
                for (int e = 0; e < E; e++) {
                    if (groups[e].empty()) continue;
                    if (l.experts_lazy) {
                        std::string prefix = "model.layers." + std::to_string(l.layer_idx) + ".ffn.experts." + std::to_string(e) + ".";
                        run_group(get_lazy_expert(prefix, Ie, D), groups[e], e, false);
                    } else run_group(l.experts[e], groups[e], e, false);
                }
            } else {
            const int I = c.intermediate_size;
            const bool use_f13 = !l.w13.q.empty() || !l.w13.f.empty() || !l.w13.q4.empty();
            std::vector<float> A((size_t)T * I);
            if (use_f13) {
                std::vector<float> AB((size_t)T * 2 * I);
                ym::matvec_q_batch(AB.data(), l.w13, NORM.data(), T, pool, kk);
                for (int t = 0; t < T; t++) {
                    const float* a = &AB[(size_t)t * 2 * I];
                    const float* b = a + I;
                    for (int i = 0; i < I; i++) A[(size_t)t * I + i] = silu(a[i]) * b[i];
                }
            } else {
                std::vector<float> B((size_t)T * I);
                ym::matvec_q_batch(A.data(), l.w1, NORM.data(), T, pool, kk);
                ym::matvec_q_batch(B.data(), l.w3, NORM.data(), T, pool, kk);
                for (size_t idx = 0; idx < (size_t)T * I; idx++) A[idx] = silu(A[idx]) * B[idx];
            }
            ym::matvec_q_batch(FF.data(), l.w2, A.data(), T, pool, kk);
            }
            for (size_t idx = 0; idx < (size_t)T * D; idx++) X[idx] = X[idx] + (ATTNO[idx] + FF[idx]) * l.block_scale;
            if (trace) for (int t = 0; t < T; t++) trace->push_back(std::vector<float>(&X[(size_t)t * D], &X[(size_t)t * D] + D));
        }
        st.pos += T;
        if (last_hidden) {
            std::vector<float> h(D);
            rmsnorm(h, &X[(size_t)(T - 1) * D], w.norm.data(), D, c.rms_norm_eps);
            std::memcpy(last_hidden, h.data(), (size_t)D * 4);
        }
    }

    // Один токен через модель; возвращает скрытое состояние после финальной нормы в out_hidden (если не null).
    void forward_token(int token, MurState& st, float* out_hidden = nullptr) {
#if defined(YINGMAO_VULKAN)
        if (gpu_full && vk.ready() && !cfg.is_moe) { forward_token_gpu(token, st, out_hidden); return; }
#endif
        const MurConfig& c = cfg;
        const int D = c.hidden_size, L = c.num_hidden_layers;
        std::vector<float> x(D), h(D), normed(D);
        // эмбеддинг (строка из q8/f32-матрицы)
        w.embed.row_to_f32(token, x.data());
        if (c.embedding_scale != 1.0) {
            float es = (float)c.embedding_scale;
            for (int d = 0; d < D; d++) x[d] *= es;
        }
        // n-gram PLE (n = 2..max_n; для MVP max_n=3)
        if (c.has_ple) {
            int m = c.ple_max_n - 1;
            std::vector<int> ids(m + 1);
            for (int k = 0; k < m; k++) ids[k] = st.ple_tail.empty() ? 0 : st.ple_tail[k];
            ids[m] = token;
            int fd = c.ple_heads * c.ple_dim;
            std::vector<float> flat(fd, 0.0f);
            for (int n = 2; n <= c.ple_max_n; n++) {
                int start = c.ple_max_n - 1 - (n - 1);  // индекс в ids для pos=0
                for (int head = 0; head < c.ple_heads; head++) {
                    long long hh = 0;
                    long long n_seed = (long long)n * 104729 + 3;
                    long long head_seed = (long long)head * 7919 + 17;
                    for (int pos = 0; pos < n; pos++) {
                        long long tok = ids[start + pos];
                        hh = (hh * 1000003LL + tok + n_seed + head_seed) % c.ple_buckets;
                    }
                    long long idx = (long long)head * c.ple_buckets + hh;
                    const float* trow = &w.ple_table[(size_t)idx * c.ple_dim];
                    float* frow = &flat[head * c.ple_dim];
                    for (int d = 0; d < c.ple_dim; d++) frow[d] += trow[d];
                }
            }
            std::vector<float> pl(D);
            matvec_f32(pl.data(), w.ple_proj.data(), flat.data(), D, fd);
            for (int d = 0; d < D; d++) x[d] += pl[d];
            if (!st.ple_tail.empty()) {
                for (int k = 0; k + 1 < (int)st.ple_tail.size(); k++) st.ple_tail[k] = st.ple_tail[k + 1];
                st.ple_tail.back() = token;
            }
        }
        if (trace) trace->push_back(x);
        // cos/sin для RoPE (одинаковы для всех full-слоёв на этой позиции)
        int half = c.head_dim / 2;
        std::vector<float> rope_cos(half), rope_sin(half);
        for (int j = 0; j < half; j++) {
            double inv = 1.0 / std::pow(c.rope_theta, (2.0 * j) / c.head_dim);
            double ang = st.pos * inv;
            rope_cos[j] = (float)std::cos(ang);
            rope_sin[j] = (float)std::sin(ang);
        }
        // слои
        for (int li = 0; li < L; li++) {
            const auto& l = w.layers[li];
            rmsnorm(normed, x.data(), l.attn_norm.data(), D, c.rms_norm_eps);
            std::vector<float> attn_out(D, 0.0f);
            if (l.is_full) {
                int H = c.num_attention_heads, KV = c.num_key_value_heads, hd = c.head_dim;
                int rep = H / KV;
                std::vector<float> q((size_t)H * hd), k((size_t)KV * hd), v((size_t)KV * hd);
                if (!l.wqkv.q.empty() || !l.wqkv.f.empty() || !l.wqkv.q4.empty()) {
                    std::vector<float> qkv((size_t)(H + 2 * KV) * hd);
                    mul(qkv.data(), l.wqkv, normed.data());
                    std::memcpy(q.data(), qkv.data(), (size_t)H * hd * 4);
                    std::memcpy(k.data(), qkv.data() + (size_t)H * hd, (size_t)KV * hd * 4);
                    std::memcpy(v.data(), qkv.data() + (size_t)(H + KV) * hd, (size_t)KV * hd * 4);
                } else {
                    mul(q.data(), l.wq, normed.data());
                    mul(k.data(), l.wk, normed.data());
                    mul(v.data(), l.wv, normed.data());
                }
                // QK RMSNorm по головам
                for (int hh = 0; hh < H; hh++) rmsnorm_inplace(&q[hh * hd], l.q_norm.data(), hd, c.rms_norm_eps);
                for (int hh = 0; hh < KV; hh++) rmsnorm_inplace(&k[hh * hd], l.k_norm.data(), hd, c.rms_norm_eps);
                // RoPE (соседние пары), позиция st.pos
                auto apply_rope = [&](float* p) {
                    for (int j = 0; j < half; j++) {
                        float x1 = p[2 * j], x2 = p[2 * j + 1];
                        p[2 * j] = x1 * rope_cos[j] - x2 * rope_sin[j];
                        p[2 * j + 1] = x1 * rope_sin[j] + x2 * rope_cos[j];
                    }
                };
                for (int hh = 0; hh < H; hh++) apply_rope(&q[hh * hd]);
                for (int hh = 0; hh < KV; hh++) apply_rope(&k[hh * hd]);
                // дописать в KV-кэш
                auto& kc = st.k_cache[li];
                auto& vc = st.v_cache[li];
                kc.insert(kc.end(), k.begin(), k.end());
                vc.insert(vc.end(), v.begin(), v.end());
                int T = st.pos + 1;
                float scale = 1.0f / std::sqrt((float)hd);
                std::vector<float> ao((size_t)H * hd, 0.0f);
                const int stride = KV * hd;
                auto do_head = [&](int hh) {
                    int kvh = hh / rep;
                    const float* qh = &q[hh * hd];
                    float* outh = &ao[hh * hd];
                    std::vector<float> scores(T);
                    float mx = -1e30f;
                    for (int t = 0; t < T; t++) {
                        const float* kt = &kc[(size_t)t * stride + kvh * hd];
                        float s = 0.0f;
                        for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
                        s *= scale;
                        scores[t] = s;
                        if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (int t = 0; t < T; t++) {
                        scores[t] = std::exp(scores[t] - mx);
                        sum += scores[t];
                    }
                    float inv = 1.0f / sum;
                    for (int t = 0; t < T; t++) {
                        float a = scores[t] * inv;
                        const float* vt = &vc[(size_t)t * stride + kvh * hd];
                        for (int d = 0; d < hd; d++) outh[d] += a * vt[d];
                    }
                };
                if (T >= 128 && pool.size() > 0) pool.run(H, do_head);
                else for (int hh = 0; hh < H; hh++) do_head(hh);
                mul(attn_out.data(), l.wo, ao.data());
            } else {
                int H = c.linear_attention_heads, hd = c.linear_head_dim, kk_conv = c.linear_conv_kernel;
                int HD = H * hd;
                std::vector<float> q(HD), k(HD), v(HD);
                if (!l.wqkv.q.empty() || !l.wqkv.f.empty() || !l.wqkv.q4.empty()) {
                    std::vector<float> qkv3(3 * HD);
                    mul(qkv3.data(), l.wqkv, normed.data());
                    std::memcpy(q.data(), qkv3.data(), HD * 4);
                    std::memcpy(k.data(), qkv3.data() + HD, HD * 4);
                    std::memcpy(v.data(), qkv3.data() + 2 * HD, HD * 4);
                } else {
                    mul(q.data(), l.wq, normed.data());
                    mul(k.data(), l.wk, normed.data());
                    mul(v.data(), l.wv, normed.data());
                }
                // depthwise causal conv: вход [q,k,v] (3*HD), слева tail (k-1)
                // как в mur.py: q,k,v склеиваются по головам [h][q|k|v][D]
                std::vector<float> qkv(3 * HD);
                for (int hh = 0; hh < H; hh++) {
                    std::memcpy(&qkv[(size_t)hh * 3 * hd], &q[(size_t)hh * hd], hd * 4);
                    std::memcpy(&qkv[(size_t)hh * 3 * hd + hd], &k[(size_t)hh * hd], hd * 4);
                    std::memcpy(&qkv[(size_t)hh * 3 * hd + 2 * hd], &v[(size_t)hh * hd], hd * 4);
                }
                auto& tail = st.conv_tail[li];
                int C = 3 * HD, km1 = kk_conv - 1;
                std::vector<float> conv_out(C);
                for (int ch = 0; ch < C; ch++) {
                    float s = l.conv_b[ch];
                    const float* cw = &l.conv_w[(size_t)ch * kk_conv];
                    for (int j = 0; j < km1; j++) s += cw[j] * tail[(size_t)ch * km1 + j];
                    s += cw[km1] * qkv[ch];
                    conv_out[ch] = gelu(s);
                }
                // обновить хвост
                for (int ch = 0; ch < C; ch++) {
                    float* tr = &tail[(size_t)ch * km1];
                    for (int j = 0; j + 1 < km1; j++) tr[j] = tr[j + 1];
                    if (km1 > 0) tr[km1 - 1] = qkv[ch];
                }
                const float* cq = &conv_out[0];
                const float* ck = &conv_out[HD];
                const float* cv = &conv_out[2 * HD];
                std::vector<float> qn(HD), kn(HD);
                std::memcpy(qn.data(), cq, HD * 4);
                std::memcpy(kn.data(), ck, HD * 4);
                for (int hh = 0; hh < H; hh++) {
                    rmsnorm_inplace(&qn[hh * hd], l.q_norm.data(), hd, c.rms_norm_eps);
                    rmsnorm_inplace(&kn[hh * hd], l.k_norm.data(), hd, c.rms_norm_eps);
                }
                auto& state = st.gla_state[li];
                float scale = 1.0f / std::sqrt((float)hd);
                std::vector<float> ao(HD, 0.0f);
                for (int hh = 0; hh < H; hh++) {
                    float gx = l.gate_b[hh];
                    const float* gw = &l.gate_w[(size_t)hh * D];
                    for (int d = 0; d < D; d++) gx += gw[d] * normed[d];
                    float a = std::exp(-softplus(gx));
                    float* Sh = &state[(size_t)hh * hd * hd];
                    const float* qh = &qn[hh * hd];
                    const float* kh = &kn[hh * hd];
                    const float* vh = &cv[hh * hd];
                    for (int i = 0; i < hd; i++)
                        for (int j = 0; j < hd; j++)
                            Sh[i * hd + j] = Sh[i * hd + j] * a + kh[i] * vh[j];
                    float* oh = &ao[hh * hd];
                    for (int j = 0; j < hd; j++) {
                        float s = 0.0f;
                        for (int i = 0; i < hd; i++) s += qh[i] * Sh[i * hd + j];
                        oh[j] = s * scale;
                    }
                }
                mul(attn_out.data(), l.wo, ao.data());
            }
            // x1 = x + attn_out
            std::vector<float> x1(D);
            for (int d = 0; d < D; d++) x1[d] = x[d] + attn_out[d];
            // FFN: SwiGLU (dense) или MoE (роутер top-k + эксперты + общий эксперт)
            rmsnorm(normed, x1.data(), l.ffn_norm.data(), D, c.rms_norm_eps);
            std::vector<float> f(D, 0.0f);
            if (l.moe) {
                // роутер: логиты [E] = gate @ normed
                std::vector<float> rl(l.n_experts);
                mul(rl.data(), l.moe_gate, normed.data());
                float mx = rl[0];
                for (int e = 1; e < l.n_experts; e++) mx = std::max(mx, rl[e]);
                double sum = 0.0;
                std::vector<float> probs(l.n_experts);
                for (int e = 0; e < l.n_experts; e++) { probs[e] = std::exp(rl[e] - mx); sum += probs[e]; }
                for (int e = 0; e < l.n_experts; e++) probs[e] = (float)(probs[e] / sum);
                int ksel = std::min(l.top_k, l.n_experts);
                std::vector<int> idx(l.n_experts);
                for (int e = 0; e < l.n_experts; e++) idx[e] = e;
                std::partial_sort(idx.begin(), idx.begin() + ksel, idx.end(),
                                  [&](int a, int b) { return probs[a] > probs[b]; });
                float wsum = 0.0f;
                for (int s = 0; s < ksel; s++) wsum += probs[idx[s]];
                if (wsum < 1e-9f) wsum = 1e-9f;
                int Ie = c.moe_intermediate_size;
                std::vector<float> a(Ie), b(Ie), ex(D);
                auto run_expert = [&](const MurWeights::Layer::Expert& exm, float w) {
                    mul(a.data(), exm.w1, normed.data());
                    mul(b.data(), exm.w3, normed.data());
                    for (int i = 0; i < Ie; i++) a[i] = silu(a[i]) * b[i];
                    mul(ex.data(), exm.w2, a.data());
                    for (int d = 0; d < D; d++) f[d] += w * ex[d];
                };
                for (int s = 0; s < ksel; s++) {
                    int e = idx[s];
                    float w = probs[e] / wsum;
                    if (l.experts_lazy) {
                        std::string prefix = "model.layers." + std::to_string(l.layer_idx) + ".ffn.experts." + std::to_string(e) + ".";
                        run_expert(get_lazy_expert(prefix, Ie, D), w);
                    } else {
                        run_expert(l.experts[e], w);
                    }
                }
                if (l.has_shared) {
                    if (l.experts_lazy) {
                        std::string prefix = "model.layers." + std::to_string(l.layer_idx) + ".ffn.shared.";
                        run_expert(get_lazy_expert(prefix, c.moe_shared_intermediate_size, D), 1.0f);
                    } else {
                        run_expert(l.shared, 1.0f);
                    }
                }
            } else {
                int I = c.intermediate_size;
                std::vector<float> a(I), b(I);
                if (!l.w13.q.empty() || !l.w13.f.empty() || !l.w13.q4.empty()) {
                    std::vector<float> ab(2 * I);
                    mul(ab.data(), l.w13, normed.data());
                    std::memcpy(a.data(), ab.data(), I * 4);
                    std::memcpy(b.data(), ab.data() + I, I * 4);
                } else {
                    mul(a.data(), l.w1, normed.data());
                    mul(b.data(), l.w3, normed.data());
                }
                for (int i = 0; i < I; i++) a[i] = silu(a[i]) * b[i];
                mul(f.data(), l.w2, a.data());
            }
            for (int d = 0; d < D; d++) x[d] = x[d] + (attn_out[d] + f[d]) * l.block_scale;
            if (trace) trace->push_back(x);
        }
        rmsnorm(h, x.data(), w.norm.data(), D, c.rms_norm_eps);
        st.pos++;
        if (out_hidden) std::memcpy(out_hidden, h.data(), D * 4);
    }

    // Логиты = h @ embed^T (tied).
    void logits_from_hidden(const float* h, std::vector<float>& logits) {
        int V = cfg.vocab_size;
        logits.resize(V);
#if defined(YINGMAO_VULKAN)
        if (gpu_full && vk.ready() && !cfg.is_moe && gpu_full_ready && w.embed.gpu_id >= 0 && g_logits >= 0) {
            if (!h && g_logits_ready) {
                vk.read_host_raw(g_lout, logits.data(), (size_t)V * 4);
                g_logits_ready = false;
                return;
            }
            int inbuf = g_norm;
            if (h) { vk.upload_raw(g_h, h, (size_t)cfg.hidden_size * 4); inbuf = g_h; }
            vk.frame_begin();
            gpu_mat(w.embed, inbuf, g_logits);
            vk.copy_raw(g_lout, g_logits, (size_t)V * 4);
            vk.frame_end();
            g_logits_ready = false;
            vk.read_host_raw(g_lout, logits.data(), (size_t)V * 4);
            return;
        }
#endif
        mul(logits.data(), w.embed, h);
    }
};

// Хелпер для генерации: полный проход промпта + MTP не реализованы (см. main.cpp).
