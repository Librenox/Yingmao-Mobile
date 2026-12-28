#include "models.h"
#include "llama-memory-recurrent.h"
#include "ggml-backend.h"

#include <array>
#include <cstdint>
#include <vector>

// ---------------------------------------------------------------------------
// Kotik Mur (Librenox). Decoder-only hybrid:
//   il % full_attention_interval == full_attention_interval - 1 -> GQA full attention
//   otherwise -> Gated Linear Attention (GLA) with depthwise conv1d (kernel 4)
// Input embeddings get an n-gram hash PLE term (max_n=3, heads=8, buckets=65536, dim=16).
// ---------------------------------------------------------------------------

void llama_model_mur::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_EMBEDDING_SCALE,             hparams.f_embedding_scale, false);

    uint32_t full_interval = 4;
    ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_interval, false);
    hparams.set_recr_pattern(full_interval, /*dense_first =*/ false);

    ml.get_key(LLM_KV_MUR_LA_HEAD_COUNT,  hparams.mur_la_heads,       false);
    ml.get_key(LLM_KV_MUR_LA_HEAD_DIM,    hparams.mur_la_head_dim,    false);
    ml.get_key(LLM_KV_MUR_LA_CONV_KERNEL, hparams.mur_la_conv_kernel, false);
    ml.get_key(LLM_KV_MUR_PLE_MAX_N,      hparams.mur_ple_max_n,      false);
    ml.get_key(LLM_KV_MUR_PLE_HEADS,      hparams.mur_ple_heads,      false);
    ml.get_key(LLM_KV_MUR_PLE_BUCKETS,    hparams.mur_ple_buckets,    false);
    ml.get_key(LLM_KV_MUR_PLE_DIM,        hparams.mur_ple_dim,        false);

    if (hparams.mur_la_heads == 0) {
        hparams.mur_la_heads = hparams.n_head();
    }
    if (hparams.mur_la_head_dim == 0) {
        hparams.mur_la_head_dim = hparams.n_embd_head_k_full;
    }
    if (hparams.mur_la_conv_kernel == 0) {
        hparams.mur_la_conv_kernel = 4;
    }
    if (hparams.mur_ple_max_n > 3) {
        throw std::runtime_error("mur: ngram_ple.max_n > 3 is not supported");
    }
    type = LLM_TYPE_UNKNOWN;
}

void llama_model_mur::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_head = hparams.n_embd_head_k_full;
    const int64_t hd_la       = hparams.mur_la_head_dim;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    if (hparams.mur_ple_heads > 0) {
        ngram_ple_table = create_tensor(tn(LLM_TENSOR_NGRAM_PLE_TABLE, "weight"),
                { (int64_t) hparams.mur_ple_dim, (int64_t) hparams.mur_ple_heads * hparams.mur_ple_buckets }, 0);
        ngram_ple_proj = create_tensor(tn(LLM_TENSOR_NGRAM_PLE_PROJ, "weight"),
                { (int64_t) hparams.mur_ple_dim * hparams.mur_ple_heads, n_embd }, 0);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const bool is_gla = hparams.is_recr(i);

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);

        if (is_gla) {
            create_tensor_qkv(layer, i, n_embd, n_embd, n_embd, n_embd, 0);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {hd_la}, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {hd_la}, 0);
            layer.attn_v_gate   = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, (int64_t) hparams.mur_la_heads}, 0);
            layer.attn_v_gate_b = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "bias",   i), { (int64_t) hparams.mur_la_heads }, 0);
            layer.ssm_conv1d   = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", i),
                    { (int64_t) hparams.mur_la_conv_kernel, 3 * n_embd }, 0);
            layer.ssm_conv1d_b = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "bias", i), {3 * n_embd}, 0);
        } else {
            create_tensor_qkv(layer, i, n_embd, n_embd, hparams.n_embd_k_gqa(i), hparams.n_embd_v_gqa(i), 0);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head}, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head}, 0);
        }

        layer.out_scale = create_tensor(tn(LLM_TENSOR_LAYER_OUT_SCALE, "weight", i), {1}, TENSOR_NOT_REQUIRED);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_mur::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// ---------------------------------------------------------------------------
// PLE graph input: hashed n-gram ids computed on the host for the current ubatch
// ---------------------------------------------------------------------------

class llm_graph_input_mur : public llm_graph_input_i {
public:
    llm_graph_input_mur(const llama_model_mur & model, int64_t n_tokens) : model(model), n_tokens(n_tokens) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (ple_ids == nullptr || ple_ids->buffer == nullptr) {
            return;
        }
        const auto & hp = model.hparams;
        const int64_t H   = hp.mur_ple_heads;
        const int64_t B   = hp.mur_ple_buckets;
        const int64_t max_n = hp.mur_ple_max_n;
        const int64_t nm  = max_n - 1;
        const int64_t nt  = ubatch->n_tokens;

        std::vector<int32_t> ids((size_t) (nm * nt * H), 0);
        if (ubatch->token != nullptr && nt == n_tokens) {
            std::map<llama_seq_id, std::array<llama_token, 2>> tail = model.ple_tail;

            for (int64_t i = 0; i < nt; ++i) {
                const llama_seq_id seq = ubatch->seq_id ? ubatch->seq_id[i][0] : 0;
                const llama_pos    pos = ubatch->pos[i];
                const llama_token  tok = ubatch->token[i];

                llama_token p1 = 0, p2 = 0;
                if (pos > 0) {
                    const bool prev_same = i > 0 && ubatch->pos[i - 1] == pos - 1 &&
                        (!ubatch->seq_id || ubatch->seq_id[i - 1][0] == seq);
                    if (prev_same) {
                        p1 = ubatch->token[i - 1];
                        const bool prev2_same = i > 1 && ubatch->pos[i - 2] == pos - 2 &&
                            (!ubatch->seq_id || ubatch->seq_id[i - 2][0] == seq);
                        if (pos > 1) {
                            if (prev2_same) {
                                p2 = ubatch->token[i - 2];
                            } else {
                                const auto it = model.ple_tail.find(seq);
                                p2 = it != model.ple_tail.end() ? it->second[1] : 0;
                            }
                        }
                    } else {
                        const auto it = model.ple_tail.find(seq);
                        p1 = it != model.ple_tail.end() ? it->second[0] : 0;
                        p2 = it != model.ple_tail.end() ? it->second[1] : 0;
                    }
                }
                const llama_token win[3] = { tok, p1, p2 }; // win[n-1], n = 2..max_n

                for (int64_t h = 0; h < H; ++h) {
                    const uint64_t head_seed = (uint64_t) (h * 7919 + 17);
                    for (int64_t ni = 0; ni < nm; ++ni) {
                        const int64_t n = ni + 2;
                        const uint64_t n_seed = (uint64_t) (n * 104729 + 3);
                        uint64_t hh = 0;
                        for (int64_t p = 0; p < n; ++p) {
                            // token at position (t - n + 1 + p): p = n-1 is tok, p = n-2 is p1
                            const uint64_t t = (uint64_t) (int64_t) win[n - 1 - p];
                            hh = (hh * 1000003ULL + t + n_seed + head_seed) % (uint64_t) B;
                        }
                        ids[(size_t) ((ni * nt + i) * H + h)] = (int32_t) (h * B + (int64_t) hh);
                    }
                }
                tail[seq] = { tok, p1 };
            }
            model.ple_tail = tail;
        }
        ggml_backend_tensor_set(ple_ids, ids.data(), 0, ids.size() * sizeof(int32_t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto & hp = model.hparams;
        return ple_ids != nullptr &&
            ple_ids->ne[0] == params.ubatch.n_tokens * (int64_t) hp.mur_ple_heads * (int64_t) (hp.mur_ple_max_n - 1);
    }

    ggml_tensor * ple_ids = nullptr;
    const llama_model_mur & model;
    int64_t n_tokens = 0;
};

// ---------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------

llama_model_mur::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const auto & mm = static_cast<const llama_model_mur &>(model);
    const auto & hp = hparams;

    const int64_t n_embd_head = hp.n_embd_head_k_full;
    const int64_t n_head      = hp.n_head();
    const int64_t n_head_kv   = hp.n_head_kv(0);
    const int64_t n_tokens    = ubatch.n_tokens;
    const int64_t n_seqs      = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    cb(cur, "model.embed_tokens", -1);

    // n-gram PLE added to the (already scaled) token embeddings
    if (hp.mur_ple_heads > 0 && model.ngram_ple_table != nullptr) {
        const int64_t H    = hp.mur_ple_heads;
        const int64_t dim  = hp.mur_ple_dim;
        const int64_t max_n = hp.mur_ple_max_n;
        const int64_t nm   = max_n - 1;

        auto inp_ple = std::make_unique<llm_graph_input_mur>(mm, n_tokens);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens * H * nm);
        inp_ple->ple_ids = ids;
        ggml_set_input(ids);
        res->add_input(std::move(inp_ple));

        ggml_tensor * ple_sum = nullptr;
        for (int64_t ni = 0; ni < nm; ++ni) {
            ggml_tensor * ids_n = ggml_view_1d(ctx0, ids, n_tokens * H,
                    ni * n_tokens * H * sizeof(int32_t));
            ggml_tensor * rows = ggml_get_rows(ctx0, model.ngram_ple_table, ids_n); // [dim, n_tokens*H]
            rows = ggml_cast(ctx0, rows, GGML_TYPE_F32);
            rows = ggml_reshape_3d(ctx0, rows, dim, H, n_tokens);                   // [dim, H, T]
            ple_sum = (ni == 0) ? rows : ggml_add(ctx0, ple_sum, rows);
        }
        ggml_tensor * ple_flat = ggml_cont_2d(ctx0, ple_sum, dim * H, n_tokens);
        ggml_tensor * ple_out  = build_lora_mm(model.ngram_ple_proj, ple_flat);     // [n_embd, T]
        cb(ple_out, "ngram_ple_out", -1);
        cur = ggml_add(ctx0, cur, ple_out);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = hp.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hp.f_attention_scale;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        ggml_tensor * inpSA = cur;

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (hp.is_recr(il)) {
            // ---- Gated Linear Attention layer ----
            GGML_ASSERT(n_seqs != 0);
            GGML_ASSERT(ubatch.equal_seqs());
            GGML_ASSERT(n_tokens == n_seq_tokens * n_seqs);

            const int64_t H = hp.mur_la_heads;
            const int64_t D = hp.mur_la_head_dim;
            const int64_t HD = H * D;
            const int64_t K  = hp.mur_la_conv_kernel;
            const auto * mctx_cur = inp->get_recr()->mctx;

            ggml_tensor * q = build_lora_mm(layer.wq, cur); // [HD, T]
            ggml_tensor * k = build_lora_mm(layer.wk, cur);
            ggml_tensor * v = build_lora_mm(layer.wv, cur);
            cb(q, "gla_q_proj", il);
            cb(k, "gla_k_proj", il);
            cb(v, "gla_v_proj", il);

            ggml_tensor * qkv = ggml_concat(ctx0, ggml_concat(ctx0, q, k, 0), v, 0); // [3HD, T]
            qkv = ggml_reshape_3d(ctx0, qkv, 3 * HD, n_seq_tokens, n_seqs);
            cb(qkv, "gla_qkv", il);

            ggml_tensor * conv_x = build_conv_state(inp->get_recr(), mctx_cur->get_r_l(il), qkv, K, 3 * HD, il);
            ggml_tensor * conv_out = ggml_ssm_conv(ctx0, conv_x, layer.ssm_conv1d); // [3HD, n_seq_tokens, n_seqs]
            conv_out = ggml_add(ctx0, conv_out, ggml_reshape_3d(ctx0, layer.ssm_conv1d_b, 3 * HD, 1, 1));
            conv_out = ggml_gelu_erf(ctx0, conv_out);
            cb(conv_out, "gla_conv_out", il);

            // split [q|k|v] -> [D, H, n_seq_tokens, n_seqs]
            const size_t row_size = ggml_row_size(conv_out->type, 3 * HD);
            const size_t el = ggml_element_size(conv_out);
            ggml_tensor * qc = ggml_view_4d(ctx0, conv_out, D, H, n_seq_tokens, n_seqs,
                    D * el, row_size, row_size * n_seq_tokens, 0);
            ggml_tensor * kc = ggml_view_4d(ctx0, conv_out, D, H, n_seq_tokens, n_seqs,
                    D * el, row_size, row_size * n_seq_tokens, HD * el);
            ggml_tensor * vc = ggml_view_4d(ctx0, conv_out, D, H, n_seq_tokens, n_seqs,
                    D * el, row_size, row_size * n_seq_tokens, 2 * HD * el);

            qc = build_norm(qc, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
            kc = build_norm(kc, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
            cb(qc, "gla_q_norm", il);
            cb(kc, "gla_k_norm", il);

            // per-head log-decay gate: g = -softplus(W_g x + b_g)
            ggml_tensor * g = build_lora_mm(layer.attn_v_gate, cur); // [H, T]
            g = ggml_add(ctx0, g, layer.attn_v_gate_b);
            g = ggml_neg(ctx0, ggml_softplus(ctx0, g));
            g = ggml_exp(ctx0, g); // ggml GLA expects the decay factor a = exp(g_log)
            cb(g, "gla_gate", il);

            // to 3D [D, H, n_tokens] contiguous for the GLA op (equal seqs)
            ggml_tensor * q3 = ggml_cont_4d(ctx0, qc, D, H, n_seq_tokens, n_seqs);
            ggml_tensor * k3 = ggml_cont_4d(ctx0, kc, D, H, n_seq_tokens, n_seqs);
            ggml_tensor * v3 = ggml_cont_4d(ctx0, vc, D, H, n_seq_tokens, n_seqs);
            q3 = ggml_reshape_3d(ctx0, q3, D, H, n_tokens);
            k3 = ggml_reshape_3d(ctx0, k3, D, H, n_tokens);
            v3 = ggml_reshape_3d(ctx0, v3, D, H, n_tokens);

            g = ggml_reshape_3d(ctx0, g, 1, H, n_tokens);
            g = ggml_repeat_4d(ctx0, g, D, H, n_tokens, 1);

            ggml_tensor * state = build_rs(inp->get_recr(), mctx_cur->get_s_l(il), hp.n_embd_s(), n_seqs);
            cb(state, "gla_state_in", il);

            ggml_tensor * wkv_out = ggml_gated_linear_attn(ctx0, k3, v3, q3, g, state, 1.0f / sqrtf(float(D)));
            cb(wkv_out, "gla_out", il);

            ggml_tensor * out2d = ggml_view_1d(ctx0, wkv_out, HD * n_tokens, 0);
            out2d = ggml_reshape_2d(ctx0, out2d, HD, n_tokens);

            const auto kv_head = mctx_cur->get_head();
            ggml_tensor * new_state = ggml_view_1d(ctx0, wkv_out, hp.n_embd_s() * n_seqs,
                    HD * n_tokens * sizeof(float));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state,
                    ggml_view_1d(ctx0, mctx_cur->get_s_l(il), hp.n_embd_s() * n_seqs,
                        hp.n_embd_s() * kv_head * ggml_element_size(mctx_cur->get_s_l(il)))));

            cur = build_lora_mm(layer.wo, out2d);
            cb(cur, "gla_o_proj", il);
        } else {
            // ---- Full GQA attention layer ----
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
            Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp->get_attn(), layer.wo, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        // MurBlock: h_in + (attn_out + ffn_out) * block_scale
        ggml_tensor * dx = cur;
        cur = ggml_add(ctx0, inpSA, dx);
        cb(cur, "after_attn_res", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, dx, cur);
        if (layer.out_scale != nullptr) {
            cur = ggml_mul(ctx0, cur, layer.out_scale);
        }
        cur = ggml_add(ctx0, inpSA, cur);
        cb(cur, "l_out", il);
    }

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
