// JNI-мост Kotik Mur: llama.cpp (форк с архитектурой mur) -> Android.
#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "llama.h"

#define LOG_TAG "KotikMur"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct Session {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int32_t n_ctx = 0;
    int32_t n_batch = 512;
    std::atomic<bool> stop{false};
};

std::string jstr(JNIEnv * env, jstring js) {
    if (js == nullptr) return {};
    const char * c = env->GetStringUTFChars(js, nullptr);
    if (c == nullptr) return {};
    std::string s(c);
    env->ReleaseStringUTFChars(js, c);
    return s;
}

// Подаёт массив токенов в контекст; logits нужны только для последнего токена.
bool eval_tokens(Session * s, const llama_token * toks, int32_t n, llama_pos pos0) {
    if (n <= 0) return true;
    llama_batch_ext * batch = llama_batch_ext_init(s->ctx);
    if (batch == nullptr) return false;

    for (int32_t i = 0; i < n; ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
        if (idx < 0) {
            llama_batch_ext_free(batch);
            return false;
        }
        llama_pos pos = pos0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n - 1, true);

    int32_t rc = llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return rc == 0;
}

std::string token_piece(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::vector<char> big(4096);
        n = llama_token_to_piece(vocab, tok, big.data(), (int32_t) big.size(), 0, true);
        if (n < 0) return {};
        return std::string(big.data(), n);
    }
    return std::string(buf, n);
}

} // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_librenox_kotikmur_LlamaBridge_nativeLoad(
        JNIEnv * env, jclass, jstring jpath, jint n_threads, jint n_ctx) {
    std::string path = jstr(env, jpath);
    LOGI("nativeLoad: %s threads=%d ctx=%d", path.c_str(), (int) n_threads, (int) n_ctx);

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // на телефоне пока CPU (ARM NEON); позже — Vulkan-бэкенд
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;

    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (model == nullptr) {
        LOGE("failed to load model %s", path.c_str());
        return 0;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx > 0 ? n_ctx : 1024;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = n_threads > 0 ? n_threads : 4;
    cp.n_threads_batch = cp.n_threads;
    cp.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        LOGE("failed to create context");
        llama_model_free(model);
        return 0;
    }

    auto * s = new Session();
    s->model = model;
    s->ctx = ctx;
    s->vocab = llama_model_get_vocab(model);
    s->n_ctx = cp.n_ctx;
    s->n_batch = cp.n_batch;
    LOGI("model loaded, n_ctx=%d", (int) s->n_ctx);
    return reinterpret_cast<jlong>(s);
}

extern "C" JNIEXPORT void JNICALL
Java_com_librenox_kotikmur_LlamaBridge_nativeFree(JNIEnv *, jclass, jlong handle) {
    auto * s = reinterpret_cast<Session *>(handle);
    if (s == nullptr) return;
    if (s->ctx) llama_free(s->ctx);
    if (s->model) llama_model_free(s->model);
    delete s;
    llama_backend_free();
}

static std::string generate_impl(
        Session * s, const std::string & prompt, jint max_tokens, jfloat temp,
        jint top_k, jfloat top_p, jfloat repeat_penalty, jint seed,
        JNIEnv * env, jobject callback) {
    if (s == nullptr || s->ctx == nullptr) return {};
    s->stop.store(false);

    // Сброс KV-кэша перед новым запросом.
    llama_memory_clear(llama_get_memory(s->ctx), true);

    // Токенизация.
    int32_t n_prompt = -llama_tokenize(s->vocab, prompt.data(), (int32_t) prompt.size(),
                                        nullptr, 0, true, true);
    if (n_prompt <= 0) {
        LOGE("tokenize failed");
        return {};
    }
    std::vector<llama_token> tokens((size_t) n_prompt);
    if (llama_tokenize(s->vocab, prompt.data(), (int32_t) prompt.size(),
                       tokens.data(), n_prompt, true, true) < 0) {
        LOGE("tokenize fill failed");
        return {};
    }

    // Ограничиваем промпт, оставляя место под генерацию.
    const int32_t n_ctx = s->n_ctx;
    int32_t max_new = max_tokens > 0 ? max_tokens : 128;
    if (n_prompt + max_new + 4 > n_ctx) {
        int32_t keep = n_ctx - max_new - 4;
        if (keep < 8) keep = n_ctx / 2;
        tokens.erase(tokens.begin(), tokens.begin() + (tokens.size() - (size_t) keep));
        n_prompt = (int32_t) tokens.size();
    }

    // Сэмплер.
    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    int32_t n_vocab = llama_vocab_n_tokens(s->vocab);
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(
            n_vocab, 64, repeat_penalty > 0.0f ? repeat_penalty : 1.1f, 0.0f, 0.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k > 0 ? top_k : 40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p > 0.0f ? top_p : 0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp > 0.0f ? temp : 0.7f));
    uint32_t useed = seed != 0 ? (uint32_t) seed : (uint32_t) time(nullptr);
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(useed));

    // Промпт подаём кусками по n_batch.
    llama_pos pos = 0;
    bool ok = true;
    for (int32_t off = 0; off < n_prompt; off += s->n_batch) {
        int32_t chunk = n_prompt - off;
        if (chunk > s->n_batch) chunk = s->n_batch;
        if (!eval_tokens(s, tokens.data() + off, chunk, pos)) {
            ok = false;
            break;
        }
        pos += chunk;
    }

    // JNI callback для потоковой выдачи токенов.
    jmethodID cb_mid = nullptr;
    if (callback != nullptr && env != nullptr) {
        jclass cb_cls = env->GetObjectClass(callback);
        if (cb_cls != nullptr) {
            cb_mid = env->GetMethodID(cb_cls, "onToken", "(Ljava/lang/String;)V");
            env->DeleteLocalRef(cb_cls);
        }
    }

    std::string out;
    if (ok) {
        for (int32_t i = 0; i < max_new; ++i) {
            if (s->stop.load()) break;
            llama_token tok = llama_sampler_sample(smpl, s->ctx, -1);
            if (llama_vocab_is_eog(s->vocab, tok)) break;
            std::string piece = token_piece(s->vocab, tok);
            if (piece.find("<|im_end|>") != std::string::npos) {
                std::string head = piece.substr(0, piece.find("<|im_end|>"));
                if (!head.empty()) {
                    out += head;
                    if (cb_mid && env && callback) {
                        jstring js = env->NewStringUTF(head.c_str());
                        env->CallVoidMethod(callback, cb_mid, js);
                        env->DeleteLocalRef(js);
                        if (env->ExceptionCheck()) env->ExceptionClear();
                    }
                }
                break;
            }
            out += piece;
            if (cb_mid && env && callback) {
                jstring js = env->NewStringUTF(piece.c_str());
                env->CallVoidMethod(callback, cb_mid, js);
                env->DeleteLocalRef(js);
                if (env->ExceptionCheck()) env->ExceptionClear();
            }
            if (!eval_tokens(s, &tok, 1, pos)) break;
            pos += 1;
        }
    } else {
        LOGE("prompt eval failed");
    }

    llama_sampler_free(smpl);
    return out;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_librenox_kotikmur_LlamaBridge_nativeGenerate(
        JNIEnv * env, jclass, jlong handle, jstring jprompt,
        jint max_tokens, jfloat temp, jint top_k, jfloat top_p,
        jfloat repeat_penalty, jint seed) {
    auto * s = reinterpret_cast<Session *>(handle);
    std::string prompt = jstr(env, jprompt);
    std::string out = generate_impl(s, prompt, max_tokens, temp, top_k, top_p, repeat_penalty, seed, nullptr, nullptr);
    return env->NewStringUTF(out.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_librenox_kotikmur_LlamaBridge_nativeGenerateStream(
        JNIEnv * env, jclass, jlong handle, jstring jprompt,
        jint max_tokens, jfloat temp, jint top_k, jfloat top_p,
        jfloat repeat_penalty, jint seed, jobject callback) {
    auto * s = reinterpret_cast<Session *>(handle);
    std::string prompt = jstr(env, jprompt);
    std::string out = generate_impl(s, prompt, max_tokens, temp, top_k, top_p, repeat_penalty, seed, env, callback);
    return env->NewStringUTF(out.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_librenox_kotikmur_LlamaBridge_nativeCancel(JNIEnv *, jclass, jlong handle) {
    auto * s = reinterpret_cast<Session *>(handle);
    if (s != nullptr) s->stop.store(true);
}
