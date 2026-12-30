// JNI-мост Kotik Mur: движок Yingmao («Теневой кот», формат .mur) -> Android.
#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "cpu.h"
#include "model.h"
#include "murpack.h"
#include "tokenizer.h"

#define LOG_TAG "KotikMur"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct Session {
    MurPack mp;
    ByteBPETokenizer tok;
    MurModel model;
    int n_ctx = 1024;
    int im_end = -1;
    std::atomic<bool> stop{false};
    std::mutex mu;
};

std::string jstr(JNIEnv* env, jstring js) {
    if (js == nullptr) return {};
    const char* c = env->GetStringUTFChars(js, nullptr);
    if (c == nullptr) return {};
    std::string s(c);
    env->ReleaseStringUTFChars(js, c);
    return s;
}

struct GenParams {
    int max_tokens = 128;
    float temp = 0.7f;
    int top_k = 40;
    float top_p = 0.9f;
    float repeat_penalty = 1.1f;
    uint32_t seed = 0;
};

struct Sampler {
    std::mt19937 rng;
    explicit Sampler(uint32_t seed) : rng(seed) {}

    int sample(std::vector<float>& lg, const GenParams& p, const std::vector<int>& recent) {
        const int V = (int)lg.size();
        // repeat penalty по недавним токенам
        if (p.repeat_penalty > 1.0001f) {
            std::vector<int> seen;
            seen.reserve(recent.size());
            for (int i = (int)recent.size() - 1; i >= 0 && (int)seen.size() < 64; i--) {
                int t = recent[i];
                if (t < 0 || t >= V) continue;
                if (std::find(seen.begin(), seen.end(), t) != seen.end()) continue;
                seen.push_back(t);
                if (lg[t] > 0) lg[t] /= p.repeat_penalty;
                else lg[t] *= p.repeat_penalty;
            }
        }
        if (p.temp <= 0.0f) {
            int best = 0;
            for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
            return best;
        }
        std::vector<std::pair<float, int>> v(V);
        for (int i = 0; i < V; i++) v[i] = {lg[i], i};
        int K = V;
        if (p.top_k > 0 && p.top_k < V) {
            std::nth_element(v.begin(), v.begin() + p.top_k, v.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            K = p.top_k;
        }
        float mx = v[0].first;
        for (int i = 1; i < K; i++) if (v[i].first > mx) mx = v[i].first;
        std::vector<double> pr(K);
        double sum = 0.0;
        for (int i = 0; i < K; i++) {
            pr[i] = std::exp((double)(v[i].first - mx) / p.temp);
            sum += pr[i];
        }
        // top_p
        float top_p = p.top_p > 0.0f ? p.top_p : 1.0f;
        if (top_p < 0.9999f && K > 1) {
            std::vector<std::pair<double, int>> ord(K);
            for (int i = 0; i < K; i++) ord[i] = {pr[i], i};
            std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            double cum = 0.0;
            int keep = K;
            for (int i = 0; i < K; i++) {
                cum += ord[i].first / sum;
                if (cum >= top_p) { keep = i + 1; break; }
            }
            if (keep < K) {
                std::vector<double> np(K, 0.0);
                double ns = 0.0;
                for (int i = 0; i < keep; i++) { np[ord[i].second] = pr[ord[i].second]; ns += pr[ord[i].second]; }
                pr.swap(np);
                sum = ns;
            }
        }
        std::uniform_real_distribution<double> u(0.0, 1.0);
        double r = u(rng) * sum, acc = 0.0;
        for (int i = 0; i < K; i++) {
            acc += pr[i];
            if (r <= acc) return v[i].second;
        }
        return v[0].second;
    }
};

std::string generate_impl(Session* s, const std::string& prompt, const GenParams& p, JNIEnv* env, jobject callback) {
    if (s == nullptr) return {};
    std::lock_guard<std::mutex> lk(s->mu);
    s->stop.store(false);
    const auto t0 = std::chrono::steady_clock::now();

    bool chat_mode = prompt.find("<|im_start|>") != std::string::npos;
    std::vector<int> ids = s->tok.encode_with_special(prompt, !chat_mode);
    const int ctx = std::max(64, s->n_ctx);
    if ((int)ids.size() >= ctx) ids.erase(ids.begin(), ids.end() - (ctx - 1));
    const int n_prompt = (int)ids.size();
    if (n_prompt <= 0) return {};

    jmethodID cb_mid = nullptr;
    jmethodID pf_mid = nullptr;
    if (callback != nullptr && env != nullptr) {
        jclass cb_cls = env->GetObjectClass(callback);
        if (cb_cls != nullptr) {
            cb_mid = env->GetMethodID(cb_cls, "onToken", "(Ljava/lang/String;)V");
            pf_mid = env->GetMethodID(cb_cls, "onPrefill", "(II)V");
            env->DeleteLocalRef(cb_cls);
        }
    }

    MurState st = s->model.new_state();
    std::vector<float> hidden(s->model.cfg.hidden_size), logits;
    if (ids.size() > 1) {
        const size_t PCHUNK = 64;
        for (size_t off = 0; off < ids.size(); off += PCHUNK) {
            size_t n = std::min(PCHUNK, ids.size() - off);
            std::vector<int> part(ids.begin() + off, ids.begin() + off + n);
            s->model.forward_prefill(part, st, hidden.data());
            if (pf_mid && env && callback) {
                env->CallVoidMethod(callback, pf_mid, (jint)std::min(ids.size(), off + n), (jint)ids.size());
                if (env->ExceptionCheck()) env->ExceptionClear();
            }
            if (s->stop.load()) return {};
        }
    } else {
        s->model.forward_token(ids[0], st, hidden.data());
        if (pf_mid && env && callback) {
            env->CallVoidMethod(callback, pf_mid, 1, 1);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
    }
    auto t_mid = std::chrono::steady_clock::now();
    s->model.logits_from_hidden(hidden.data(), logits);

    Sampler smp(p.seed != 0 ? p.seed : 0x5EED1234u);
    GenParams gp = p;
    if (gp.max_tokens <= 0) gp.max_tokens = 128;

    std::vector<int> out;
    std::vector<int> recent(ids.end() - std::min<size_t>(ids.size(), 32), ids.end());
    int next = smp.sample(logits, gp, recent);
    std::string sent;
    int generated = 0;
    for (int i = 0; i < gp.max_tokens; i++) {
        if (s->stop.load()) break;
        if (next == s->tok.eos || next == 3 || (chat_mode && s->im_end >= 0 && next == s->im_end)) break;
        out.push_back(next);
        recent.push_back(next);
        generated++;
        // что дописалось в декодированном тексте (корректно по UTF-8)
        std::string full = s->tok.decode(out, true);
        if (full.size() > sent.size() && cb_mid && env && callback) {
            std::string delta = full.substr(sent.size());
            jstring js = env->NewStringUTF(delta.c_str());
            if (js != nullptr) {
                env->CallVoidMethod(callback, cb_mid, js);
                env->DeleteLocalRef(js);
            }
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
        sent = full;
        if ((int)ids.size() + generated >= ctx) break;
        if (i + 1 == gp.max_tokens) break;
        s->model.forward_token(next, st, hidden.data());
        s->model.logits_from_hidden(hidden.data(), logits);
        next = smp.sample(logits, gp, recent);
    }
    const auto t1 = std::chrono::steady_clock::now();
    double pre_s = std::chrono::duration<double>(t_mid - t0).count();
    double dec_s = std::chrono::duration<double>(t1 - t_mid).count();
    LOGI("prompt=%d gen=%d prefill=%.1fs (%.1f tok/s) decode=%.1fs (%.2f tok/s)", n_prompt, generated,
         pre_s, n_prompt / std::max(pre_s, 1e-9), dec_s, generated / std::max(dec_s, 1e-9));
    return sent;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_librenox_kotikmur_MurBridge_nativeLoad(JNIEnv* env, jclass, jstring jpath, jint n_threads, jint n_ctx) {
    std::string path = jstr(env, jpath);
    LOGI("nativeLoad(yingmao): %s threads=%d ctx=%d", path.c_str(), (int)n_threads, (int)n_ctx);
    try {
        auto* s = new Session();
        s->n_ctx = n_ctx > 0 ? (int)n_ctx : 1024;
        s->mp.load(path);
        s->tok.init(s->mp.header.at("tokenizer"));
        auto it = s->tok.special.find("<|im_end|>");
        if (it != s->tok.special.end()) s->im_end = it->second;
        s->model.wbits = 8;  // q8-веса во внешней памяти (mmap), без копирования
        s->model.threads = n_threads > 0 ? (int)n_threads : 4;
        s->model.gpu = false;
        s->model.load(s->mp);
        LOGI("loaded: layers=%d hidden=%d vocab=%d isa=%s threads=%d data=%.1f MB",
             s->model.cfg.num_hidden_layers, s->model.cfg.hidden_size, (int)s->tok.vocab.size(),
             s->model.cpu.isa.c_str(), s->model.cpu.threads, (double)s->mp.data_size() / 1e6);
        return reinterpret_cast<jlong>(s);
    } catch (const std::exception& e) {
        LOGE("load failed: %s", e.what());
        return 0;
    } catch (...) {
        LOGE("load failed: unknown");
        return 0;
    }
}

JNIEXPORT void JNICALL
Java_com_librenox_kotikmur_MurBridge_nativeFree(JNIEnv*, jclass, jlong handle) {
    auto* s = reinterpret_cast<Session*>(handle);
    if (s == nullptr) return;
    delete s;
}

JNIEXPORT jstring JNICALL
Java_com_librenox_kotikmur_MurBridge_nativeGenerate(JNIEnv* env, jclass, jlong handle, jstring jprompt,
                                                    jint max_tokens, jfloat temp, jint top_k, jfloat top_p,
                                                    jfloat repeat_penalty, jint seed) {
    auto* s = reinterpret_cast<Session*>(handle);
    std::string prompt = jstr(env, jprompt);
    GenParams p;
    p.max_tokens = max_tokens;
    p.temp = temp;
    p.top_k = top_k;
    p.top_p = top_p;
    p.repeat_penalty = repeat_penalty;
    p.seed = (uint32_t)seed;
    std::string out;
    try {
        out = generate_impl(s, prompt, p, nullptr, nullptr);
    } catch (const std::exception& e) {
        LOGE("generate failed: %s", e.what());
    }
    return env->NewStringUTF(out.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_librenox_kotikmur_MurBridge_nativeGenerateStream(JNIEnv* env, jclass, jlong handle, jstring jprompt,
                                                          jint max_tokens, jfloat temp, jint top_k, jfloat top_p,
                                                          jfloat repeat_penalty, jint seed, jobject callback) {
    auto* s = reinterpret_cast<Session*>(handle);
    std::string prompt = jstr(env, jprompt);
    GenParams p;
    p.max_tokens = max_tokens;
    p.temp = temp;
    p.top_k = top_k;
    p.top_p = top_p;
    p.repeat_penalty = repeat_penalty;
    p.seed = (uint32_t)seed;
    std::string out;
    try {
        out = generate_impl(s, prompt, p, env, callback);
    } catch (const std::exception& e) {
        LOGE("generateStream failed: %s", e.what());
    }
    return env->NewStringUTF(out.c_str());
}

JNIEXPORT jint JNICALL
Java_com_librenox_kotikmur_MurBridge_nativeCountTokens(JNIEnv* env, jclass, jlong handle, jstring jtext) {
    auto* s = reinterpret_cast<Session*>(handle);
    if (s == nullptr) return 0;
    std::string text = jstr(env, jtext);
    try {
        bool chat = text.find("<|im_start|>") != std::string::npos;
        return (jint)s->tok.encode_with_special(text, !chat).size();
    } catch (...) {
        return 0;
    }
}

JNIEXPORT void JNICALL
Java_com_librenox_kotikmur_MurBridge_nativeCancel(JNIEnv*, jclass, jlong handle) {
    auto* s = reinterpret_cast<Session*>(handle);
    if (s != nullptr) s->stop.store(true);
}

}  // extern "C"
