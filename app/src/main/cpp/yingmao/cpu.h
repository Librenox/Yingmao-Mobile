// CPU-бэкенд «Теневой кот»: определение ISA, пул потоков, AVX2/FMA, AVX-VNNI, AVX-512 ядра,
// q8/q4-матрицы. Только стандартная библиотека C++17 (+ intrinsics на x86). Linux и Windows.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
#define YM_X86 1
#endif
#if defined(YM_X86)
#include <immintrin.h>
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define YM_NEON 1
#endif
#if defined(YM_X86) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#define YM_GNU_X86 1
#define YM_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define YM_TARGET_VNNI __attribute__((target("avx2,fma,avxvnni")))
#define YM_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
#define YM_TARGET_AVX512VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma")))
#else
#define YM_TARGET_AVX2
#define YM_TARGET_VNNI
#define YM_TARGET_AVX512
#define YM_TARGET_AVX512VNNI
#endif
// AVX2-ядра: GCC/Clang (runtime dispatch через target attr) или MSVC с /arch:AVX2
#if defined(YM_GNU_X86) || (defined(_MSC_VER) && defined(__AVX2__))
#define YM_HAVE_AVX2_KERNELS 1
#endif
// AVX-VNNI (Alder Lake+, Zen 4/5): только GCC/Clang (target attr)
#if defined(YM_GNU_X86)
#define YM_HAVE_VNNI_KERNELS 1
#define YM_HAVE_AVX512_KERNELS 1
#endif

namespace ym {

struct CpuInfo {
    bool avx2 = false;
    bool fma = false;
    bool avx512 = false;       // avx512f+bw+vl+dq (Zen 4/5, Intel SPR+)
    bool avx512vnni = false;   // AVX512-VNNI (Zen 4/5, Intel SPR+) — включён по умолчанию
    bool vnni = false;         // AVX-VNNI 256-bit (Intel Alder Lake+) — по желанию YINGMAO_VNNI=1
    int threads = 1;
    std::string isa = "scalar";
    std::string vendor;        // AMD / Intel / ...
    std::string gen;           // Zen 5 / Zen 4 / Zen 3 / ...
};

inline int env_threads(int def) {
    const char* e = std::getenv("YINGMAO_THREADS");
    if (e && *e) {
        int v = std::atoi(e);
        if (v >= 1) return v;
    }
    return def;
}

inline CpuInfo detect_cpu() {
    CpuInfo c;
#if defined(YM_GNU_X86)
    __builtin_cpu_init();
    c.avx2 = __builtin_cpu_supports("avx2") != 0;
    c.fma = __builtin_cpu_supports("fma") != 0;
    c.avx512 = c.avx2 && (__builtin_cpu_supports("avx512f") != 0) && (__builtin_cpu_supports("avx512bw") != 0) &&
               (__builtin_cpu_supports("avx512vl") != 0) && (__builtin_cpu_supports("avx512dq") != 0);
    c.avx512vnni = c.avx512 && (__builtin_cpu_supports("avx512vnni") != 0);
    if (__builtin_cpu_is("amd")) {
        c.vendor = "AMD";
    } else if (__builtin_cpu_is("intel")) {
        c.vendor = "Intel";
    }
#if __GNUC__ >= 15
    if (__builtin_cpu_is("znver5")) c.gen = "Zen 5";
    else
#endif
#if __GNUC__ >= 13
    if (__builtin_cpu_is("znver4")) c.gen = "Zen 4";
    else
#endif
#if __GNUC__ >= 11
    if (__builtin_cpu_is("znver3")) c.gen = "Zen 3";
    else
#endif
    if (__builtin_cpu_is("amd") && c.avx512) c.gen = "Zen 4/5";
    // AVX-VNNI 256-bit (Intel Alder Lake+, Zen 4/5): на GEMV чуть медленнее float-ядра (замерено на i3-12100F),
    // по умолчанию выключен; включается YINGMAO_VNNI=1. AVX512-VNNI включён по умолчанию (YINGMAO_VNNI=0 — выкл).
    const char* evnni = std::getenv("YINGMAO_VNNI");
    bool vnni_env_on = evnni && *evnni && *evnni != '0';
    bool vnni_env_off = evnni && *evnni == '0';
    c.vnni = c.avx2 && (__builtin_cpu_supports("avxvnni") != 0) && vnni_env_on;
    if (vnni_env_off) c.avx512vnni = false;
#elif defined(YM_HAVE_AVX2_KERNELS)
    // MSVC: собрано с /arch:AVX2 — бинарник требует AVX2+FMA (все CPU с 2013+)
    c.avx2 = true;
    c.fma = true;
#endif
    // Принудительный выбор ISA для тестов: YINGMAO_ISA=scalar|avx2|vnni|avx512
    const char* force = std::getenv("YINGMAO_ISA");
    if (force && *force) {
        std::string f(force);
        if (f == "scalar") { c.avx2 = c.fma = c.avx512 = c.vnni = false; }
        else if (f == "avx2") { c.avx2 = true; c.fma = true; c.avx512 = false; c.vnni = false; }
        else if (f == "vnni") { c.avx2 = true; c.fma = true; c.avx512 = false; c.vnni = true; }
        else if (f == "avx512") { c.avx2 = true; c.fma = true; c.avx512 = true; c.vnni = false; }
    }
    if (c.avx512) c.isa = c.avx512vnni ? "avx512+vnni" : "avx512";
    else if (c.vnni) c.isa = "avx2+fma+vnni";
    else if (c.avx2 && c.fma) c.isa = "avx2+fma";
#if defined(YM_NEON)
    else c.isa = "neon";
#else
    else c.isa = "scalar";
#endif
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    c.threads = env_threads((int)std::min(hw, 8u));
    return c;
}

// ---------------------------------------------------------------- пул потоков
class ThreadPool {
public:
    ThreadPool() = default;
    ~ThreadPool() { shutdown(); }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void init(int n_workers) {
        shutdown();
        n_workers = std::max(0, n_workers);
        workers_.reserve(n_workers);
        for (int i = 0; i < n_workers; i++) workers_.emplace_back([this] { worker_loop(); });
    }
    int size() const { return (int)workers_.size(); }

    // Выполняет fn(0..ntasks-1). Главный поток тоже участвует в работе.
    template <class F>
    void run(int ntasks, F&& fn) {
        if (ntasks <= 0) return;
        if (ntasks == 1 || workers_.empty()) {
            for (int i = 0; i < ntasks; i++) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = [&fn](int i) { fn(i); };
            ntasks_ = ntasks;
            next_.store(0, std::memory_order_relaxed);
            done_ = 0;
            gen_++;
        }
        cv_.notify_all();
        for (;;) {
            int i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= ntasks) break;
            fn(i);
        }
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return done_ == (int)workers_.size(); });
        job_ = nullptr;
    }

private:
    void worker_loop() {
        uint64_t mygen = 0;
        for (;;) {
            std::function<void(int)> job;
            int n = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != mygen || stop_; });
                if (stop_) return;
                mygen = gen_;
                job = job_;
                n = ntasks_;
            }
            if (job) {
                for (;;) {
                    int i = next_.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) break;
                    job(i);
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                done_++;
            }
            done_cv_.notify_one();
        }
    }

    void shutdown() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_++;
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
        stop_ = false;
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::function<void(int)> job_;
    int ntasks_ = 0;
    std::atomic<int> next_{0};
    int done_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

// ------------------------------------------------------------------- ядра
typedef float (*DotQ8Fn)(const int8_t*, const float*, const float*, int);
typedef float (*DotQ4Fn)(const uint8_t*, const float*, const float*, int);
typedef float (*DotF32Fn)(const float*, const float*, int);

inline float dot_q8_scalar(const int8_t* q, const float* sc, const float* x, int I) {
    float total = 0.0f;
    int nb = I / 32;
    for (int b = 0; b < nb; b++) {
        const int8_t* qb = q + b * 32;
        const float* xb = x + b * 32;
        float s = 0.0f;
        for (int j = 0; j < 32; j++) s += (float)qb[j] * xb[j];
        total += s * sc[b];
    }
    return total;
}

inline float dot_q4_scalar(const uint8_t* q, const float* sc, const float* x, int I) {
    float total = 0.0f;
    int nb = I / 32;
    for (int b = 0; b < nb; b++) {
        const uint8_t* qb = q + b * 16;
        const float* xb = x + b * 32;
        float s = 0.0f;
        for (int k = 0; k < 16; k++) {
            int lo = (int)(qb[k] & 0x0F) - 8;
            int hi = (int)(qb[k] >> 4) - 8;
            s += (float)lo * xb[k] + (float)hi * xb[k + 16];
        }
        total += s * sc[b];
    }
    return total;
}

inline void dot_q8x4_scalar(const int8_t* q, const float* sc, const float* x0, const float* x1,
                            const float* x2, const float* x3, float* out, int I) {
    int nb = I / 32;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int b = 0; b < nb; b++) {
        const int8_t* qb = q + b * 32;
        const float* p0 = x0 + b * 32; const float* p1 = x1 + b * 32;
        const float* p2 = x2 + b * 32; const float* p3 = x3 + b * 32;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int j = 0; j < 32; j++) {
            float w = (float)qb[j];
            s0 += w * p0[j]; s1 += w * p1[j]; s2 += w * p2[j]; s3 += w * p3[j];
        }
        float s = sc[b];
        a0 += s0 * s; a1 += s1 * s; a2 += s2 * s; a3 += s3 * s;
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
}

inline float dot_f32_scalar(const float* w, const float* x, int I) {
    float s = 0.0f;
    for (int i = 0; i < I; i++) s += w[i] * x[i];
    return s;
}

// ---------------------------------------------------------------- ARM NEON (aarch64/armv8)
#if defined(YM_NEON)
inline float hsum128_neon(float32x4_t v) {
    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(s, s), 0);
}

// int8-веса (блок 32 + f32 скейл), float-вход
inline float dot_q8_neon(const int8_t* q, const float* sc, const float* x, int I) {
    int nb = I / 32;
    float32x4_t total = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const int8_t* qb = q + (size_t)b * 32;
        const float* xb = x + (size_t)b * 32;
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        int8x8_t q0 = vld1_s8(qb), q1 = vld1_s8(qb + 8), q2 = vld1_s8(qb + 16), q3 = vld1_s8(qb + 24);
        int16x8_t w0 = vmovl_s8(q0), w1 = vmovl_s8(q1), w2 = vmovl_s8(q2), w3 = vmovl_s8(q3);
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), vld1q_f32(xb));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_high_s16(w0)), vld1q_f32(xb + 4));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), vld1q_f32(xb + 8));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_high_s16(w1)), vld1q_f32(xb + 12));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))), vld1q_f32(xb + 16));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_high_s16(w2)), vld1q_f32(xb + 20));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))), vld1q_f32(xb + 24));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_high_s16(w3)), vld1q_f32(xb + 28));
        float32x4_t s = vaddq_f32(s0, s1);
        total = vfmaq_f32(total, s, vdupq_n_f32(sc[b]));
    }
    return hsum128_neon(total);
}

// q4-веса (блок 32: 16 байт + f32 скейл)
inline float dot_q4_neon(const uint8_t* q, const float* sc, const float* x, int I) {
    int nb = I / 32;
    float32x4_t total = vdupq_n_f32(0.0f);
    const int8x16_t eight = vdupq_n_s8(8);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (int b = 0; b < nb; b++) {
        const uint8_t* qb = q + (size_t)b * 16;
        const float* xb = x + (size_t)b * 32;
        uint8x16_t v = vld1q_u8(qb);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, mask)), eight);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), eight);
        int16x8_t l0 = vmovl_s8(vget_low_s8(lo)), l1 = vmovl_s8(vget_high_s8(lo));
        int16x8_t h0 = vmovl_s8(vget_low_s8(hi)), h1 = vmovl_s8(vget_high_s8(hi));
        float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), vld1q_f32(xb));
        float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(l0)), vld1q_f32(xb + 4));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))), vld1q_f32(xb + 8));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_high_s16(l1)), vld1q_f32(xb + 12));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), vld1q_f32(xb + 16));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_high_s16(h0)), vld1q_f32(xb + 20));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), vld1q_f32(xb + 24));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_high_s16(h1)), vld1q_f32(xb + 28));
        total = vfmaq_f32(total, vaddq_f32(s0, s1), vdupq_n_f32(sc[b]));
    }
    return hsum128_neon(total);
}

inline float dot_f32_neon(const float* w, const float* x, int I) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= I; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(w + i + 8), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
    }
    for (; i + 4 <= I; i += 4) a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
    float s = hsum128_neon(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < I; i++) s += w[i] * x[i];
    return s;
}

inline void dot_q8x4_neon(const int8_t* q, const float* sc, const float* x0, const float* x1,
                          const float* x2, const float* x3, float* out, int I) {
    out[0] = dot_q8_neon(q, sc, x0, I);
    out[1] = dot_q8_neon(q, sc, x1, I);
    out[2] = dot_q8_neon(q, sc, x2, I);
    out[3] = dot_q8_neon(q, sc, x3, I);
}
#endif

// ---------------------------------------------------------------- AVX2+FMA
#if defined(YM_HAVE_AVX2_KERNELS)
YM_TARGET_AVX2 static inline float hsum256_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// int8-веса (блок 32 + f32 скейл) на float-входе.
YM_TARGET_AVX2 static float dot_q8_avx2(const int8_t* q, const float* sc, const float* x, int I) {
    int nb = I / 32;
    __m256 total = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const int8_t* qb = q + (size_t)b * 32;
        const float* xb = x + (size_t)b * 32;
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < 4; k++) {
            __m128i bytes = _mm_loadl_epi64((const __m128i*)(qb + k * 8));
            __m256 wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            __m256 xv = _mm256_loadu_ps(xb + k * 8);
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
        total = _mm256_fmadd_ps(acc, _mm256_set1_ps(sc[b]), total);
    }
    return hsum256_avx2(total);
}

YM_TARGET_AVX2 static inline __m256 q4_cvt8_avx2(__m128i bytes, __m256 eight) {
    __m256i v = _mm256_cvtepu8_epi32(bytes);
    v = _mm256_sub_epi32(v, _mm256_set1_epi32(8));
    (void)eight;
    return _mm256_cvtepi32_ps(v);
}

// q4-веса (блок 32 = 16 байт: младшие тетрады — элементы 0..15, старшие — 16..31).
YM_TARGET_AVX2 static float dot_q4_avx2(const uint8_t* q, const float* sc, const float* x, int I) {
    int nb = I / 32;
    __m256 total = _mm256_setzero_ps();
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (int b = 0; b < nb; b++) {
        const uint8_t* qb = q + (size_t)b * 16;
        const float* xb = x + (size_t)b * 32;
        __m128i packed = _mm_loadu_si128((const __m128i*)qb);
        __m128i lo = _mm_and_si128(packed, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        __m256 v0 = q4_cvt8_avx2(lo, _mm256_setzero_ps());
        __m256 v1 = q4_cvt8_avx2(_mm_srli_si128(lo, 8), _mm256_setzero_ps());
        __m256 v2 = q4_cvt8_avx2(hi, _mm256_setzero_ps());
        __m256 v3 = q4_cvt8_avx2(_mm_srli_si128(hi, 8), _mm256_setzero_ps());
        __m256 acc = _mm256_mul_ps(v0, _mm256_loadu_ps(xb));
        acc = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xb + 8), acc);
        acc = _mm256_fmadd_ps(v2, _mm256_loadu_ps(xb + 16), acc);
        acc = _mm256_fmadd_ps(v3, _mm256_loadu_ps(xb + 24), acc);
        total = _mm256_fmadd_ps(acc, _mm256_set1_ps(sc[b]), total);
    }
    return hsum256_avx2(total);
}

YM_TARGET_AVX2 static float dot_f32_avx2(const float* w, const float* x, int I) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= I; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), a1);
    }
    for (; i + 8 <= I; i += 8)
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
    float s = hsum256_avx2(_mm256_add_ps(a0, a1));
    for (; i < I; i++) s += w[i] * x[i];
    return s;
}
#endif

// 4 токена за проход по строке весов: int8→float распаковывается один раз, x грузится 4 потоками.
#if defined(YM_HAVE_AVX2_KERNELS)
YM_TARGET_AVX2 static void dot_q8x4_avx2(const int8_t* q, const float* sc, const float* x0, const float* x1,
                                         const float* x2, const float* x3, float* out, int I) {
    int nb = I / 32;
    __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps(), t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const int8_t* qb = q + (size_t)b * 32;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int k = 0; k < 4; k++) {
            __m128i bytes = _mm_loadl_epi64((const __m128i*)(qb + k * 8));
            __m256 wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            size_t off = (size_t)b * 32 + k * 8;
            s0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + off), s0);
            s1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + off), s1);
            s2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + off), s2);
            s3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + off), s3);
        }
        __m256 scv = _mm256_set1_ps(sc[b]);
        t0 = _mm256_fmadd_ps(s0, scv, t0);
        t1 = _mm256_fmadd_ps(s1, scv, t1);
        t2 = _mm256_fmadd_ps(s2, scv, t2);
        t3 = _mm256_fmadd_ps(s3, scv, t3);
    }
    out[0] = hsum256_avx2(t0); out[1] = hsum256_avx2(t1);
    out[2] = hsum256_avx2(t2); out[3] = hsum256_avx2(t3);
}
#endif

// ---------------------------------------------------------------- AVX-VNNI
#if defined(YM_HAVE_VNNI_KERNELS)
// int8-веса × int8-активации: VPDPBUSD (вес как unsigned = w+128, активация signed int8).
YM_TARGET_VNNI static float dot_q8_vnni256(const int8_t* q, const float* sw, const int8_t* xq, const float* sx,
                                        const int* sumx, int I) {
    int nb = I / 32;
    const __m256i sign = _mm256_set1_epi8((char)0x80);
    float tot = 0.0f;
    for (int b = 0; b < nb; b++) {
        __m256i wv = _mm256_loadu_si256((const __m256i*)(q + (size_t)b * 32));
        __m256i wu = _mm256_xor_si256(wv, sign);  // w + 128 (unsigned)
        __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + (size_t)b * 32));
        __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xv);
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        int dot = _mm_cvtsi128_si32(s) - 128 * sumx[b];
        tot += (float)dot * (sw[b] * sx[b]);
    }
    return tot;
}
#endif

// ---------------------------------------------------------------- AVX-512
#if defined(YM_HAVE_AVX512_KERNELS)
YM_TARGET_AVX512 static float dot_q8_avx512(const int8_t* q, const float* sc, const float* x, int I) {
    int nb = I / 32;
    __m512 total = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const int8_t* qb = q + (size_t)b * 32;
        const float* xb = x + (size_t)b * 32;
        __m512i w0 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)qb));
        __m512i w1 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qb + 16)));
        __m512 acc = _mm512_mul_ps(_mm512_cvtepi32_ps(w0), _mm512_loadu_ps(xb));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(w1), _mm512_loadu_ps(xb + 16), acc);
        total = _mm512_fmadd_ps(acc, _mm512_set1_ps(sc[b]), total);
    }
    return _mm512_reduce_add_ps(total);
}

YM_TARGET_AVX512 static float dot_q4_avx512(const uint8_t* q, const float* sc, const float* x, int I) {
    int nb = I / 32;
    __m512 total = _mm512_setzero_ps();
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m512i eight = _mm512_set1_epi32(8);
    for (int b = 0; b < nb; b++) {
        const uint8_t* qb = q + (size_t)b * 16;
        const float* xb = x + (size_t)b * 32;
        __m128i packed = _mm_loadu_si128((const __m128i*)qb);
        __m128i lo = _mm_and_si128(packed, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        __m512 v0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo), eight));
        __m512 v1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi), eight));
        __m512 acc = _mm512_mul_ps(v0, _mm512_loadu_ps(xb));
        acc = _mm512_fmadd_ps(v1, _mm512_loadu_ps(xb + 16), acc);
        total = _mm512_fmadd_ps(acc, _mm512_set1_ps(sc[b]), total);
    }
    return _mm512_reduce_add_ps(total);
}

YM_TARGET_AVX512 static float dot_f32_avx512(const float* w, const float* x, int I) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= I; i += 32) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i), a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 16), _mm512_loadu_ps(x + i + 16), a1);
    }
    for (; i + 16 <= I; i += 16)
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i), a0);
    float s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; i < I; i++) s += w[i] * x[i];
    return s;
}
#endif

// q8 через AVX512-VNNI: 64 байта (2 блока по 32) за один VPDPBUSD zmm.
#if defined(YM_HAVE_AVX512_KERNELS)
YM_TARGET_AVX512VNNI static float dot_q8_vnni_avx512(const int8_t* q, const float* sw, const int8_t* xq,
                                                     const float* sx, const int* sumx, int I) {
    int nb = I / 32;
    const __m512i sign = _mm512_set1_epi8((char)0x80);
    __m512 total = _mm512_setzero_ps();
    int b = 0;
    for (; b + 2 <= nb; b += 2) {
        __m512i wv = _mm512_loadu_si512((const void*)(q + (size_t)b * 32));
        __m512i wu = _mm512_xor_si512(wv, sign);  // w + 128 (unsigned)
        __m512i xv = _mm512_loadu_si512((const void*)(xq + (size_t)b * 32));
        __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, xv);
        __m512i corr = _mm512_mask_set1_epi32(_mm512_set1_epi32(128 * sumx[b + 1]), 0xFF, 128 * sumx[b]);
        __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc, corr));
        float s0 = sw[b] * sx[b];
        float s1 = sw[b + 1] * sx[b + 1];
        __m512 sv = _mm512_mask_blend_ps(0xFF, _mm512_set1_ps(s1), _mm512_set1_ps(s0));
        total = _mm512_fmadd_ps(f, sv, total);
    }
    float tot = _mm512_reduce_add_ps(total);
    for (; b < nb; b++) {
        const int8_t* qb = q + (size_t)b * 32;
        const int8_t* xb = xq + (size_t)b * 32;
        int dot = 0;
        for (int j = 0; j < 32; j++) dot += (int)qb[j] * (int)xb[j];
        tot += (float)(dot - 128 * sumx[b]) * (sw[b] * sx[b]);
    }
    return tot;
}
#endif

#if defined(YM_HAVE_AVX512_KERNELS)
YM_TARGET_AVX512 static void dot_q8x4_avx512(const int8_t* q, const float* sc, const float* x0, const float* x1,
                                            const float* x2, const float* x3, float* out, int I) {
    int nb = I / 32;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const int8_t* qb = q + (size_t)b * 32;
        __m512i w0 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)qb));
        __m512i w1 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qb + 16)));
        __m512 wf0 = _mm512_cvtepi32_ps(w0), wf1 = _mm512_cvtepi32_ps(w1);
        size_t off = (size_t)b * 32;
        __m512 s0 = _mm512_fmadd_ps(wf1, _mm512_loadu_ps(x0 + off + 16), _mm512_mul_ps(wf0, _mm512_loadu_ps(x0 + off)));
        __m512 s1 = _mm512_fmadd_ps(wf1, _mm512_loadu_ps(x1 + off + 16), _mm512_mul_ps(wf0, _mm512_loadu_ps(x1 + off)));
        __m512 s2 = _mm512_fmadd_ps(wf1, _mm512_loadu_ps(x2 + off + 16), _mm512_mul_ps(wf0, _mm512_loadu_ps(x2 + off)));
        __m512 s3 = _mm512_fmadd_ps(wf1, _mm512_loadu_ps(x3 + off + 16), _mm512_mul_ps(wf0, _mm512_loadu_ps(x3 + off)));
        __m512 scv = _mm512_set1_ps(sc[b]);
        a0 = _mm512_fmadd_ps(s0, scv, a0); a1 = _mm512_fmadd_ps(s1, scv, a1);
        a2 = _mm512_fmadd_ps(s2, scv, a2); a3 = _mm512_fmadd_ps(s3, scv, a3);
    }
    out[0] = _mm512_reduce_add_ps(a0); out[1] = _mm512_reduce_add_ps(a1);
    out[2] = _mm512_reduce_add_ps(a2); out[3] = _mm512_reduce_add_ps(a3);
}
#endif

typedef float (*DotQ8VnniFn)(const int8_t*, const float*, const int8_t*, const float*, const int*, int);
typedef void (*DotQ8x4Fn)(const int8_t*, const float*, const float*, const float*, const float*, const float*, float*, int);

struct Kernels {
    DotQ8Fn dot_q8 = dot_q8_scalar;
    DotQ4Fn dot_q4 = dot_q4_scalar;
    DotF32Fn dot_f32 = dot_f32_scalar;
    DotQ8VnniFn dot_q8_vnni = nullptr;  // q8-матвек через VNNI (если доступно)
    DotQ8x4Fn dot_q8x4 = &dot_q8x4_scalar;  // батчевый префилл: 4 токена за проход по строке
    bool vnni = false;
    void init(const CpuInfo& c) {
#if defined(YM_NEON)
        dot_q8 = &dot_q8_neon;
        dot_q4 = &dot_q4_neon;
        dot_f32 = &dot_f32_neon;
        dot_q8x4 = &dot_q8x4_neon;
        dot_q8_vnni = nullptr;
        vnni = false;
        (void)c;
        return;
#endif
#if defined(YM_HAVE_AVX512_KERNELS)
        if (c.avx512) {
            dot_q8 = &dot_q8_avx512;
            dot_q4 = &dot_q4_avx512;
            dot_f32 = &dot_f32_avx512;
            dot_q8x4 = &dot_q8x4_avx512;
#if defined(YM_HAVE_AVX512_KERNELS)
            if (c.avx512vnni) dot_q8_vnni = &dot_q8_vnni_avx512;
#endif
            vnni = dot_q8_vnni != nullptr;
            return;
        }
#endif
#if defined(YM_HAVE_AVX2_KERNELS)
        if (c.avx2 && c.fma) {
            dot_q8 = &dot_q8_avx2;
            dot_q4 = &dot_q4_avx2;
            dot_f32 = &dot_f32_avx2;
            dot_q8x4 = &dot_q8x4_avx2;
#if defined(YM_HAVE_VNNI_KERNELS)
            if (c.vnni) dot_q8_vnni = &dot_q8_vnni256;
#endif
            vnni = dot_q8_vnni != nullptr;
            return;
        }
#endif
        (void)c;
        dot_q8 = &dot_q8_scalar;
        dot_q4 = &dot_q4_scalar;
        dot_f32 = &dot_f32_scalar;
        dot_q8_vnni = nullptr;
        dot_q8x4 = &dot_q8x4_scalar;
        vnni = false;
    }
};

inline Kernels& kernels() {
    static Kernels k;
    return k;
}

// --------------------------------------------------------------- матрица весов
enum class WMode { F32, Q8, Q4 };

struct QMat {
    int O = 0, I = 0;
    WMode mode = WMode::F32;
    std::vector<int8_t> q;    // Q8: O*I
    std::vector<uint8_t> q4;  // Q4: O*I/2
    std::vector<float> scale; // [O * (I/32)]
    std::vector<float> f;     // F32
    const int8_t* q_ext = nullptr;  // q8-веса во внешней памяти (mmap), без копирования
    int gpu_id = -1;          // id матрицы в Vulkan-бэкенде (-1 = только CPU)

    void init_f32(std::vector<float>&& src, int o, int i) {
        O = o; I = i; mode = WMode::F32;
        f = std::move(src);
        q.clear(); q4.clear(); scale.clear(); gpu_id = -1; q_ext = nullptr;
    }

    void init_q8(const float* src, int o, int i) {
        O = o; I = i; mode = WMode::Q8;
        int nb = I / 32;
        q.resize((size_t)O * I);
        scale.resize((size_t)O * nb);
        for (int r = 0; r < O; r++) {
            const float* row = src + (size_t)r * I;
            int8_t* qr = q.data() + (size_t)r * I;
            float* sr = scale.data() + (size_t)r * nb;
            for (int b = 0; b < nb; b++) {
                const float* blk = row + b * 32;
                float amax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    float a = std::fabs(blk[j]);
                    if (a > amax) amax = a;
                }
                float s = amax / 127.0f;
                sr[b] = s;
                float inv = s > 0.0f ? 1.0f / s : 0.0f;
                int8_t* qb = qr + b * 32;
                for (int j = 0; j < 32; j++) {
                    long v = std::lround(blk[j] * inv);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    qb[j] = (int8_t)v;
                }
            }
        }
        f.clear(); q4.clear(); gpu_id = -1; q_ext = nullptr;
    }

    // Готовая q8-матрица (например, прямо из .mur q8_0): q уже в порядке [O][I] блоками 32, scale [O][I/32].
    void init_q8_raw(std::vector<int8_t>&& qq, std::vector<float>&& ss, int o, int i) {
        O = o; I = i; mode = WMode::Q8;
        q = std::move(qq);
        scale = std::move(ss);
        f.clear(); q4.clear(); gpu_id = -1; q_ext = nullptr;
    }

    void init_q4(const float* src, int o, int i) {
        O = o; I = i; mode = WMode::Q4;
        int nb = I / 32;
        q4.resize((size_t)O * (I / 2));
        scale.resize((size_t)O * nb);
        for (int r = 0; r < O; r++) {
            const float* row = src + (size_t)r * I;
            uint8_t* qr = q4.data() + (size_t)r * (I / 2);
            float* sr = scale.data() + (size_t)r * nb;
            for (int b = 0; b < nb; b++) {
                const float* blk = row + b * 32;
                float amax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    float a = std::fabs(blk[j]);
                    if (a > amax) amax = a;
                }
                float s = amax / 7.0f;
                sr[b] = s;
                float inv = s > 0.0f ? 1.0f / s : 0.0f;
                int v[32];
                for (int j = 0; j < 32; j++) {
                    long t = std::lround(blk[j] * inv);
                    if (t > 7) t = 7;
                    if (t < -8) t = -8;
                    v[j] = (int)t + 8;
                }
                uint8_t* qb = qr + b * 16;
                for (int k = 0; k < 16; k++) qb[k] = (uint8_t)(v[k] | (v[k + 16] << 4));
            }
        }
        f.clear(); q.clear(); gpu_id = -1; q_ext = nullptr;
    }

    // q8-матрица как view на mmap: int8-веса не копируются, скейлы (f16→f32) — маленький вектор.
    void init_q8_view(const int8_t* ext_q, const uint16_t* scales_f16, std::vector<float>&& ss, int o, int i) {
        O = o; I = i; mode = WMode::Q8;
        q_ext = ext_q;
        q.clear();
        scale = std::move(ss);
        f.clear(); q4.clear(); gpu_id = -1;
        (void)scales_f16;
    }

    void row_to_f32(int r, float* out) const {
        if (mode == WMode::F32) {
            std::memcpy(out, f.data() + (size_t)r * I, (size_t)I * sizeof(float));
            return;
        }
        int nb = I / 32;
        const float* sr = scale.data() + (size_t)r * nb;
        if (mode == WMode::Q8) {
            const int8_t* qr = (q_ext ? q_ext : q.data()) + (size_t)r * I;
            for (int b = 0; b < nb; b++) {
                float s = sr[b];
                const int8_t* qb = qr + b * 32;
                for (int j = 0; j < 32; j++) out[b * 32 + j] = (float)qb[j] * s;
            }
        } else {
            const uint8_t* qr = q4.data() + (size_t)r * (I / 2);
            for (int b = 0; b < nb; b++) {
                float s = sr[b];
                const uint8_t* qb = qr + b * 16;
                for (int k = 0; k < 16; k++) {
                    out[b * 32 + k] = (float)((int)(qb[k] & 0x0F) - 8) * s;
                    out[b * 32 + k + 16] = (float)((int)(qb[k] >> 4) - 8) * s;
                }
            }
        }
    }

    inline float dot_row(int r, const float* x, const Kernels& k) const {
        int nb = I / 32;
        const float* sr = scale.data() + (size_t)r * nb;
        if (mode == WMode::Q8) return k.dot_q8((q_ext ? q_ext : q.data()) + (size_t)r * I, sr, x, I);
        if (mode == WMode::Q4) return k.dot_q4(q4.data() + (size_t)r * (I / 2), sr, x, I);
        return k.dot_f32(f.data() + (size_t)r * I, x, I);
    }
};

inline void parallel_rows(ThreadPool& pool, int O, long long work, const std::function<void(int, int)>& fn) {
    const int nthreads = pool.size() + 1;
    if (work < 200000 || nthreads <= 1) {
        fn(0, O);
        return;
    }
    int tasks = std::min(O, nthreads * 4);
    pool.run(tasks, [&](int t) {
        int r0 = (int)((long long)O * t / tasks);
        int r1 = (int)((long long)O * (t + 1) / tasks);
        fn(r0, r1);
    });
}

// Матрично-векторное умножение y = W @ x (AVX2/AVX-512/scalar, параллельно по строкам).
inline void matvec_q(float* y, const QMat& W, const float* x, ThreadPool& pool, const Kernels& k) {
    const int O = W.O;
    const long long work = (long long)W.O * W.I;
#if defined(YM_HAVE_VNNI_KERNELS) || defined(YM_HAVE_AVX512_KERNELS)
    if (W.mode == WMode::Q8 && k.dot_q8_vnni && work >= 200000 && (W.I % 32) == 0) {
        // Квантуем активации в int8 (блок 32) и считаем через VPDPBUSD
        const int I = W.I, nb = I / 32;
        std::vector<int8_t> xq(I);
        std::vector<float> sx(nb);
        std::vector<int> sumx(nb);
        for (int b = 0; b < nb; b++) {
            const float* xb = x + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = std::fabs(xb[j]);
                if (a > amax) amax = a;
            }
            float s = amax / 127.0f;
            sx[b] = s;
            float inv = s > 0.0f ? 1.0f / s : 0.0f;
            int sm = 0;
            for (int j = 0; j < 32; j++) {
                long v = std::lround(xb[j] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                xq[b * 32 + j] = (int8_t)v;
                sm += (int)v;
            }
            sumx[b] = sm;
        }
        DotQ8VnniFn fn = k.dot_q8_vnni;
        parallel_rows(pool, O, work, [&](int r0, int r1) {
            for (int o = r0; o < r1; o++) {
                y[o] = fn(W.q.data() + (size_t)o * I, W.scale.data() + (size_t)o * nb, xq.data(),
                          sx.data(), sumx.data(), I);
            }
        });
        return;
    }
#endif
    parallel_rows(pool, O, work, [&](int r0, int r1) {
        for (int o = r0; o < r1; o++) y[o] = W.dot_row(o, x, k);
    });
}

// Батчевый матвек CPU: Y[t*O+o] = dot(W[o], X[t*I+t]), t=0..T-1.
// Строка весов читается один раз на 4 токена (dot_q8x4); для q4/f32 — обычные ядра построчно.
inline void matvec_q_batch(float* Y, const QMat& W, const float* X, int T, ThreadPool& pool, const Kernels& k, int row_chunk = 8) {
    const int O = W.O, I = W.I;
    const long long work = (long long)O * I;
    (void)row_chunk;
    parallel_rows(pool, O, work, [&](int r0, int r1) {
        for (int o = r0; o < r1; o++) {
            if (W.mode == WMode::Q8) {
                const int8_t* q = (W.q_ext ? W.q_ext : W.q.data()) + (size_t)o * I;
                const float* sc = W.scale.data() + (size_t)o * (I / 32);
                int t = 0;
                for (; t + 4 <= T; t += 4) {
                    float out[4];
                    k.dot_q8x4(q, sc, X + (size_t)t * I, X + (size_t)(t + 1) * I, X + (size_t)(t + 2) * I,
                               X + (size_t)(t + 3) * I, out, I);
                    Y[(size_t)t * O + o] = out[0]; Y[(size_t)(t + 1) * O + o] = out[1];
                    Y[(size_t)(t + 2) * O + o] = out[2]; Y[(size_t)(t + 3) * O + o] = out[3];
                }
                for (; t < T; t++) Y[(size_t)t * O + o] = W.dot_row(o, X + (size_t)t * I, k);
            } else {
                for (int t = 0; t < T; t++) Y[(size_t)t * O + o] = W.dot_row(o, X + (size_t)t * I, k);
            }
        }
    });
}

}  // namespace ym
