// Загрузчик MurPack (.mur): заголовок + тензоры в float32.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <string>
#include <unordered_map>
#include <vector>
#include "json.h"

struct RawTensor {
    std::string name, dtype;
    std::vector<long long> shape;
    size_t offset = 0, nbytes = 0;
    long long numel() const {
        long long n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) out = sign;
        else {
            float f = (float)man / 1024.0f * std::ldexp(1.0f, -14);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000 | (man << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

class MurPack {
public:
    JVal header;
    std::vector<RawTensor> tensors;
    std::vector<uint8_t> data_own;  // fallback (Windows) — файл читается в память
    const uint8_t* dptr = nullptr;  // указатель на данные тензоров (mmap на Linux)
    size_t dsize = 0;
    void* mmap_ptr = nullptr;
    size_t mmap_len = 0;
    std::unordered_map<std::string, const RawTensor*> index;

    MurPack() = default;
    ~MurPack() { close_map(); }
    MurPack(const MurPack&) = delete;
    MurPack& operator=(const MurPack&) = delete;
    void close_map() {
#if !defined(_WIN32)
        if (mmap_ptr && mmap_len) munmap(mmap_ptr, mmap_len);
#endif
        mmap_ptr = nullptr; mmap_len = 0; dptr = nullptr; dsize = 0;
    }
    size_t data_size() const { return dsize; }

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("не открыть файл " + path);
        char magic[8];
        f.read(magic, 8);
        if (std::memcmp(magic, "MURPACK1", 8) != 0) throw std::runtime_error("не MurPack (magic)");
        uint32_t hlen = 0;
        f.read((char*)&hlen, 4);
        std::string hb(hlen, '\0');
        f.read(hb.data(), hlen);
        header = parse_json(hb);
        if (header.at("arch").s() != "mur") throw std::runtime_error("архитектура не mur: " + header.at("arch").s());
        std::streampos pos = f.tellg();
        size_t data_start = ((size_t)pos + 63) / 64 * 64;
        f.seekg(0, std::ios::end);
        size_t fsize = (size_t)f.tellg();
        if (fsize < data_start) throw std::runtime_error("битый файл");
        close_map();
        dsize = fsize - data_start;
        f.close();
#if !defined(_WIN32)
        // mmap: файл не копируется в RAM; страницы подгружаются ОС по мере чтения (важно для моделей 100 ГБ+)
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            void* p = mmap(nullptr, dsize, PROT_READ, MAP_PRIVATE, fd, (off_t)data_start);
            ::close(fd);
            if (p != MAP_FAILED) { mmap_ptr = p; mmap_len = dsize; dptr = (const uint8_t*)p; }
        }
#endif
        if (!dptr) {
            std::ifstream f2(path, std::ios::binary);
            data_own.resize(dsize);
            f2.seekg((std::streamoff)data_start);
            f2.read((char*)data_own.data(), (std::streamsize)dsize);
            dptr = data_own.data();
        }
        (void)f;
        for (const auto& e : header.at("tensors").arr) {
            RawTensor t;
            t.name = e.at("name").s();
            t.dtype = e.at("dtype").s();
            for (const auto& d : e.at("shape").arr) t.shape.push_back((long long)d.i());
            t.offset = (size_t)e.at("offset").i();
            t.nbytes = (size_t)e.at("nbytes").i();
            if (t.offset + t.nbytes > dsize) throw std::runtime_error("тензор за пределами файла: " + t.name);
            tensors.push_back(t);
        }
        for (const auto& t : tensors) index[t.name] = &t;
    }

    const RawTensor* find(const std::string& name) const {
        auto it = index.find(name);
        return it == index.end() ? nullptr : it->second;
    }

    // Возвращает тензор как float32 (максимум по элементам). Пустой вектор, если тензора нет.
    std::vector<float> get_f32(const std::string& name) const {
        const RawTensor* t = find(name);
        if (!t) return {};
        return decode(*t);
    }

    // Прямое чтение q8_0 (блок 32 + f16-скейлы в конце) без распаковки в f32.
    bool get_q8(const std::string& name, std::vector<int8_t>& q, std::vector<float>& sc) const {
        const RawTensor* t = find(name);
        if (!t || t->dtype != "q8_0") return false;
        long long n = t->numel();
        if (n % 32 != 0) throw std::runtime_error("q8_0: размер не кратен 32: " + name);
        long long nb = n / 32;
        const uint8_t* p = dptr + t->offset;
        q.resize((size_t)n);
        std::memcpy(q.data(), p, (size_t)n);
        sc.resize((size_t)nb);
        const uint16_t* scales = (const uint16_t*)(p + nb * 32);
        for (long long b = 0; b < nb; b++) sc[(size_t)b] = f16_to_f32(scales[b]);
        return true;
    }

    // Нулевая копия: указатель на int8-веса q8_0 прямо в mmap + f16-скейлы (для ленивых экспертов MoE).
    struct Q8View { const int8_t* q = nullptr; const uint16_t* scales = nullptr; long long nb = 0; bool valid = false; };
    Q8View q8_view(const std::string& name) const {
        Q8View v;
        const RawTensor* t = find(name);
        if (!t || t->dtype != "q8_0") return v;
        long long n = t->numel();
        if (n % 32 != 0) return v;
        v.nb = n / 32;
        v.q = (const int8_t*)(dptr + t->offset);
        v.scales = (const uint16_t*)(dptr + t->offset + v.nb * 32);
        v.valid = true;
        return v;
    }

    std::vector<float> decode(const RawTensor& t) const {
        long long n = t.numel();
        std::vector<float> out((size_t)n);
        const uint8_t* p = dptr + t.offset;
        if (t.dtype == "f32") {
            std::memcpy(out.data(), p, (size_t)n * 4);
        } else if (t.dtype == "f16") {
            const uint16_t* q = (const uint16_t*)p;
            for (long long i = 0; i < n; i++) out[(size_t)i] = f16_to_f32(q[i]);
        } else if (t.dtype == "bf16") {
            const uint16_t* q = (const uint16_t*)p;
            for (long long i = 0; i < n; i++) {
                uint32_t u = (uint32_t)q[i] << 16;
                float f;
                std::memcpy(&f, &u, 4);
                out[(size_t)i] = f;
            }
        } else if (t.dtype == "q8_0") {
            // блок 32: 32 int8, затем в конце все f16-скейлы (по блоку)
            long long nb = n / 32;
            const int8_t* q = (const int8_t*)p;
            const uint16_t* scales = (const uint16_t*)(p + nb * 32);
            for (long long b = 0; b < nb; b++) {
                float s = f16_to_f32(scales[b]);
                for (int j = 0; j < 32; j++) out[(size_t)(b * 32 + j)] = (float)q[b * 32 + j] * s;
            }
        } else if (t.dtype == "q4_0") {
            // блок 32: 16 байт (lo nibble = веса 0..15, hi nibble = 16..31; значение = nibble-8), затем f16-скейлы
            long long nb = n / 32;
            const uint8_t* q = p;
            const uint16_t* scales = (const uint16_t*)(p + nb * 16);
            for (long long b = 0; b < nb; b++) {
                float s = f16_to_f32(scales[b]);
                for (int k = 0; k < 16; k++) {
                    uint8_t byte = q[b * 16 + k];
                    out[(size_t)(b * 32 + k)] = (float)((int)(byte & 0x0F) - 8) * s;
                    out[(size_t)(b * 32 + 16 + k)] = (float)((int)(byte >> 4) - 8) * s;
                }
            }
        } else {
            throw std::runtime_error("неизвестный dtype: " + t.dtype);
        }
        return out;
    }
};
