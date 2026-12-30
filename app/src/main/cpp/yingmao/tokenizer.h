// Байтовый BPE-токенизатор (GPT-2-стиль) из заголовка MurPack.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "json.h"

class ByteBPETokenizer {
public:
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> tok2id;
    std::vector<std::pair<std::string, std::string>> merges;
    std::unordered_map<std::string, int> rank;
    int bos = 1, eos = 2, pad = 0;
    std::unordered_map<std::string, int> special;

    std::string byte_enc[256];
    int dec[512];

    void init(const JVal& tk) {
        vocab.clear();
        tok2id.clear();
        merges.clear();
        rank.clear();
        special.clear();
        for (const auto& v : tk.at("vocab").arr) vocab.push_back(v.s());
        for (int i = 0; i < (int)vocab.size(); i++) tok2id[vocab[i]] = i;
        for (const auto& m : tk.at("merges").arr) {
            const std::string& s = m.s();
            size_t sp = s.find(' ');
            if (sp == std::string::npos) continue;
            std::string a = s.substr(0, sp), b = s.substr(sp + 1);
            rank[a + " " + b] = (int)merges.size();
            merges.emplace_back(a, b);
        }
        if (tk.has("bos")) bos = (int)tk.at("bos").i();
        if (tk.has("eos")) eos = (int)tk.at("eos").i();
        if (tk.has("pad")) pad = (int)tk.at("pad").i();
        if (tk.has("special_tokens"))
            for (const auto& p : tk.at("special_tokens").obj) special[p.first] = (int)p.second.i();
        build_byte_tables();
    }

    static void put_utf8(std::string& o, uint32_t c) {
        if (c < 0x80) o.push_back((char)c);
        else if (c < 0x800) { o.push_back((char)(0xC0 | (c >> 6))); o.push_back((char)(0x80 | (c & 63))); }
        else if (c < 0x10000) { o.push_back((char)(0xE0 | (c >> 12))); o.push_back((char)(0x80 | ((c >> 6) & 63))); o.push_back((char)(0x80 | (c & 63))); }
        else { o.push_back((char)(0xF0 | (c >> 18))); o.push_back((char)(0x80 | ((c >> 12) & 63))); o.push_back((char)(0x80 | ((c >> 6) & 63))); o.push_back((char)(0x80 | (c & 63))); }
    }

    void build_byte_tables() {
        for (int i = 0; i < 512; i++) dec[i] = -1;
        bool in_bs[256] = {false};
        std::vector<int> bs, cs;
        for (int b = '!'; b <= '~'; b++) { bs.push_back(b); in_bs[b] = true; }
        for (int b = 0xA1; b <= 0xAC; b++) { bs.push_back(b); in_bs[b] = true; }
        for (int b = 0xAE; b <= 0xFF; b++) { bs.push_back(b); in_bs[b] = true; }
        cs = bs;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (!in_bs[b]) { bs.push_back(b); cs.push_back(256 + n); n++; }
        }
        for (size_t i = 0; i < bs.size(); i++) {
            byte_enc[bs[i]].clear();
            put_utf8(byte_enc[bs[i]], (uint32_t)cs[i]);
            if (cs[i] < 512) dec[cs[i]] = bs[i];
        }
    }

    // --- Unicode-классификация (приближение \p{L}, \p{N}, \s) ---
    static bool is_space(uint32_t c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' || c == 0x85 ||
               c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
               c == 0x202F || c == 0x205F || c == 0x3000;
    }
    static bool is_digit(uint32_t c) {
        return (c >= '0' && c <= '9') || (c >= 0x0660 && c <= 0x0669) || (c >= 0x06F0 && c <= 0x06F9);
    }
    static bool is_letter(uint32_t c) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
        if (c < 0x80) return false;
        if (c >= 0xC0 && c <= 0x24F) return c != 0xD7 && c != 0xF7;           // Latin-1/Extended
        if (c >= 0x370 && c <= 0x52F) return true;                            // Greek, Cyrillic
        if (c >= 0x531 && c <= 0x58F) return true;                            // Armenian
        if (c >= 0x5D0 && c <= 0x5EA) return true;                            // Hebrew
        if (c >= 0x620 && c <= 0x64A) return true;                            // Arabic
        if (c >= 0x1E00 && c <= 0x1FFF) return true;                          // Latin/Greek extended
        if (c >= 0x3041 && c <= 0x30FF) return true;                          // Kana
        if (c >= 0x3400 && c <= 0x9FFF) return true;                          // CJK
        if (c >= 0xAC00 && c <= 0xD7A3) return true;                          // Hangul
        if (c >= 0xF900 && c <= 0xFAFF) return true;
        return false;
    }

    // Разбиение строки на UTF-8 кодовые точки.
    static std::vector<uint32_t> to_cp(const std::string& s) {
        std::vector<uint32_t> o;
        size_t i = 0;
        while (i < s.size()) {
            uint8_t c = (uint8_t)s[i];
            uint32_t cp;
            int len;
            if (c < 0x80) { cp = c; len = 1; }
            else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
            else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
            else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
            else { cp = 0xFFFD; len = 1; }
            if (len > 1) {
                if (i + len > s.size()) { len = 1; cp = 0xFFFD; }
                else for (int k = 1; k < len; k++) cp = (cp << 6) | ((uint8_t)s[i + k] & 0x3F);
            }
            o.push_back(cp);
            i += len;
        }
        return o;
    }

    static std::string cp_utf8(uint32_t c) {
        std::string o;
        put_utf8(o, c);
        return o;
    }

    // GPT-2 pre-tokenizer: выделяем куски (как regex 's|'t|...| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)
    static std::vector<std::string> pretokenize(const std::string& text) {
        std::vector<std::string> pieces;
        auto cps = to_cp(text);
        size_t i = 0, n = cps.size();
        auto piece = [&](size_t a, size_t b) {
            std::string s;
            for (size_t k = a; k < b; k++) s += cp_utf8(cps[k]);
            pieces.push_back(s);
        };
        // тип: 1 буква, 2 цифра, 3 прочее-не-пробел
        auto cls = [](uint32_t c) -> int {
            if (is_space(c)) return 0;
            if (is_letter(c)) return 1;
            if (is_digit(c)) return 2;
            return 3;
        };
        while (i < n) {
            uint32_t c = cps[i];
            // контракции 's 't 're 've 'm 'll 'd
            if (c == '\'') {
                static const char* sufs[] = {"s", "t", "re", "ve", "m", "ll", "d"};
                bool ok = false;
                for (const char* sf : sufs) {
                    size_t L = strlen(sf);
                    if (i + L < n) {
                        bool m = true;
                        for (size_t k = 0; k < L; k++) if (cps[i + 1 + k] > 127 || (char)cps[i + 1 + k] != sf[k]) { m = false; break; }
                        if (m) { piece(i, i + 1 + L); i += 1 + L; ok = true; break; }
                    }
                }
                if (ok) continue;
            }
            // одиночный пробел прилипает к следующему куску: ' ?\p{L}+' и т.п.
            if (c == ' ' && i + 1 < n && cls(cps[i + 1]) != 0) {
                int t = cls(cps[i + 1]);
                size_t j = i + 2;
                while (j < n && cls(cps[j]) == t) j++;
                piece(i, j);
                i = j;
                continue;
            }
            if (cls(c) == 0) {
                // серия пробельных символов
                size_t j = i;
                while (j < n && cls(cps[j]) == 0) j++;
                if (j < n && j - i > 1) {
                    piece(i, j - 1);
                    i = j - 1;  // последний пробел прилипнет к следующему куску
                } else {
                    piece(i, j);
                    i = j;
                }
                continue;
            }
            int t = cls(c);
            size_t j = i + 1;
            while (j < n && cls(cps[j]) == t) j++;
            piece(i, j);
            i = j;
        }
        return pieces;
    }

    std::vector<std::string> bpe_piece(const std::string& raw) const {
        // байтовая кодировка
        std::string mapped;
        for (unsigned char b : raw) mapped += byte_enc[b];
        // на символы (UTF-8)
        std::vector<std::string> syms;
        auto cps = to_cp(mapped);
        for (uint32_t c : cps) syms.push_back(cp_utf8(c));
        if (syms.size() <= 1) return syms;
        while (true) {
            int best = -1;
            size_t bi = 0;
            for (size_t i = 0; i + 1 < syms.size(); i++) {
                auto it = rank.find(syms[i] + " " + syms[i + 1]);
                if (it != rank.end() && (best < 0 || it->second < best)) { best = it->second; bi = i; }
            }
            if (best < 0) break;
            const std::string a = syms[bi], b = syms[bi + 1];
            std::vector<std::string> ns;
            for (size_t i = 0; i < syms.size();) {
                if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                    ns.push_back(a + b);
                    i += 2;
                } else {
                    ns.push_back(syms[i]);
                    i++;
                }
            }
            syms.swap(ns);
        }
        return syms;
    }

    // Кодирование текста с распознаванием спецтокенов вида <|im_start|> и т.п.
    std::vector<int> encode_with_special(const std::string& text, bool add_bos = true) const {
        std::vector<int> ids;
        if (add_bos) ids.push_back(bos);
        size_t i = 0;
        while (i < text.size()) {
            // ищем ближайший спецтокен
            size_t best_pos = std::string::npos, best_len = 0;
            int best_id = -1;
            for (const auto& kv : special) {
                size_t p = text.find(kv.first, i);
                if (p != std::string::npos && (p < best_pos || (p == best_pos && kv.first.size() > best_len))) {
                    best_pos = p; best_len = kv.first.size(); best_id = kv.second;
                }
            }
            // также <|...|> из словаря, если нет в special
            if (best_pos == std::string::npos) {
                size_t p = text.find("<|", i);
                while (p != std::string::npos) {
                    size_t q = text.find("|>", p + 2);
                    if (q == std::string::npos) break;
                    std::string cand = text.substr(p, q + 2 - p);
                    auto it = tok2id.find(cand);
                    if (it != tok2id.end()) {
                        best_pos = p; best_len = cand.size(); best_id = it->second; break;
                    }
                    p = text.find("<|", p + 2);
                }
            }
            if (best_pos == std::string::npos) {
                auto rest = encode_plain(text.substr(i));
                ids.insert(ids.end(), rest.begin(), rest.end());
                break;
            }
            if (best_pos > i) {
                auto part = encode_plain(text.substr(i, best_pos - i));
                ids.insert(ids.end(), part.begin(), part.end());
            }
            ids.push_back(best_id);
            i = best_pos + best_len;
        }
        return ids;
    }

    std::vector<int> encode_plain(const std::string& text) const {
        std::vector<int> ids;
        for (const auto& pc : pretokenize(text)) {
            for (const auto& sym : bpe_piece(pc)) {
                auto it = tok2id.find(sym);
                if (it == tok2id.end()) throw std::runtime_error("токен не найден в словаре: " + sym);
                ids.push_back(it->second);
            }
        }
        return ids;
    }

    std::vector<int> encode(const std::string& text, bool add_bos = true) const {
        std::vector<int> ids;
        if (add_bos) ids.push_back(bos);
        for (const auto& pc : pretokenize(text)) {
            for (const auto& sym : bpe_piece(pc)) {
                auto it = tok2id.find(sym);
                if (it == tok2id.end()) throw std::runtime_error("токен не найден в словаре: " + sym);
                ids.push_back(it->second);
            }
        }
        return ids;
    }

    std::string decode(const std::vector<int>& ids, bool skip_special = true) const {
        std::string bytes;
        for (int id : ids) {
            if (id < 0 || id >= (int)vocab.size()) continue;
            const std::string& t = vocab[id];
            if (skip_special) {
                // спецтокены вида <|...|>
                if (t.size() >= 4 && t[0] == '<' && t[1] == '|' && t[t.size() - 2] == '|' && t[t.size() - 1] == '>') continue;
            }
            for (uint32_t c : to_cp(t)) {
                if (c < 512 && dec[c] >= 0) bytes.push_back((char)dec[c]);
            }
        }
        // битые UTF-8 байты -> '?'
        std::string out;
        size_t i = 0;
        while (i < bytes.size()) {
            uint8_t c = (uint8_t)bytes[i];
            int len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
            bool ok = len > 0 && i + len <= bytes.size();
            if (ok) for (int k = 1; k < len; k++) if (((uint8_t)bytes[i + k] & 0xC0) != 0x80) ok = false;
            if (!ok) { out.push_back('?'); i++; continue; }
            out.append(bytes, i, len);
            i += len;
        }
        return out;
    }
};
