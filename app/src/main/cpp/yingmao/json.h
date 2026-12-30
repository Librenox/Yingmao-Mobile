// Минимальный JSON-парсер для заголовка MurPack.
#pragma once
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* get(const std::string& k) const {
        if (type != OBJ) return nullptr;
        for (const auto& p : obj)
            if (p.first == k) return &p.second;
        return nullptr;
    }
    const JVal& at(const std::string& k) const {
        const JVal* p = get(k);
        if (!p) throw std::runtime_error("json: нет ключа " + k);
        return *p;
    }
    bool has(const std::string& k) const { return get(k) != nullptr; }
    double d(double def = 0.0) const { return type == NUM ? num : def; }
    long long i(long long def = 0) const { return type == NUM ? (long long)num : def; }
    const std::string& s() const { return str; }
};

class JParser {
    const std::string& t;
    size_t p = 0;
    [[noreturn]] void err(const char* m) { throw std::runtime_error(std::string("json: ") + m + " @" + std::to_string(p)); }
    void ws() {
        while (p < t.size() && (t[p] == ' ' || t[p] == '\n' || t[p] == '\r' || t[p] == '\t')) p++;
    }
    static void put_utf8(std::string& o, uint32_t c) {
        if (c < 0x80) o.push_back((char)c);
        else if (c < 0x800) { o.push_back((char)(0xC0 | (c >> 6))); o.push_back((char)(0x80 | (c & 63))); }
        else if (c < 0x10000) { o.push_back((char)(0xE0 | (c >> 12))); o.push_back((char)(0x80 | ((c >> 6) & 63))); o.push_back((char)(0x80 | (c & 63))); }
        else { o.push_back((char)(0xF0 | (c >> 18))); o.push_back((char)(0x80 | ((c >> 12) & 63))); o.push_back((char)(0x80 | ((c >> 6) & 63))); o.push_back((char)(0x80 | (c & 63))); }
    }
    uint32_t hex4() {
        if (p + 4 > t.size()) err("hex");
        uint32_t v = 0;
        for (int k = 0; k < 4; k++) {
            char c = t[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else err("hex digit");
        }
        return v;
    }
    std::string parse_string() {
        if (t[p] != '"') err("строка");
        p++;
        std::string o;
        while (p < t.size()) {
            char c = t[p++];
            if (c == '"') return o;
            if (c != '\\') { o.push_back(c); continue; }
            if (p >= t.size()) err("escape");
            char e = t[p++];
            switch (e) {
                case '"': o.push_back('"'); break;
                case '\\': o.push_back('\\'); break;
                case '/': o.push_back('/'); break;
                case 'b': o.push_back('\b'); break;
                case 'f': o.push_back('\f'); break;
                case 'n': o.push_back('\n'); break;
                case 'r': o.push_back('\r'); break;
                case 't': o.push_back('\t'); break;
                case 'u': {
                    uint32_t c = hex4();
                    if (c >= 0xD800 && c <= 0xDBFF && p + 2 <= t.size() && t[p] == '\\' && t[p + 1] == 'u') {
                        p += 2;
                        uint32_t lo = hex4();
                        c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    put_utf8(o, c);
                    break;
                }
                default: err("escape char");
            }
        }
        err("конец строки");
    }
    JVal parse_value() {
        ws();
        if (p >= t.size()) err("конец");
        JVal v;
        char c = t[p];
        if (c == 'n') { if (t.compare(p, 4, "null") != 0) err("null"); p += 4; v.type = JVal::NUL; }
        else if (c == 't') { if (t.compare(p, 4, "true") != 0) err("true"); p += 4; v.type = JVal::BOOL; v.b = true; }
        else if (c == 'f') { if (t.compare(p, 5, "false") != 0) err("false"); p += 5; v.type = JVal::BOOL; v.b = false; }
        else if (c == '"') { v.type = JVal::STR; v.str = parse_string(); }
        else if (c == '[') {
            v.type = JVal::ARR;
            p++;
            ws();
            if (t[p] == ']') { p++; return v; }
            while (true) {
                v.arr.push_back(parse_value());
                ws();
                if (p >= t.size()) err("]");
                if (t[p] == ',') { p++; continue; }
                if (t[p] == ']') { p++; break; }
                err("array");
            }
        } else if (c == '{') {
            v.type = JVal::OBJ;
            p++;
            ws();
            if (t[p] == '}') { p++; return v; }
            while (true) {
                ws();
                std::string k = parse_string();
                ws();
                if (p >= t.size() || t[p] != ':') err(":");
                p++;
                JVal val = parse_value();
                v.obj.emplace_back(std::move(k), std::move(val));
                ws();
                if (p >= t.size()) err("}");
                if (t[p] == ',') { p++; continue; }
                if (t[p] == '}') { p++; break; }
                err("object");
            }
        } else {
            size_t s = p;
            if (t[p] == '-') p++;
            while (p < t.size() && ((t[p] >= '0' && t[p] <= '9') || t[p] == '.' || t[p] == 'e' || t[p] == 'E' || t[p] == '+' || t[p] == '-')) p++;
            if (p == s) err("число");
            v.type = JVal::NUM;
            v.num = std::stod(t.substr(s, p - s));
        }
        return v;
    }
public:
    explicit JParser(const std::string& s) : t(s) {}
    JVal parse() {
        JVal v = parse_value();
        ws();
        return v;
    }
};

inline JVal parse_json(const std::string& s) { return JParser(s).parse(); }
