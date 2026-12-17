#include "json.h"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace srup {

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}

    Json parse_document() {
        Json v = parse_value(0);
        skip_ws();
        if (pos_ != s_.size()) fail("trailing characters");
        return v;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    [[noreturn]] void fail(const char* what) {
        throw std::runtime_error(std::string("JSON parse error at offset ") + std::to_string(pos_) + ": " + what);
    }
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_;
    }
    char peek() {
        skip_ws();
        if (pos_ >= s_.size()) fail("unexpected end");
        return s_[pos_];
    }
    void expect(char c) {
        if (peek() != c) fail("unexpected character");
        ++pos_;
    }
    bool match_word(const char* w) {
        size_t n = std::char_traits<char>::length(w);
        if (s_.substr(pos_, n) == w) {
            pos_ += n;
            return true;
        }
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > s_.size()) fail("short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else fail("bad hex digit");
        }
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos_ >= s_.size()) fail("unterminated string");
            char c = s_[pos_++];
            if (c == '"') break;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (pos_ >= s_.size()) fail("bad escape");
            char e = s_[pos_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                        pos_ += 2;
                        uint32_t lo = parse_hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return out;
    }

    Json parse_value(int depth) {
        if (depth > 64) fail("nesting too deep");
        Json v;
        char c = peek();
        if (c == '{') {
            ++pos_;
            v.type_ = Json::Type::Object;
            if (peek() == '}') {
                ++pos_;
                return v;
            }
            while (true) {
                std::string key = parse_string();
                expect(':');
                v.object_[key] = parse_value(depth + 1);
                char d = peek();
                ++pos_;
                if (d == '}') break;
                if (d != ',') fail("expected , or }");
            }
        } else if (c == '[') {
            ++pos_;
            v.type_ = Json::Type::Array;
            if (peek() == ']') {
                ++pos_;
                return v;
            }
            while (true) {
                v.array_.push_back(parse_value(depth + 1));
                char d = peek();
                ++pos_;
                if (d == ']') break;
                if (d != ',') fail("expected , or ]");
            }
        } else if (c == '"') {
            v.type_ = Json::Type::String;
            v.string_ = parse_string();
        } else if (match_word("true")) {
            v.type_ = Json::Type::Bool;
            v.bool_ = true;
        } else if (match_word("false")) {
            v.type_ = Json::Type::Bool;
        } else if (match_word("null")) {
            v.type_ = Json::Type::Null;
        } else {
            size_t start = pos_;
            while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '-' ||
                                        s_[pos_] == '+' || s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E'))
                ++pos_;
            if (start == pos_) fail("unexpected token");
            std::string num(s_.substr(start, pos_ - start));
            char* end = nullptr;
            v.number_ = std::strtod(num.c_str(), &end);
            if (end != num.c_str() + num.size()) fail("bad number");
            v.type_ = Json::Type::Number;
        }
        return v;
    }
};

Json Json::parse(std::string_view text) { return JsonParser(text).parse_document(); }

double Json::number() const {
    if (type_ != Type::Number) throw std::runtime_error("JSON value is not a number");
    return number_;
}
bool Json::boolean() const {
    if (type_ != Type::Bool) throw std::runtime_error("JSON value is not a boolean");
    return bool_;
}
const std::string& Json::str() const {
    if (type_ != Type::String) throw std::runtime_error("JSON value is not a string");
    return string_;
}
const std::vector<Json>& Json::array() const {
    if (type_ != Type::Array) throw std::runtime_error("JSON value is not an array");
    return array_;
}
const std::map<std::string, Json>& Json::object() const {
    if (type_ != Type::Object) throw std::runtime_error("JSON value is not an object");
    return object_;
}
bool Json::has(const std::string& key) const { return type_ == Type::Object && object_.count(key) != 0; }
const Json* Json::find(const std::string& key) const {
    if (type_ != Type::Object) return nullptr;
    auto it = object_.find(key);
    return it == object_.end() ? nullptr : &it->second;
}
const Json& Json::operator[](const std::string& key) const {
    const Json* v = find(key);
    if (!v) throw std::runtime_error("JSON key missing: " + key);
    return *v;
}

}  // namespace srup
