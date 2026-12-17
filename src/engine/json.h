// Minimal JSON reader for safetensors headers and config files.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace srup {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() = default;
    static Json parse(std::string_view text);  // throws std::runtime_error

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }
    bool is_bool() const { return type_ == Type::Bool; }

    double number() const;
    bool boolean() const;
    const std::string& str() const;
    const std::vector<Json>& array() const;
    const std::map<std::string, Json>& object() const;

    bool has(const std::string& key) const;
    const Json& operator[](const std::string& key) const;  // throws if missing
    const Json* find(const std::string& key) const;         // nullptr if missing

private:
    Type type_ = Type::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    std::vector<Json> array_;
    std::map<std::string, Json> object_;

    friend class JsonParser;
};

}  // namespace srup
