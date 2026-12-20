#include "Report.h"

#include <windows.h>

#include <cmath>
#include <cstdio>
#include <fstream>

namespace srup_app
{
    std::vector<std::string> const& ReportColumns()
    {
        static std::vector<std::string> const columns = {
            "source",       "result",       "status",        "note",         "source_width", "source_height",  "trainer",
            "resolution",   "tier",         "bucket_width",  "bucket_height", "crop_left",   "crop_top",       "crop_width",
            "crop_height",  "scale",        "recipe",        "input_width",  "input_height", "tiles",          "creativity",
            "black_and_white", "bw_residue", "screen_score", "screen_period", "top",         "grain",          "slider",
            "color_weight", "color_change"};
        return columns;
    }

    std::string CsvField(std::string const& v)
    {
        if (v.find_first_of(",\"\r\n") == std::string::npos) return v;
        std::string out = "\"";
        for (char c : v)
        {
            if (c == '"') out += '"';
            out += c;
        }
        return out + "\"";
    }

    std::string ReportNumber(double v, int decimals)
    {
        if (!std::isfinite(v)) return {};
        if (v == std::floor(v) && std::abs(v) < 1e15) return std::to_string(static_cast<long long>(v));
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
        std::string s = buf;
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
        return s;
    }

    ReportRow MakeReportRow(ReportFacts const& f)
    {
        auto i = [](int64_t v) { return std::to_string(v); };
        InputPlan const& p = f.plan;
        bool const placed = f.sourceSize.w > 0;
        ReportRow row;
        row.values = {
            f.source,
            f.result,
            f.status,
            f.note,
            placed ? i(f.sourceSize.w) : "",
            placed ? i(f.sourceSize.h) : "",
            f.settings.trainer == Trainer::Musubi ? "musubi_tuner" : "ai_toolkit",
            i(f.settings.resolution),
            placed ? i(p.placement.tier) : "",
            placed ? i(p.placement.bucket.w) : "",
            placed ? i(p.placement.bucket.h) : "",
            placed ? i(p.placement.crop.left) : "",
            placed ? i(p.placement.crop.top) : "",
            placed ? i(p.placement.crop.width) : "",
            placed ? i(p.placement.crop.height) : "",
            placed && !p.skipped ? i(p.scale) : "",
            placed && !p.skipped ? RecipeKey(p.choice.recipe) : "",
            placed && !p.skipped ? i(p.input.w) : "",
            placed && !p.skipped ? i(p.input.h) : "",
            f.tiles > 0 ? i(f.tiles) : "",
            i(f.settings.creativity),
            f.bwMeasured ? (f.blackAndWhite ? "1" : "0") : "",
            f.bwMeasured ? ReportNumber(f.bwResidue) : "",
            f.measures.screenMeasured ? ReportNumber(f.measures.screenScore) : "",
            f.measures.screenMeasured ? ReportNumber(f.measures.screenPeriod) : "",
            f.measures.detailMeasured ? ReportNumber(f.measures.top) : "",
            f.measures.detailMeasured ? ReportNumber(f.measures.grain) : "",
            f.measures.screenMeasured || f.measures.detailMeasured ? i(f.settings.slider) : "",
            f.colorMeasured ? ReportNumber(f.colorWeight) : "",
            f.colorMeasured ? ReportNumber(f.colorChange) : "",
        };
        return row;
    }

    std::vector<std::vector<std::string>> ParseCsv(std::string_view text)
    {
        if (text.size() >= 3 && text.substr(0, 3) == "\xEF\xBB\xBF") text.remove_prefix(3);
        std::vector<std::vector<std::string>> rows;
        std::vector<std::string> row;
        std::string field;
        bool quoted = false, any = false;
        for (size_t i = 0; i < text.size(); ++i)
        {
            char const c = text[i];
            if (quoted)
            {
                if (c == '"' && i + 1 < text.size() && text[i + 1] == '"')
                {
                    field += '"';
                    ++i;
                }
                else if (c == '"') quoted = false;
                else field += c;
                continue;
            }
            if (c == '"') quoted = any = true;
            else if (c == ',')
            {
                row.push_back(std::move(field));
                field.clear();
                any = true;
            }
            else if (c == '\r' || c == '\n')
            {
                if (c == '\r' && i + 1 < text.size() && text[i + 1] == '\n') ++i;
                if (any || !field.empty())
                {
                    row.push_back(std::move(field));
                    rows.push_back(std::move(row));
                }
                row.clear();
                field.clear();
                any = false;
            }
            else
            {
                field += c;
                any = true;
            }
        }
        if (any || !field.empty())
        {
            row.push_back(std::move(field));
            rows.push_back(std::move(row));
        }
        return rows;
    }

    std::set<std::string> ReportSourcesWith(std::wstring const& path, std::string const& status)
    {
        std::set<std::string> out;
        std::ifstream f(path, std::ios::binary);
        if (!f) return out;
        std::string const text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto const rows = ParseCsv(text);
        for (size_t i = 1; i < rows.size(); ++i) // after the header
            if (rows[i].size() > 2 && rows[i][2] == status) out.insert(rows[i][0]);
        return out;
    }

    bool AppendReportRow(std::wstring const& path, ReportRow const& row)
    {
        HANDLE f = CreateFileW(path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) return false;
        bool const created = GetLastError() != ERROR_ALREADY_EXISTS;
        LARGE_INTEGER size{};
        bool const empty = created || (GetFileSizeEx(f, &size) && size.QuadPart == 0);
        std::string text;
        auto line = [&text](std::vector<std::string> const& values) {
            for (size_t i = 0; i < values.size(); ++i)
            {
                if (i) text += ',';
                text += CsvField(values[i]);
            }
            text += "\r\n";
        };
        if (empty)
        {
            text = "\xEF\xBB\xBF";
            line(ReportColumns());
        }
        std::vector<std::string> values = row.values;
        values.resize(ReportColumns().size());
        line(values);
        DWORD written = 0;
        bool const ok = WriteFile(f, text.data(), DWORD(text.size()), &written, nullptr) && written == text.size();
        CloseHandle(f);
        return ok;
    }
}
