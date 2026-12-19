// The report of a run in "Auto (training buckets)" with output to a copy of the folder tree: _sr-upscale-report.csv in
// the copy's top folder, one line per picture finished or skipped, appended and flushed as the run goes, so a stopped
// run keeps what it did and a resumed one adds to it. UTF-8 with a byte-order mark, comma-separated, one header line.
// Plain C++ with no WinRT dependency, so it can be tested on its own.
#pragma once

#include <set>
#include <string_view>
#include <string>
#include <vector>

#include "Buckets.h"

namespace srup_app
{
    inline constexpr wchar_t kReportFileName[] = L"_sr-upscale-report.csv";

    // The columns, in order.
    std::vector<std::string> const& ReportColumns();

    // One line: a value per column (UTF-8), empty where nothing applies.
    struct ReportRow
    {
        std::vector<std::string> values; // as many as ReportColumns()
    };

    // A field as CSV writes it: quoted when it holds a comma, a quote or a line break, quotes doubled.
    std::string CsvField(std::string const& value);

    // Appends `row` to the report at `path`: a new file gets the byte-order mark and the header first. The file is
    // opened, written and closed for each line, so every line is on disk once this returns. False when it cannot be
    // written.
    bool AppendReportRow(std::wstring const& path, ReportRow const& row);

    // What the report says about one picture.
    struct ReportFacts
    {
        std::string source;  // relative to the dropped folder
        std::string result;  // relative to the copy; empty when skipped or failed
        std::string status;  // "saved", "skipped", "failed"
        std::string note;
        PixelSize sourceSize;
        BucketSettings settings;
        InputPlan plan;      // the placement, the recipe and the input
        int32_t tiles = 0;   // the job's own count
        bool bwMeasured = false;
        double bwResidue = 0;
        bool blackAndWhite = false;
        PictureMeasures measures; // task 5's columns, empty when not measured
        // Restore colors (ColorRestore.h): the weight applied and the change the colour model measured; empty when it
        // is off or there was no estimate.
        bool colorMeasured = false;
        double colorWeight = 0;
        double colorChange = 0;
    };
    ReportRow MakeReportRow(ReportFacts const& facts);

    // The rows of a CSV text (quoted fields with commas, quotes and line breaks read back); a byte-order mark is skipped.
    std::vector<std::vector<std::string>> ParseCsv(std::string_view text);

    // The sources a report already lists with `status` ("skipped"): a resumed run does not list a picture skipped
    // earlier again. Empty when the file is missing.
    std::set<std::string> ReportSourcesWith(std::wstring const& path, std::string const& status);

    // Numbers as the report writes them: integers plainly, measurements with up to 3 decimals.
    std::string ReportNumber(double v, int decimals = 3);
}
