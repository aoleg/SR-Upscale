// Tests of the result names shared by the app and srupscale-cli's batch mode (ResultNames.cpp), and of the app's
// output path for a queue item (Queue.cpp, OutputPathFor), which is built on them.
#include <set>
#include <string>

#include "Queue.h"
#include "ResultNames.h"
#include "Settings.h"
#include "test.h"

using namespace srup_app;

TEST(result_names_recognise_earlier_results) {
    CHECK(IsEarlierResultName(L"photo_upscaled.png", L"upscaled"));
    CHECK(IsEarlierResultName(L"C:\\pics\\photo_UPSCALED.jpg", L"upscaled"));  // any case, with a folder
    CHECK(IsEarlierResultName(L"photo_upscaled_2.png", L"upscaled"));          // numbered
    CHECK(IsEarlierResultName(L"photo_upscaled_17.webp", L"upscaled"));
    CHECK(!IsEarlierResultName(L"photo.png", L"upscaled"));
    CHECK(!IsEarlierResultName(L"_upscaled.png", L"upscaled"));               // the suffix alone is a name, not a result
    CHECK(!IsEarlierResultName(L"photo_upscaled_x.png", L"upscaled"));         // not a number
    CHECK(!IsEarlierResultName(L"photo_upscaled_.png", L"upscaled"));
    CHECK(!IsEarlierResultName(L"photo_upscaled.png", L""));                   // an empty suffix matches nothing
    CHECK(IsEarlierResultName(L"photo_x2.png", L"x2"));
}

TEST(result_names_build_the_stem_and_number) {
    CHECK(ResultStem(L"photo.jpg", L"upscaled") == L"photo_upscaled");
    CHECK(ResultStem(L"C:\\a.b\\photo.v2.jpg", L"upscaled") == L"photo.v2_upscaled");  // the last dot only, folder dropped
    CHECK(ResultStem(L".hidden", L"upscaled") == L".hidden_upscaled");               // a leading dot is not an extension
    // a result upscaled again continues the numbering instead of a second suffix
    CHECK(ResultStem(L"photo_upscaled.png", L"upscaled") == L"photo_upscaled");
    CHECK(ResultStem(L"photo_Upscaled_3.png", L"upscaled") == L"photo_Upscaled");
    CHECK(NumberedResultName(L"photo_upscaled", 1, L".png") == L"photo_upscaled.png");
    CHECK(NumberedResultName(L"photo_upscaled", 2, L".jpg") == L"photo_upscaled_2.jpg");
}

TEST(result_names_clean_the_suffix) {
    CHECK(CleanSuffix(L"upscaled") == L"upscaled");
    CHECK(CleanSuffix(L"_x2") == L"x2");
    CHECK(CleanSuffix(L" a/b:c* ") == L"abc");
    CHECK(CleanSuffix(L"big.") == L"big");
    CHECK(CleanSuffix(L"") == L"upscaled");
    CHECK(CleanSuffix(L"__") == L"upscaled");
    CHECK(CleanSuffix(L"\x7f\x1fok") == L"\x7fok");  // control characters below 32 go
}

TEST(result_names_find_tree_copies_beside_their_source) {
    const std::vector<std::wstring> names = {L"photos", L"Photos_Upscaled", L"other_upscaled"};
    CHECK(IsTreeCopyBeside(L"Photos_Upscaled", names, L"upscaled"));
    CHECK(!IsTreeCopyBeside(L"other_upscaled", names, L"upscaled"));  // no "other" beside it
    CHECK(!IsTreeCopyBeside(L"photos", names, L"upscaled"));
    CHECK(!IsTreeCopyBeside(L"Photos_Upscaled", names, L""));
}

TEST(output_path_numbers_past_taken_names) {
    Settings s;
    s.suffix = L"upscaled";
    s.outputFormat = OutputFormat::Png;
    QueueItem item;
    item.path = L"C:\\pics\\photo.jpg";
    std::set<std::wstring> reserved;
    const std::set<std::wstring> on_disk = {L"c:\\pics\\photo_upscaled.png"};
    const auto exists = [&](std::wstring const& p) { return on_disk.count(LowerInvariant(p)) != 0; };
    CHECK(OutputPathFor(item, s, exists, reserved) == L"C:\\pics\\photo_upscaled_2.png");
    CHECK(OutputPathFor(item, s, exists, reserved) == L"C:\\pics\\photo_upscaled_3.png");  // _2 is reserved now
    // a result upscaled again: the next free number after its own name
    QueueItem again;
    again.path = L"C:\\pics\\photo_upscaled_3.png";
    std::set<std::wstring> fresh;
    CHECK(OutputPathFor(again, s, exists, fresh) == L"C:\\pics\\photo_upscaled_2.png");
}

// An unfinished video job is looked for as "<stem>*.srjob", so the stem must begin every name its output can have.
TEST(output_stem_begins_every_output_path) {
    Settings s;
    s.suffix = L"upscaled";
    QueueItem item;
    const auto begins = [&](wchar_t const* source, wchar_t const* stem) {
        item.path = source;
        const std::wstring found = OutputStemFor(item, s);
        if (found != stem) return false;
        std::set<std::wstring> reserved;
        for (int i = 0; i < 4; ++i)
            if (OutputPathFor(item, s, nullptr, reserved, L".mp4").compare(0, found.size(), found) != 0) return false;
        return true;
    };
    CHECK(begins(L"C:\\v\\clip.mov", L"C:\\v\\clip_upscaled"));
    CHECK(begins(L"C:\\v\\clip_upscaled.mp4", L"C:\\v\\clip_upscaled"));  // itself a result: numbered from 2
    CHECK(begins(L"C:\\v\\clip_upscaled_2.mp4", L"C:\\v\\clip_upscaled"));
    s.outputLocation = OutputLocation::Folder;
    s.outputFolder = L"D:\\out";
    item.relativeDir = L"sub";
    CHECK(begins(L"C:\\v\\sub\\clip.mp4", L"D:\\out\\sub\\clip_upscaled"));
}
