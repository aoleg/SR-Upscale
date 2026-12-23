// Tests of "Output as a copy of the folder tree" (TreeCopy.cpp): which source has a result name, and which copies are
// refused before the run.
#include <string>
#include <vector>

#include <windows.h>

#include "TreeCopy.h"
#include "test.h"

using namespace srup_app;

namespace {

QueueItem InTree(uint64_t id, std::wstring const& path, ItemKind kind = ItemKind::Picture)
{
    QueueItem q;
    q.id = id;
    q.kind = kind;
    q.path = path;
    q.root = L"C:\\set";
    return q;
}

// PlanTreeCopy with folders that hold nothing.
std::vector<TreeCopyStep> Plan(std::vector<QueueItem> const& queue, std::vector<uint64_t> const& run)
{
    Settings s;
    s.outputLocation = OutputLocation::TreeCopy;
    auto nothing = [](std::wstring const&) { return std::vector<std::wstring>(); };
    FolderFiles sources({}, nothing), targets({}, nothing);
    return PlanTreeCopy(queue, run, s, sources, targets);
}

}

// A video's result goes elsewhere (OutputPathFor), so a video never takes the name of a picture with the same stem.
TEST(tree_copy_video_takes_no_picture_name)
{
    std::vector<QueueItem> const queue = {InTree(1, L"C:\\set\\clip.mp4", ItemKind::Video), InTree(2, L"C:\\set\\clip.png"),
                                          InTree(3, L"C:\\set\\clip.webp")};
    auto const steps = Plan(queue, {2, 3});
    CHECK(steps.size() == 2);
    if (steps.size() != 2) return;
    CHECK(steps[0].id == 2 && steps[0].action == TreeCopyAction::Run);
    CHECK(steps[1].id == 3 && steps[1].action == TreeCopyAction::Collision); // two pictures still collide
    CHECK(steps[1].firstSource == L"C:\\set\\clip.png");
}

// The copy of a share's root would be another share, which no program can create: refused like a drive's root.
TEST(tree_copy_of_a_share_root_is_refused)
{
    Settings s;
    s.outputLocation = OutputLocation::TreeCopy;
    CHECK(CheckTreeCopy({L"\\\\nas\\photos"}, s).problem == TreeCopyProblem::NoFolderName);
    CHECK(CheckTreeCopy({L"\\\\nas\\photos\\"}, s).problem == TreeCopyProblem::NoFolderName);
    CHECK(CheckTreeCopy({L"D:\\"}, s).problem == TreeCopyProblem::NoFolderName);
    CHECK(TreeCopyRootFor(L"\\\\nas\\photos\\set", s) == L"\\\\nas\\photos\\set_upscaled");
    CHECK(CheckTreeCopy({L"\\\\nas\\photos\\set"}, s).problem == TreeCopyProblem::None);
    CHECK(TreeCopyRootFor(L"D:\\set", s) == L"D:\\set_upscaled");
    s.treeCopyFolder = L"E:\\out"; // a chosen folder can hold the copy of a whole share
    CHECK(TreeCopyRootFor(L"\\\\nas\\photos", s) == L"E:\\out\\photos_upscaled");
}
