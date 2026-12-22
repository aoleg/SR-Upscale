// The options pane's two collapsible groups, "Stills" and "Videos" (video plan 12.3): when they open and close.
//
// The rule follows the kinds of item in the queue, not the item selected, and acts only when the queue moves from one
// of four states to another (pictures only, videos only, both, empty); between such moves the user's own clicks on
// the group headers stand. Plain C++, no WinRT: unit-tested.
#pragma once

#include <optional>

namespace srup_app
{
    enum class QueueKinds
    {
        Empty,
        Pictures, // pictures only
        Videos,   // videos only (unfinished jobs offered at start count)
        Both,
    };

    inline QueueKinds KindsOf(bool hasPictures, bool hasVideos)
    {
        return hasPictures && hasVideos ? QueueKinds::Both : hasPictures ? QueueKinds::Pictures : hasVideos ? QueueKinds::Videos : QueueKinds::Empty;
    }

    struct GroupsOpen
    {
        bool stills = true;
        bool videos = false;
        bool operator==(GroupsOpen const&) const = default;
    };

    // At the first start, before the user has opened or closed either group: Stills open, Videos closed.
    inline GroupsOpen FirstStartGroups() { return {true, false}; }

    // What the groups become when the queue's kinds go from `before` to `now`; nothing when they stay as they are
    // (no move between states, or the queue emptied: the groups stay as they were).
    inline std::optional<GroupsOpen> GroupsForQueue(QueueKinds before, QueueKinds now)
    {
        if (now == before) return std::nullopt;
        switch (now)
        {
        case QueueKinds::Pictures: return GroupsOpen{true, false};
        case QueueKinds::Videos: return GroupsOpen{false, true};
        case QueueKinds::Both: return GroupsOpen{true, true};
        case QueueKinds::Empty: break;
        }
        return std::nullopt;
    }
}
