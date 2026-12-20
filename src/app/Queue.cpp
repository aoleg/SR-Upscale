#include <windows.h>
#include <shlwapi.h>

#include "Queue.h"

#include <algorithm>
#include <cwctype>

namespace srup_app
{
    namespace
    {
        std::wstring Lower(std::wstring_view s)
        {
            if (s.empty()) return {};
            std::wstring out(s);
            int n = LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, s.data(), static_cast<int>(s.size()), out.data(),
                                  static_cast<int>(out.size()), nullptr, nullptr, 0);
            if (n <= 0) return std::wstring(s);
            out.resize(static_cast<size_t>(n));
            return out;
        }

        std::wstring_view FileNameOf(std::wstring_view path)
        {
            size_t p = path.find_last_of(L"\\/");
            return p == std::wstring_view::npos ? path : path.substr(p + 1);
        }

        std::wstring_view ParentOf(std::wstring_view path)
        {
            size_t p = path.find_last_of(L"\\/");
            return p == std::wstring_view::npos ? std::wstring_view{} : path.substr(0, p);
        }

        std::wstring_view StemOf(std::wstring_view fileName)
        {
            size_t dot = fileName.find_last_of(L'.');
            return (dot == std::wstring_view::npos || dot == 0) ? fileName : fileName.substr(0, dot);
        }

        std::wstring Join(std::wstring_view a, std::wstring_view b)
        {
            if (a.empty()) return std::wstring(b);
            if (b.empty()) return std::wstring(a);
            std::wstring r(a);
            if (r.back() != L'\\' && r.back() != L'/') r.push_back(L'\\');
            r.append(b);
            return r;
        }

        bool NaturalLess(std::wstring const& a, std::wstring const& b) { return StrCmpLogicalW(a.c_str(), b.c_str()) < 0; }

        bool IsDirectory(std::wstring const& path, bool& exists)
        {
            DWORD attr = GetFileAttributesW(path.c_str());
            exists = attr != INVALID_FILE_ATTRIBUTES;
            return exists && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
        }

        struct Scanner
        {
            ExtensionSet const& extensions;
            std::wstring const& suffix;
            RecordProbe const& hasRecord;
            std::function<bool()> const& cancelled;
            AddPlan& plan;

            // Files of a folder first, then its subfolders, each in natural order; reparse points (junctions, links)
            // are not followed, so a loop in the folder tree cannot trap the scan.
            void Scan(std::wstring const& root, std::wstring const& dir, std::wstring const& rel)
            {
                if (cancelled && cancelled()) return;
                WIN32_FIND_DATAW fd{};
                HANDLE h = FindFirstFileExW(Join(dir, L"*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr,
                                            FIND_FIRST_EX_LARGE_FETCH);
                if (h == INVALID_HANDLE_VALUE) return;
                std::vector<std::wstring> files, dirs;
                do
                {
                    std::wstring name = fd.cFileName;
                    if (name == L"." || name == L"..") continue;
                    if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                    {
                        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) dirs.push_back(std::move(name));
                    }
                    else
                    {
                        files.push_back(std::move(name));
                    }
                } while (FindNextFileW(h, &fd));
                FindClose(h);
                std::sort(files.begin(), files.end(), NaturalLess);
                std::sort(dirs.begin(), dirs.end(), NaturalLess);
                // A tree copy beside its source ("photos_upscaled" next to "photos") is results, not sources.
                std::vector<std::wstring> sources;
                for (auto const& name : dirs)
                {
                    if (IsTreeCopyBeside(name, dirs, suffix)) plan.copies.push_back(Join(dir, name));
                    else sources.push_back(name);
                }
                dirs = std::move(sources);
                for (auto const& name : files)
                {
                    std::wstring full = Join(dir, name);
                    bool const video = HasVideoExtension(name);
                    if (!video && !HasImageExtension(name, extensions)) continue; // other files in a folder are simply not images
                    if (video && IsPartialVideoName(name)) continue;               // a video job's output in the making
                    QueueItem item;
                    if (video) item.kind = ItemKind::Video;
                    item.path = full;
                    item.root = root;
                    item.relativeDir = rel;
                    if (IsEarlierResultName(name, suffix) || (hasRecord && hasRecord(full))) plan.skipped.push_back(std::move(item));
                    else plan.files.push_back(std::move(item));
                }
                for (auto const& name : dirs) Scan(root, Join(dir, name), Join(rel, name));
            }
        };
    }

    bool SamePath(std::wstring const& a, std::wstring const& b)
    {
        return a.size() == b.size() &&
               CompareStringOrdinal(a.c_str(), static_cast<int>(a.size()), b.c_str(), static_cast<int>(b.size()), TRUE) == CSTR_EQUAL;
    }

    bool IsEarlierResultName(std::wstring_view fileName, std::wstring_view suffix)
    {
        if (suffix.empty()) return false;
        std::wstring stem = Lower(StemOf(FileNameOf(fileName)));
        std::wstring tail = L"_" + Lower(suffix);
        if (stem.size() > tail.size() && stem.compare(stem.size() - tail.size(), tail.size(), tail) == 0) return true;
        // Numbered form: "_<suffix>_<digits>".
        size_t us = stem.find_last_of(L'_');
        if (us == std::wstring::npos || us + 1 >= stem.size()) return false;
        for (size_t i = us + 1; i < stem.size(); ++i)
            if (!std::iswdigit(stem[i])) return false;
        std::wstring head = stem.substr(0, us);
        return head.size() > tail.size() && head.compare(head.size() - tail.size(), tail.size(), tail) == 0;
    }

    bool IsTreeCopyBeside(std::wstring_view name, std::vector<std::wstring> const& names, std::wstring_view suffix)
    {
        if (suffix.empty()) return false;
        std::wstring const lower = Lower(name), tail = L"_" + Lower(suffix);
        if (lower.size() <= tail.size() || lower.compare(lower.size() - tail.size(), tail.size(), tail) != 0) return false;
        std::wstring const source = lower.substr(0, lower.size() - tail.size());
        for (auto const& other : names)
            if (Lower(other) == source) return true;
        return false;
    }

    bool OutputFormatOfPath(std::wstring_view path, OutputFormat& format)
    {
        std::wstring_view name = FileNameOf(path);
        size_t dot = name.find_last_of(L'.');
        if (dot == std::wstring_view::npos || dot == 0) return false;
        std::wstring const ext = Lower(name.substr(dot));
        if (ext == L".png") format = OutputFormat::Png;
        else if (ext == L".jpg" || ext == L".jpeg") format = OutputFormat::Jpeg;
        else if (ext == L".webp") format = OutputFormat::Webp;
        else return false;
        return true;
    }

    bool HasImageExtension(std::wstring_view path, ExtensionSet const& extensions)
    {
        std::wstring_view name = FileNameOf(path);
        size_t dot = name.find_last_of(L'.');
        if (dot == std::wstring_view::npos || dot == 0) return false;
        return extensions.count(Lower(name.substr(dot))) != 0;
    }

    namespace
    {
        wchar_t const* const kVideo[] = {L".mp4", L".mkv", L".avi", L".mov", L".m2ts", L".ts", L".mpg", L".mpeg",
                                         L".vob", L".wmv", L".webm", L".m4v", L".flv", L".dv", L".3gp"};
    }

    std::wstring VideoExtensionPattern()
    {
        std::wstring pattern;
        for (wchar_t const* e : kVideo) pattern += (pattern.empty() ? L"*" : L";*") + std::wstring(e);
        return pattern;
    }

    bool HasVideoExtension(std::wstring_view path)
    {
        std::wstring_view name = FileNameOf(path);
        size_t dot = name.find_last_of(L'.');
        if (dot == std::wstring_view::npos || dot == 0) return false;
        std::wstring const ext = Lower(name.substr(dot));
        return std::any_of(std::begin(kVideo), std::end(kVideo), [&](wchar_t const* e) { return ext == e; });
    }

    bool IsPartialVideoName(std::wstring_view path)
    {
        std::wstring const stem = Lower(StemOf(FileNameOf(path)));
        return stem.size() > 8 && stem.compare(stem.size() - 8, 8, L".partial") == 0;
    }

    AddPlan PlanAdd(std::vector<std::wstring> const& paths, ExtensionSet const& extensions, std::wstring const& suffix,
                    RecordProbe const& hasRecord, std::function<bool()> const& cancelled)
    {
        AddPlan plan;
        bool const together = paths.size() > 1;
        Scanner scanner{extensions, suffix, hasRecord, cancelled, plan};
        for (auto const& raw : paths)
        {
            if (cancelled && cancelled()) break;
            std::wstring path = raw;
            while (path.size() > 3 && (path.back() == L'\\' || path.back() == L'/')) path.pop_back();
            bool exists = false;
            if (IsDirectory(path, exists))
            {
                plan.hadFolder = true;
                scanner.Scan(path, path, L"");
                continue;
            }
            if (!exists)
            {
                plan.missing.push_back(path);
                continue;
            }
            bool const video = HasVideoExtension(path);
            if (!video && !HasImageExtension(path, extensions))
            {
                plan.notImages.push_back(path);
                continue;
            }
            QueueItem item;
            item.path = path;
            if (video) item.kind = ItemKind::Video;
            if (together && (IsEarlierResultName(path, suffix) || (hasRecord && hasRecord(path)))) plan.skipped.push_back(std::move(item));
            else plan.files.push_back(std::move(item));
        }
        return plan;
    }

    std::wstring OutputPathFor(QueueItem const& item, Settings const& settings,
                               std::function<bool(std::wstring const&)> const& exists, std::set<std::wstring>& reserved,
                               std::wstring const& extension)
    {
        std::wstring dir = (settings.outputLocation == OutputLocation::Folder && !settings.outputFolder.empty())
                               ? Join(settings.outputFolder, item.relativeDir)
                               : std::wstring(ParentOf(item.path));
        // A source that is itself a result ("<X>_<suffix>" or "<X>_<suffix>_<n>", upscaled again on purpose) continues
        // that numbering, "<X>_<suffix>_<n+1>", instead of taking a second suffix.
        std::wstring const stem(StemOf(FileNameOf(item.path)));
        std::wstring base = stem + L"_" + settings.suffix;
        if (IsEarlierResultName(FileNameOf(item.path), settings.suffix))
        {
            std::wstring const tail = L"_" + settings.suffix;
            bool const plain = stem.size() > tail.size() && Lower(stem.substr(stem.size() - tail.size())) == Lower(tail);
            base = plain ? stem : stem.substr(0, stem.find_last_of(L'_'));
        }
        for (int n = 1;; ++n)
        {
            std::wstring name = base + (n > 1 ? L"_" + std::to_wstring(n) : std::wstring()) +
                                (extension.empty() ? std::wstring(OutputExtension(settings.outputFormat)) : extension);
            std::wstring full = Join(dir, name);
            std::wstring key = Lower(full);
            if (reserved.count(key) == 0 && key != Lower(item.path) && !(exists && exists(full)))
            {
                reserved.insert(std::move(key));
                return full;
            }
        }
    }

    QueueItem* Queue::Find(uint64_t id)
    {
        // Ids are handed out in increasing order and items only leave the vector (Remove, Clear), so it stays sorted by id.
        auto it = std::lower_bound(m_items.begin(), m_items.end(), id, [](QueueItem const& q, uint64_t v) { return q.id < v; });
        return it != m_items.end() && it->id == id ? &*it : nullptr;
    }

    std::vector<uint64_t> Queue::Append(std::vector<QueueItem>&& files)
    {
        // The paths already queued, ordered the way SamePath compares them, so each new path is looked up instead of
        // compared with every item.
        struct PathLess
        {
            bool operator()(std::wstring const& a, std::wstring const& b) const
            {
                return CompareStringOrdinal(a.c_str(), static_cast<int>(a.size()), b.c_str(), static_cast<int>(b.size()), TRUE) == CSTR_LESS_THAN;
            }
        };
        std::set<std::wstring, PathLess> known;
        for (auto const& q : m_items) known.insert(q.path);
        std::vector<uint64_t> added;
        for (auto& f : files)
        {
            if (!known.insert(f.path).second) continue;
            f.id = m_nextId++;
            f.state = ItemState::Waiting;
            f.tileDone = f.tileCount = 0;
            f.error.clear();
            f.outputPath.clear();
            added.push_back(f.id);
            m_items.push_back(std::move(f));
        }
        return added;
    }

    std::vector<uint64_t> Queue::Add(AddPlan&& plan, bool running)
    {
        if (plan.files.empty() && plan.skipped.empty()) return {};
        if (!running)
        {
            // A video whose job runs or is paused is not dropped with the rest: its job is still there.
            m_items.erase(std::remove_if(m_items.begin(), m_items.end(),
                                         [](QueueItem const& q) {
                                             return !(q.kind == ItemKind::Video && (q.state == ItemState::Running || q.state == ItemState::Paused));
                                         }),
                          m_items.end());
            m_skipped.clear();
        }
        for (auto& s : plan.skipped)
        {
            bool dup = std::any_of(m_skipped.begin(), m_skipped.end(), [&](QueueItem const& q) { return SamePath(q.path, s.path); }) ||
                       std::any_of(m_items.begin(), m_items.end(), [&](QueueItem const& q) { return SamePath(q.path, s.path); });
            if (!dup) m_skipped.push_back(std::move(s));
        }
        return Append(std::move(plan.files));
    }

    std::vector<uint64_t> Queue::IncludeSkipped()
    {
        std::vector<QueueItem> files = std::move(m_skipped);
        m_skipped.clear();
        return Append(std::move(files));
    }

    bool Queue::Remove(uint64_t id)
    {
        auto it = std::find_if(m_items.begin(), m_items.end(), [&](QueueItem const& q) { return q.id == id; });
        if (it == m_items.end()) return false;
        if (it->state == ItemState::Decoding || it->state == ItemState::Running || it->state == ItemState::Saving) return false;
        if (it->kind == ItemKind::Video && it->state == ItemState::Paused) return false; // its job: Discard, or Continue
        m_items.erase(it);
        return true;
    }

    void Queue::Clear()
    {
        m_items.clear();
        m_skipped.clear();
    }

    size_t Queue::CountIn(ItemState state) const
    {
        return static_cast<size_t>(std::count_if(m_items.begin(), m_items.end(), [&](QueueItem const& q) { return q.state == state; }));
    }
}
