#include "SmallFaces.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include "Restore.h"

namespace srup_app
{
    namespace
    {
        constexpr size_t kMostFaces = 100000; // of a record
        double Quarter(double v) { return std::round(v * 4) / 4; }
        HeadBox Rounded(HeadBox const& h) { return {Quarter(h.x0), Quarter(h.y0), Quarter(h.x1), Quarter(h.y1)}; }
        auto PlaceOf(HeadBox const& h) { return std::tie(h.y0, h.x0, h.y1, h.x1); }
        bool Before(HeadBox const& a, HeadBox const& b) { return PlaceOf(a) < PlaceOf(b); }

        // How far a head lies from the border of a window; where the photo ends there is none.
        double Depth(HeadBox const& h, PixelRect const& w, PixelSize photo)
        {
            double const far = std::numeric_limits<double>::max();
            return std::min({w.x <= 0 ? far : h.x0 - w.x, w.y <= 0 ? far : h.y0 - w.y, w.x + w.w >= int32_t(photo.w) ? far : w.x + w.w - h.x1,
                             w.y + w.h >= int32_t(photo.h) ? far : w.y + w.h - h.y1});
        }

        // The heads from `from` on, each into the window in which it lies deepest; those that lie wholly in none are left out.
        void Settle(SmallFaces& faces, std::vector<HeadBox> const& more)
        {
            for (HeadBox const& h : more)
            {
                size_t best = faces.windows.size();
                double depth = 0;
                for (size_t i = 0; i < faces.windows.size(); ++i)
                    if (LiesIn(h, faces.windows[i].at, faces.input))
                        if (double const d = Depth(h, faces.windows[i].at, faces.input); best == faces.windows.size() || d > depth) best = i, depth = d;
                if (best == faces.windows.size()) continue;
                faces.windows[best].heads.push_back(uint32_t(faces.heads.size()));
                faces.heads.push_back(h);
            }
        }
    }

    SmallFaces FacesOf(std::vector<FaceBox> found, PixelSize input, double scale)
    {
        SmallFaces out;
        out.input = input;
        for (FaceBox const& f : found)
            if (HeadBox const h = Rounded(HeadOf(f)); IsSmall(h, scale) && h.Width() > 0 && h.Height() > 0) out.heads.push_back(h);
        std::sort(out.heads.begin(), out.heads.end(), Before);
        out.first = out.heads.size();
        out.windows = CoverHeads(out.heads, input);
        out.known = std::move(found);
        out.searched = out.windows.empty();
        return out;
    }

    SmallFaces WithMore(SmallFaces faces, std::vector<std::vector<FaceBox>> const& found, double scale)
    {
        std::vector<FaceBox> more;
        for (size_t i = 0; i < std::min(found.size(), faces.windows.size()); ++i)
            for (FaceBox f : found[i])
            {
                PixelRect const& w = faces.windows[i].at;
                f.x0 += w.x, f.x1 += w.x, f.y0 += w.y, f.y1 += w.y;
                if (LiesIn(Rounded(HeadOf(f)), w, faces.input)) more.push_back(f); // half a face at the border is what a neighbor has whole
            }
        size_t const before = faces.known.size();
        AddNewFaces(faces.known, std::move(more));
        std::vector<HeadBox> heads;
        for (size_t i = before; i < faces.known.size(); ++i)
            if (HeadBox const h = Rounded(HeadOf(faces.known[i])); IsSmall(h, scale)) heads.push_back(h);
        std::sort(heads.begin(), heads.end(), Before);
        Settle(faces, heads);
        faces.searched = true;
        return faces;
    }

    std::string SmallFacesJson(SmallFaces const& faces)
    {
        std::string s = "{\"faces\": " + std::to_string(faces.heads.size()) + ", \"first\": " + std::to_string(faces.first) + ", \"width\": " +
                        std::to_string(faces.input.w) + ", \"height\": " + std::to_string(faces.input.h) + ", \"quarters\": [";
        for (size_t i = 0; i < faces.heads.size(); ++i)
        {
            HeadBox const& h = faces.heads[i];
            for (double const v : {h.x0, h.y0, h.x1, h.y1})
            {
                if (s.back() != '[') s += ", ";
                s += std::to_string(std::llround(v * 4));
            }
        }
        return s + "]}";
    }

    std::optional<SmallFaces> ReadSmallFaces(JsonValue const* options)
    {
        JsonValue const* const v = options ? options->Find("small_faces") : nullptr;
        if (!v || v->type != JsonValue::Type::Object) return std::nullopt;
        auto const whole = [](JsonValue const* n, double least, double most, double& out) {
            if (!n || n->type != JsonValue::Type::Number || !(n->number >= least && n->number <= most) || n->number != std::floor(n->number)) return false;
            out = n->number;
            return true;
        };
        double count = 0, first = 0, w = 0, h = 0;
        if (!whole(v->Find("faces"), 0, kMostFaces, count) || !whole(v->Find("first"), 0, count, first) || !whole(v->Find("width"), 1, 1000000, w) ||
            !whole(v->Find("height"), 1, 1000000, h))
            return std::nullopt;
        JsonValue const* const places = v->Find("quarters");
        if (!places || places->type != JsonValue::Type::Array || places->items.size() != size_t(count) * 4) return std::nullopt;
        SmallFaces out;
        out.input = {uint32_t(w), uint32_t(h)};
        std::vector<HeadBox> heads;
        for (size_t i = 0; i < places->items.size(); i += 4)
        {
            double q[4];
            for (size_t k = 0; k < 4; ++k)
                if (!whole(&places->items[i + k], -4000000, 8000000, q[k])) return std::nullopt;
            if (q[2] <= q[0] || q[3] <= q[1]) return std::nullopt;
            heads.push_back({q[0] / 4, q[1] / 4, q[2] / 4, q[3] / 4});
        }
        out.first = size_t(first);
        out.heads.assign(heads.begin(), heads.begin() + ptrdiff_t(out.first));
        out.windows = CoverHeads(out.heads, out.input);
        Settle(out, {heads.begin() + ptrdiff_t(out.first), heads.end()});
        out.searched = true;
        return out;
    }
}
