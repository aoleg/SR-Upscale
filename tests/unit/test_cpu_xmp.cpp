// Tests of the parameter record in an XMP packet (record_xmp.cpp) and of the XMP edits made when a source's metadata
// goes into a result (metadata.cpp): the round trip, a packet without a record left alone, and packets made to be slow.
#include <chrono>
#include <cstdio>
#include <string>

#include "metadata.h"
#include "record_xmp.h"
#include "test.h"

using namespace srup;

namespace {

double MillisecondsSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// A packet as a photo editor writes it: one Description with a few properties, no record.
std::string SourcePacket()
{
    return "<?xpacket begin=\"\xEF\xBB\xBF\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n"
           "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n"
           " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n"
           "  <rdf:Description rdf:about=\"\" xmlns:tiff=\"http://ns.adobe.com/tiff/1.0/\" tiff:Orientation=\"6\">\n"
           "   <tiff:ImageWidth>4000</tiff:ImageWidth>\n"
           "  </rdf:Description>\n"
           " </rdf:RDF>\n"
           "</x:xmpmeta>\n"
           "<?xpacket end=\"w\"?>";
}

// A Description binding `count` different prefixes to the record's namespace, then an end: about 60 bytes each.
std::string ManyPrefixes(int count)
{
    std::string x = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">"
                    "<rdf:Description rdf:about=\"\"";
    for (int i = 0; i < count; ++i) x += " xmlns:p" + std::to_string(i) + "=\"" + kRecordXmpNamespace + "\"";
    x += "/></rdf:RDF></x:xmpmeta>";
    return x;
}

}  // namespace

TEST(xmp_record_round_trips)
{
    std::string const json = "{\"scale\": 4, \"note\": \"a < b & c > d\"}";
    std::string const minimal = xmp_minimal_record(json, "SR Upscale 0.2.2");
    std::string text, software, why;
    CHECK(xmp_find_record(minimal, &text, &software, &why) == XmpRecord::Found);
    CHECK(text == json);
    CHECK(software == "SR Upscale 0.2.2");
    CHECK(xmp_without_record(minimal).empty()); // a packet that held only the record

    std::string const source = SourcePacket();
    std::string const with = xmp_with_record(source, json, "");
    CHECK(xmp_find_record(with, &text, &software, &why) == XmpRecord::Found);
    CHECK(text == json);
    CHECK(software.empty());
    CHECK(xmp_without_record(with) == source); // the source's packet back, byte for byte
}

TEST(xmp_without_a_record_is_left_unchanged)
{
    std::string const source = SourcePacket();
    std::string text, software, why;
    CHECK(xmp_find_record(source, &text, &software, &why) == XmpRecord::None);
    CHECK(xmp_without_record(source) == source);
}

TEST(xmp_unclosed_record_is_damaged)
{
    std::string x = xmp_minimal_record("{}", "");
    x.erase(x.find("</srup:Record>"), 14);
    std::string text, software, why;
    CHECK(xmp_find_record(x, &text, &software, &why) == XmpRecord::Damaged);
    CHECK(!why.empty());
}

// Each prefix bound to the record's namespace used to cost a scan of the whole packet, and checking for repeats a
// comparison with every earlier one: a WebP may carry 16 MiB of XMP, which took minutes. Now a packet that binds the
// namespace to more prefixes than any writer does is damaged, and dropped when its metadata is copied.
TEST(xmp_with_thousands_of_record_prefixes_is_read_quickly)
{
    std::string const x = ManyPrefixes(20000); // about 1.2 MiB
    auto t0 = std::chrono::steady_clock::now();
    std::string text, software, why;
    XmpRecord const found = xmp_find_record(x, &text, &software, &why);
    double const read_ms = MillisecondsSince(t0);
    t0 = std::chrono::steady_clock::now();
    std::string const without = xmp_without_record(x);
    double const strip_ms = MillisecondsSince(t0);
    std::printf("  timing: %zu bytes, read %.1f ms, record removed %.1f ms\n", x.size(), read_ms, strip_ms);
    CHECK(found == XmpRecord::Damaged);
    CHECK(without.empty());
    CHECK(read_ms < 2000.0);
    CHECK(strip_ms < 2000.0);
}

TEST(xmp_with_a_few_record_prefixes_still_works)
{
    // Two tools may each have bound the namespace under a prefix of their own.
    std::string x = xmp_minimal_record("{\"a\": 1}", "");
    size_t const at = x.find("xmlns:srup=");
    x.insert(at, std::string("xmlns:other=\"") + kRecordXmpNamespace + "\" ");
    std::string text, software, why;
    CHECK(xmp_find_record(x, &text, &software, &why) == XmpRecord::Found);
    CHECK(text == "{\"a\": 1}");
    CHECK(xmp_without_record(x).empty());
}

// Copying a source's metadata sets the orientation and the pixel dimensions in its XMP. Every match used to move the
// rest of the packet; a packet made of many such attributes took minutes.
TEST(xmp_metadata_with_many_orientation_attributes_is_copied_quickly)
{
    SourceMetadata m;
    m.xmp = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">"
            "<rdf:Description rdf:about=\"\"";
    for (int i = 0; i < 100000; ++i) m.xmp += " tiff:Orientation=\"66\""; // about 2.2 MiB
    m.xmp += "/></rdf:RDF></x:xmpmeta>";
    auto const t0 = std::chrono::steady_clock::now();
    ResultMetadata const r = result_metadata(m, 640, 480);
    double const ms = MillisecondsSince(t0);
    std::printf("  timing: %zu bytes of XMP copied in %.1f ms\n", m.xmp.size(), ms);
    CHECK(ms < 2000.0);
    CHECK(r.xmp.find("tiff:Orientation=\"1\"") != std::string::npos);
}

TEST(xmp_metadata_sets_orientation_and_size)
{
    SourceMetadata m;
    m.xmp = SourcePacket();
    ResultMetadata const r = result_metadata(m, 1600, 1200);
    CHECK(r.xmp.find("tiff:Orientation=\"1\"") != std::string::npos);
    CHECK(r.xmp.find("<tiff:ImageWidth>1600</tiff:ImageWidth>") != std::string::npos);
    CHECK(r.xmp.find("tiff:Orientation=\"6\"") == std::string::npos);
}
