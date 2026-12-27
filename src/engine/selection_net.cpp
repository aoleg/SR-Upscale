// The selection network (selection_net.h).
#include "selection_net.h"

#include <stdexcept>

namespace srup {

struct SelectionNet::Impl {};

SelectionNet::SelectionNet(const std::filesystem::path&, int device) : device_(device) { throw std::runtime_error("not in this version yet"); }
SelectionNet::~SelectionNet() = default;
SelectionNet::Photo SelectionNet::prepare(const uint8_t*, int, int, size_t, bool) { return {}; }
SelectionNet::Click SelectionNet::click(const Photo&, float, float, float*) { return {}; }

}  // namespace srup
