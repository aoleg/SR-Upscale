// Tests of the app's engine thread (Engine.cpp) with stand-ins for the engine's functions: no GPU, no model.
#include <functional>
#include <vector>

#include "Engine.h"
#include "test.h"

using namespace srup_app;

namespace {

bool g_lost = false;  // the stand-in's device: every call answers SRUP_E_DEVICE_LOST until the engine is destroyed
int g_destroyed = 0, g_released = 0;

EngineApi StandIn() {
    EngineApi api;
    api.srup_cancel_create = [](srup_cancel** c) { *c = reinterpret_cast<srup_cancel*>(uintptr_t{1}); return SRUP_OK; };
    api.srup_cancel_request = [](srup_cancel*) {};
    api.srup_cancel_requested = [](const srup_cancel*) -> int32_t { return 0; };
    api.srup_cancel_destroy = [](srup_cancel*) {};
    api.srup_engine_options_init = [](srup_engine_options*) {};
    api.srup_engine_load = [](const srup_engine_options*, srup_cancel*, srup_engine** e) {
        *e = reinterpret_cast<srup_engine*>(uintptr_t{2});
        return SRUP_OK;
    };
    api.srup_engine_destroy = [](srup_engine*) { g_lost = false; ++g_destroyed; return SRUP_OK; };
    api.srup_device_release = [](int32_t) { ++g_released; return SRUP_OK; };
    api.srup_engine_trim = [](srup_engine*) { return g_lost ? SRUP_E_DEVICE_LOST : SRUP_OK; };
    return api;
}

}  // namespace

// A video's frame runs through CallBlocking. After a device loss in it the model must go, as after a lost Run: the dead
// engine would refuse every later frame while the window shows it as loaded.
TEST(engine_unloads_after_a_device_lost_in_a_blocking_call) {
    const EngineApi api = StandIn();
    std::vector<std::function<void()>> ui;  // filled by the engine thread, only read when a CallBlocking has returned
    Engine engine(api, [&](std::function<void()> fn) { ui.push_back(std::move(fn)); });
    std::vector<Engine::State> states;
    engine.StateChanged = [&](Engine::State s) { states.push_back(s); };
    engine.Load({}, {});
    const auto loaded = [&] {
        bool yes = false;
        engine.CallBlocking([&](srup_engine* e, uint64_t, wchar_t const*) { yes = e != nullptr; return true; });
        return yes;
    };
    CHECK(loaded());
    // a failure of another kind keeps the model
    CHECK(engine.CallBlocking([](srup_engine*, uint64_t, wchar_t const*) { return false; }));
    CHECK(loaded());
    CHECK(g_destroyed == 0);
    CHECK(engine.CallBlocking([](srup_engine*, uint64_t, wchar_t const*) { g_lost = true; return false; }));
    CHECK(!loaded());
    CHECK(g_destroyed == 1 && g_released == 1);
    for (const auto& fn : ui) fn();
    CHECK(!states.empty() && states.back() == Engine::State::Empty);  // the window learns of it
}
