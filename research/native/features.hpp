#pragma once

#include "sim.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace lunar {

constexpr int kActorDim = 96;
constexpr int kCriticDim = 46;

struct WordMask {
    int word;
    uint64_t mask;
};

// One shared, map-independent 3x3 partition per batch. Each member contains
// only the machine words touched by its rectangular block.
struct Layout {
    int side = 0;
    std::array<std::vector<WordMask>, 9> blocks;
    std::array<float, 9> inv_area{};
    void reset(int size);
};

struct FeatureState {
    Bits hazards;
    std::array<int, 5> last_forward_failure{}, last_send{}, peer_send_load{};
    std::array<int, 5> launch{}, stalled{}, blocked_cell{}, blocked_until{};
    void reset(const Sim& s);
    void after_step(const Sim& s, const int* actions, const int* before, bool blackout);
};

void observe(const Sim& s, const Layout& layout, const FeatureState& history,
             bool blackout, float* actor, float* critic, uint8_t* mask);
int frontier_action(const Sim& s, const FeatureState& history, int rover, int q,
                    bool blackout);

} // namespace lunar
