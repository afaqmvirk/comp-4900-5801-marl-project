#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace lunar {

constexpr int MAX_ROVERS = 5;
constexpr int LANDER_LINK = MAX_ROVERS;
constexpr int SENSOR_RANGE = 4;
enum Action { LEFT, RIGHT, FORWARD, SEND };
enum RadioMode { BROADCAST, LANDER_ONLY, AUTOMATIC };
enum Tile { FREE, HAZARD, POI, LANDER };
using Bits = std::vector<std::uint64_t>;

inline bool has(const Bits& bits, int cell) {
    return (bits[cell / 64] >> (cell % 64)) & 1;
}
inline void mark(Bits& bits, int cell) {
    bits[cell / 64] |= std::uint64_t{1} << (cell % 64);
}

struct StepReward {
    double team = 0, flat = 0;
    std::array<double, MAX_ROVERS> difference{}, shaping{};
};

// Position indices are row-major. Headings are N, E, S, W in clockwise order.
// A Sim is an independent episode and does not hold pointers to the input map.
struct Sim {
    int side = 0, n = 0, horizon = 0, t = 0, lander = -1, mode = BROADCAST, radio_range = 0;
    bool done = false;
    int pos[MAX_ROVERS]{}, heading[MAX_ROVERS]{};
    int last_peer[MAX_ROVERS][MAX_ROVERS]{}, last_seen_peer[MAX_ROVERS][MAX_ROVERS]{};
    bool links[MAX_ROVERS][MAX_ROVERS + 1]{};
    std::vector<std::uint8_t> terrain;
    Bits known[MAX_ROVERS], seen[MAX_ROVERS], acked[MAX_ROVERS];
    Bits delivered, target, pois, initial;
    int target_count = 0, poi_count = 0, delivered_count = 0, delivered_poi_count = 0;
    StepReward reward;

    void reset(const std::uint8_t* grid, int side, int n, int horizon,
               int mode = BROADCAST, int radio_range = 0);
    void step(const int* actions);
    bool line_of_sight(int from, int to) const;
    // AUC, coverage, complete, elapsed, POI time, overlap, useful/send, seen,
    // necessary relay cells, broadcasts, failed forwards, forward attempts, POI coverage.
    std::array<double, 13> metrics() const;

private:
    int words = 0;
    // shadow[k][i] removes k's observations and hops for the entire episode.
    // All other trajectories, scheduled broadcasts and visibility remain factual.
    Bits shadow[MAX_ROVERS][MAX_ROVERS], shadow_lander[MAX_ROVERS];
    int shadow_delivered_count[MAX_ROVERS]{};
    double phi[MAX_ROVERS]{};
    std::vector<std::uint32_t> cone_cache;
    int cell_offset[4][25]{};
    double coverage_sum = 0, poi_arrival_sum = 0;
    int relay_cells = 0, sends = 0, useful_sends = 0, forwards = 0, failed_forwards = 0;

    void sense(int rover);
    void update_links();
    void transmit(const bool* sending);
    double potential(int rover) const;
};

}  // namespace lunar
