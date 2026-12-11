#pragma once

#include "features.hpp"
#include <vector>

namespace lunar {

// A decentralized, teammate-aware frontier controller (a hand rule, no learning). It reads only what
// the rover knows: its accumulated map (own sightings plus received maps), its own upload receipts,
// its radio links, last-known teammate positions, the clock and the deadline. Ported from the
// panel's Python prototype (disperse_proto.py) for search at scale.
struct CoordParams {
    double beta = 1.0;      // strength of the penalty for frontiers near last-known teammates
    double radius = 20.0;   // Manhattan radius of that penalty
    double extra = 2.0;     // after the first frontier at distance d, search to d + extra*beta*radius
    int q_send = 32;        // send to the lander once this many target cells are pending
    int q_peer = 32;        // share with a linked teammate after this many newly known cells (<=0: never)
    int q_home = 128;       // drive home once this many target cells are pending (<=0: only near deadline)
    int sweep_k = 3;        // drive forward while >= sweep_k of the 9 cells five rows ahead are unknown (<=0: off)
    int commit = 8;         // ticks to keep following a planned path
    int send_gap = 6;       // minimum ticks between teammate shares
};

struct CoordMemory {
    std::vector<int> plan[MAX_ROVERS];
    int plan_t[MAX_ROVERS]{};
    int last_shared[MAX_ROVERS]{};
    int last_send[MAX_ROVERS]{};
    void reset() {
        for (int i = 0; i < MAX_ROVERS; ++i) {
            plan[i].clear(); plan_t[i] = -100; last_shared[i] = 0; last_send[i] = -100;
        }
    }
};

int coord_action(const Sim& s, const FeatureState& history, CoordMemory& memory, int rover,
                 const CoordParams& p);

}  // namespace lunar
