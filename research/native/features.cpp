#include "features.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

namespace lunar {
namespace {
constexpr int dx[4] = {0, 1, 0, -1};
constexpr int dy[4] = {-1, 0, 1, 0};

int count(uint64_t word) { return __builtin_popcountll(word); }
int neighbor(const Sim& s, int cell, int d) {
    const int x = cell % s.side + dx[d], y = cell / s.side + dy[d];
    return x < 0 || x >= s.side || y < 0 || y >= s.side ? -1 : y * s.side + x;
}
int distance(const Sim& s, int a, int b) {
    return std::abs(a % s.side - b % s.side) + std::abs(a / s.side - b / s.side);
}
uint64_t visible_word(const Sim& s, int i, int w, bool blackout) {
    return blackout ? (s.seen[i][w] | s.initial[w]) : s.known[i][w];
}
bool knows(const Sim& s, int i, int cell, bool blackout) {
    return (visible_word(s, i, cell / 64, blackout) >> (cell % 64)) & 1;
}
int pending_count(const Sim& s, int i, bool blackout) {
    int pending = 0;
    for (size_t w = 0; w < s.initial.size(); ++w) {
        pending += count(visible_word(s, i, static_cast<int>(w), blackout) &
                         ~s.acked[i][w] & ~s.initial[w]);
    }
    return pending;
}
int choose_direction(int wanted, int heading, int turn_bias) {
    const int delta = (wanted - heading + 4) % 4;
    if (delta == 0) return 2;
    if (delta == 2) return turn_bias;
    return delta == 1 ? 1 : 0;
}
} // namespace

void Layout::reset(int size) {
    if (side == size) return;
    side = size;
    for (int b = 0; b < 9; ++b) {
        const int block_x = b % 3, block_y = b / 3;
        const int x0 = block_x * side / 3, x1 = (block_x + 1) * side / 3;
        const int y0 = block_y * side / 3, y1 = (block_y + 1) * side / 3;
        auto& masks = blocks[b];
        masks.clear();
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const int cell = y * side + x, word = cell / 64;
                if (masks.empty() || masks.back().word != word) masks.push_back({word, 0});
                masks.back().mask |= uint64_t{1} << (cell % 64);
            }
        }
        inv_area[b] = 1.0f / ((x1 - x0) * (y1 - y0));
    }
}

void FeatureState::reset(const Sim& s) {
    hazards.assign(s.initial.size(), 0);
    for (int c = 0; c < s.side * s.side; ++c) {
        if (s.terrain[c] == 1) hazards[c / 64] |= uint64_t{1} << (c % 64);
    }
    for (int i = 0; i < s.n; ++i) {
        launch[i] = s.pos[i];
        last_forward_failure[i] = stalled[i] = peer_send_load[i] = 0;
        last_send[i] = blocked_cell[i] = blocked_until[i] = -1;
    }
}

void FeatureState::after_step(const Sim& s, const int* actions, const int* before, bool blackout) {
    for (int i = 0; i < s.n; ++i) {
        const bool moved = before[i] != s.pos[i];
        stalled[i] = moved ? 0 : stalled[i] + 1;
        last_forward_failure[i] = actions[i] == 2 && !moved;
        if (last_forward_failure[i]) {
            blocked_cell[i] = neighbor(s, before[i], s.heading[i]);
            blocked_until[i] = s.t + 5;
        }
        if (actions[i] == 3) {
            last_send[i] = s.t;
            peer_send_load[i] = pending_count(s, i, blackout);
        }
    }
}

void observe(const Sim& s, const Layout& layout, const FeatureState& history,
             bool blackout, float* actor, float* critic, uint8_t* mask) {
    const float inv_side = 1.0f / (s.side - 1);
    const int lx = s.lander % s.side, ly = s.lander / s.side;
    float shared[36]{};
    if (critic) {
        for (int b = 0; b < 9; ++b) {
            int haz = 0, poi = 0, seen = 0, delivered = 0;
            for (const auto& part : layout.blocks[b]) {
                const int w = part.word;
                uint64_t union_seen = 0;
                for (int j = 0; j < s.n; ++j) union_seen |= s.known[j][w];
                haz += count(history.hazards[w] & part.mask);
                poi += count(s.pois[w] & part.mask);
                seen += count(union_seen & part.mask);
                delivered += count(s.delivered[w] & part.mask);
            }
            const float scale = layout.inv_area[b];
            float* dst = shared + b * 4;
            dst[0] = haz * scale; dst[1] = poi * scale;
            dst[2] = seen * scale; dst[3] = delivered * scale;
        }
    }
    for (int i = 0; i < s.n; ++i) {
        float* a = actor + kActorDim * i;
        std::fill_n(a, kActorDim, 0.0f);
        const int x = s.pos[i] % s.side, y = s.pos[i] / s.side;
        const int h = s.heading[i], r = (h + 1) % 4;
        // A 9x9 egocentric crop, pooled into 3x3 blocks. Top points ahead.
        for (int row = 0; row < 9; ++row) {
            const int f = 4 - row;
            for (int col = 0; col < 9; ++col) {
                const int l = col - 4;
                const int cx = x + f * dx[h] + l * dx[r];
                const int cy = y + f * dy[h] + l * dy[r];
                float* block = a + 4 * ((row / 3) * 3 + col / 3);
                if (cx < 0 || cy < 0 || cx >= s.side || cy >= s.side) {
                    block[1] += 1.0f / 9;
                    continue;
                }
                const int c = cy * s.side + cx;
                if (!knows(s, i, c, blackout)) { block[0] += 1.0f / 9; continue; }
                if (s.terrain[c] == 1 || c == s.lander) block[1] += 1.0f / 9;
                if (s.terrain[c] == 2) block[2] += 1.0f / 9;
                if (!has(s.acked[i], c) && !has(s.initial, c)) block[3] += 1.0f / 9;
            }
        }
        // A north-up 3x3 global map, using only this rover's accumulated map.
        int known_total = 0, backlog = 0;
        for (int b = 0; b < 9; ++b) {
            int known = 0, hazard = 0, poi = 0, pending = 0;
            for (const auto& part : layout.blocks[b]) {
                const int w = part.word;
                const auto visible = visible_word(s, i, w, blackout) & part.mask;
                known += count(visible);
                hazard += count(visible & history.hazards[w]);
                poi += count(visible & s.pois[w]);
                pending += count(visible & ~s.acked[i][w] & ~s.initial[w]);
            }
            const float scale = layout.inv_area[b];
            float* block = a + 36 + b * 4;
            block[0] = known * scale; block[1] = hazard * scale;
            block[2] = poi * scale; block[3] = pending * scale;
            known_total += known; backlog += pending;
        }
        float* scalar = a + 72;
        scalar[0] = static_cast<float>(s.t) / s.horizon;
        scalar[1] = x * inv_side; scalar[2] = y * inv_side;
        scalar[3] = ((lx - x) * dx[h] + (ly - y) * dy[h]) * inv_side;
        scalar[4] = ((lx - x) * dx[r] + (ly - y) * dy[r]) * inv_side;
        scalar[5 + h] = 1;
        bool peer_link = false;
        int closest = -1, closest_dist = std::numeric_limits<int>::max();
        for (int j = 0; j < s.n; ++j) if (j != i) {
            peer_link |= s.links[i][j];
            int p = blackout ? s.last_seen_peer[i][j] : s.last_peer[i][j];
            if (p >= 0 && distance(s, p, s.pos[i]) < closest_dist) {
                closest = p; closest_dist = distance(s, p, s.pos[i]);
            }
        }
        scalar[9] = s.links[i][5]; scalar[10] = peer_link;
        scalar[11] = backlog / (backlog + 12.0f);
        scalar[12] = static_cast<float>(known_total) / (s.side * s.side);
        scalar[13] = static_cast<float>(backlog) / std::max(1, known_total);
        for (int rel = 0; rel < 4; ++rel) {
            const int c = neighbor(s, s.pos[i], (h + rel) % 4);
            scalar[14 + rel] = c < 0 || (knows(s, i, c, blackout) &&
                                         (s.terrain[c] == 1 || c == s.lander));
        }
        if (closest >= 0) {
            const int ddx = closest % s.side - x, ddy = closest / s.side - y;
            scalar[18] = (ddx * dx[h] + ddy * dy[h]) * inv_side;
            scalar[19] = (ddx * dx[r] + ddy * dy[r]) * inv_side;
            scalar[20] = 1;
        }
        scalar[21] = history.last_forward_failure[i];
        scalar[22] = history.last_send[i] < 0 ? 1.0f :
                     std::min(1.0f, (s.t - history.last_send[i]) / 16.0f);
        scalar[23] = std::min(1.0f, history.stalled[i] / 8.0f);
        uint8_t* m = mask + i * 4;
        m[0] = m[1] = m[2] = 1;
        m[3] = (s.links[i][5] || peer_link) && s.mode != 2;

        if (critic) {
            float* c = critic + kCriticDim * i;
            std::copy_n(shared, 36, c);
            c[36] = scalar[0]; c[37] = s.n / 5.0f;
            c[38] = static_cast<float>(s.delivered_count) / std::max(1, s.target_count);
            c[39] = static_cast<float>(s.delivered_poi_count) / std::max(1, s.poi_count);
            float dist = 0, team_land = 0, team_link = 0;
            for (int j = 0; j < s.n; ++j) {
                dist += distance(s, s.pos[i], s.pos[j]);
                team_land += distance(s, s.lander, s.pos[j]);
                team_link += s.links[j][5];
            }
            c[40] = dist * inv_side / (2 * (s.n - 1));
            c[41] = team_land * inv_side / (2 * s.n);
            c[42] = team_link / s.n;
            c[43] = distance(s, s.lander, s.pos[i]) * inv_side / 2;
            int undelivered = 0, indispensable = 0;
            for (size_t w = 0; w < s.target.size(); ++w) {
                uint64_t unique = s.known[i][w] & s.target[w] & ~s.delivered[w];
                undelivered += count(unique);
                for (int j = 0; j < s.n; ++j) if (i != j) unique &= ~s.known[j][w];
                indispensable += count(unique);
            }
            c[44] = static_cast<float>(undelivered) / std::max(1, s.target_count);
            c[45] = static_cast<float>(indispensable) / std::max(1, s.target_count);
        }
    }
}

int frontier_action(const Sim& s, const FeatureState& hist, int i, int q, bool blackout) {
    if (s.done) return 0;
    const int p = s.pos[i], h = s.heading[i], t_left = s.horizon - s.t;
    const int load = pending_count(s, i, blackout);
    const int home_dist = distance(s, p, s.lander);
    if (s.mode != 2 && s.links[i][5] && load > 0 && (load >= q || t_left <= home_dist + 6))
        return 3;
    if (s.mode == 0 && !s.links[i][5] && load >= hist.peer_send_load[i] + q) {
        for (int j = 0; j < s.n; ++j) {
            const int other = blackout ? s.last_seen_peer[i][j] : s.last_peer[i][j];
            if (j != i && s.links[i][j] && other >= 0 && distance(s, other, s.lander) < home_dist)
                return 3;
        }
    }
    bool return_home = !s.links[i][5] && load > 0 &&
                       (load >= std::max(20, 4 * q) || t_left < 2 * home_dist + 5);

    // Breadth-first paths traverse known free or POI cells. An adjacent unknown
    // is a frontier: facing it reveals terrain before the next move.
    thread_local std::vector<int> queue;
    thread_local std::vector<int8_t> first;
    first.assign(s.side * s.side, -1);
    queue.clear(); queue.push_back(p); first[p] = 4;
    const int launch = hist.launch[i];
    const int sign = (launch % s.side + launch / s.side + s.t / 13) % 2;
    const int turn = sign ? 1 : 3;
    const int order[4] = {h, (h + turn) % 4, (h + 4 - turn) % 4, (h + 2) % 4};
    int best_home = p, nearest = home_dist, frontier = -1;
    for (size_t k = 0; k < queue.size(); ++k) {
        const int c = queue[k];
        for (int d : order) {
            const int next = neighbor(s, c, d);
            if (next < 0 || first[next] >= 0) continue;
            if (c == p && next == hist.blocked_cell[i] && s.t < hist.blocked_until[i]) continue;
            const int approach = c == p ? d : first[c];
            if (!knows(s, i, next, blackout)) {
                if (frontier < 0) frontier = approach;
                if (!return_home) return choose_direction(approach, h, sign);
                continue;
            }
            if (s.terrain[next] == 1 || next == s.lander) continue;
            first[next] = static_cast<int8_t>(approach);
            queue.push_back(next);
            const int dist = distance(s, next, s.lander);
            if (dist < nearest) { nearest = dist; best_home = next; }
            if (return_home && dist == 1) return choose_direction(approach, h, sign);
        }
    }
    if (load > 0 && s.links[i][5] && s.mode != 2) return 3;
    if (load > 0 && best_home != p) return choose_direction(first[best_home], h, sign);
    if (frontier >= 0) return choose_direction(frontier, h, sign);
    return sign;
}
} // namespace lunar
