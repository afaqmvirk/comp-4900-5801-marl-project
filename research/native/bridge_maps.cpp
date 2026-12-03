// Copy of bridge.cpp plus the teammate-aware hand rule (coord.cpp) and map planes for a CNN actor. Kept separate so that
// bridge.cpp, whose hash seals archived studies, stays byte-identical.
#include "features.hpp"
#include "coord.hpp"
#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#define LUNAR_API extern "C" __declspec(dllexport)
#else
#define LUNAR_API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using namespace lunar;
thread_local std::string error;

template <class F> int guarded(F fn) {
    try { fn(); return 0; }
    catch (const std::exception& exc) { error = exc.what(); return -1; }
    catch (...) { error = "unknown native simulator error"; return -1; }
}

struct Lane {
    Sim sim;
    FeatureState history;
    CoordMemory coord;
    void step(const int* actions, bool blackout) {
        int previous[MAX_ROVERS];
        std::copy_n(sim.pos, sim.n, previous);
        sim.step(actions);
        history.after_step(sim, actions, previous, blackout);
    }
};
struct Batch {
    std::vector<Lane> lanes;
    Layout layout;
    int team, horizon, mode, radio;
    bool blackout;
};
}


// ---- Map planes for a convolutional actor (own accumulated map only) ----
namespace {
constexpr int mdx[4] = {0, 1, 0, -1};
constexpr int mdy[4] = {-1, 0, 1, 0};
inline bool mbit(const Bits& b, int c) { return (b[c >> 6] >> (c & 63)) & 1; }

// Ego flags, one byte per cell. Row 0 is farthest ahead; the rover sits at the centre.
enum : uint8_t { UNKNOWN = 1, BLOCKED = 2, POI_F = 4, PENDING = 8, RECEIVED = 16, PEER = 32, LANDER_F = 64 };

void ego_crop(const Sim& s, int i, int crop, uint8_t* out) {
    const int half = crop / 2, x = s.pos[i] % s.side, y = s.pos[i] / s.side;
    const int h = s.heading[i], r = (h + 1) % 4;
    for (int row = 0; row < crop; ++row) {
        const int f = half - row;
        for (int col = 0; col < crop; ++col, ++out) {
            const int l = col - half;
            const int cx = x + f * mdx[h] + l * mdx[r], cy = y + f * mdy[h] + l * mdy[r];
            if (cx < 0 || cy < 0 || cx >= s.side || cy >= s.side) { *out = BLOCKED; continue; }
            const int c = cy * s.side + cx;
            if (!mbit(s.known[i], c)) { *out = UNKNOWN; continue; }
            uint8_t v = 0;
            if (s.terrain[c] == HAZARD || c == s.lander) v |= BLOCKED;
            if (s.terrain[c] == POI) v |= POI_F;
            if (!mbit(s.acked[i], c) && !mbit(s.initial, c)) v |= PENDING;
            if (!mbit(s.seen[i], c) && !mbit(s.initial, c)) v |= RECEIVED;
            if (c == s.lander) v |= LANDER_F;
            *out = v;
        }
    }
    out -= crop * crop;
    for (int j = 0; j < s.n; ++j) {          // last-known teammate cells (sight or packet)
        if (j == i || s.last_peer[i][j] < 0) continue;
        const int px = s.last_peer[i][j] % s.side - x, py = s.last_peer[i][j] / s.side - y;
        const int f = px * mdx[h] + py * mdy[h], l = px * mdx[r] + py * mdy[r];
        if (std::abs(f) <= half && std::abs(l) <= half) out[(half - f) * crop + l + half] |= PEER;
    }
}

// Coarse north-up planes: counts per pool x pool block of known, known hazard, known POI, pending,
// received-only; then self, lander and last-known-peer markers. 8 planes of (side/pool)^2 bytes.
void coarse_generic(const Sim& s, const FeatureState& hist, int i, int pool, uint8_t* out) {
    const int g = s.side / pool, area = g * g;
    std::memset(out, 0, 8 * area);
    for (int c = 0; c < s.side * s.side; ++c) {
        if (!mbit(s.known[i], c)) continue;
        const int b = (c / s.side / pool) * g + (c % s.side) / pool;
        const bool init = mbit(s.initial, c);
        out[b] += 1;
        out[area + b] += mbit(hist.hazards, c);
        out[2 * area + b] += mbit(s.pois, c);
        out[3 * area + b] += !mbit(s.acked[i], c) && !init;
        out[4 * area + b] += !mbit(s.seen[i], c) && !init;
    }
    auto block = [&](int c) { return (c / s.side / pool) * g + (c % s.side) / pool; };
    out[5 * area + block(s.pos[i])] = 1;
    out[6 * area + block(s.lander)] = 1;
    for (int j = 0; j < s.n; ++j)
        if (j != i && s.last_peer[i][j] >= 0) out[7 * area + block(s.last_peer[i][j])] += 1;
}

// 64x64 with 4x4 pooling: each row is one machine word. SWAR nibble popcounts summed over four rows.
void coarse_fast64(const Sim& s, const FeatureState& hist, int i, uint8_t* out) {
    constexpr uint64_t m1 = 0x5555555555555555ull, m2 = 0x3333333333333333ull, m4 = 0x0F0F0F0F0F0F0F0Full;
    std::memset(out, 0, 8 * 256);
    for (int by = 0; by < 16; ++by) {
        uint64_t even[5]{}, odd[5]{};
        for (int k = 0; k < 4; ++k) {
            const int w = by * 4 + k;
            const uint64_t kn = s.known[i][w], init = s.initial[w];
            const uint64_t planes[5] = {kn, kn & hist.hazards[w], kn & s.pois[w],
                                        kn & ~s.acked[i][w] & ~init, kn & ~s.seen[i][w] & ~init};
            for (int p = 0; p < 5; ++p) {
                uint64_t v = planes[p] - ((planes[p] >> 1) & m1);
                v = (v & m2) + ((v >> 2) & m2);              // per-nibble counts 0..4
                even[p] += v & m4; odd[p] += (v >> 4) & m4;  // byte lanes hold <= 16
            }
        }
        for (int p = 0; p < 5; ++p)
            for (int k = 0; k < 8; ++k) {
                out[p * 256 + by * 16 + 2 * k] = static_cast<uint8_t>(even[p] >> (8 * k));
                out[p * 256 + by * 16 + 2 * k + 1] = static_cast<uint8_t>(odd[p] >> (8 * k));
            }
    }
    auto block = [&](int c) { return (c / 64 / 4) * 16 + (c % 64) / 4; };
    out[5 * 256 + block(s.pos[i])] = 1;
    out[6 * 256 + block(s.lander)] = 1;
    for (int j = 0; j < s.n; ++j)
        if (j != i && s.last_peer[i][j] >= 0) out[7 * 256 + block(s.last_peer[i][j])] += 1;
}
}  // namespace

LUNAR_API const char* lm_error() { return error.c_str(); }
LUNAR_API int lm_actor_dim() { return lunar::kActorDim; }
LUNAR_API int lm_critic_dim() { return lunar::kCriticDim; }

LUNAR_API int lm_create(int batch, int team, int horizon, int mode, int range,
                        int blackout, void** out) {
    return guarded([&]() {
        if (batch < 1 || team < 2 || team > lunar::MAX_ROVERS || horizon < 1 ||
            mode < 0 || mode > 2 || range < 0 || range > 1024)
            throw std::invalid_argument("invalid batch or episode configuration");
        auto obj = std::make_unique<Batch>();
        obj->team = team; obj->horizon = horizon; obj->mode = mode;
        obj->radio = range; obj->blackout = blackout != 0;
        obj->lanes.resize(batch);
        *out = obj.release();
    });
}
LUNAR_API void lm_destroy(Batch* b) { delete b; }

LUNAR_API int lm_reset(Batch* b, int count, const int* indices,
                       const uint8_t* maps, int side) {
    return guarded([&]() {
        // Stage the replacement episodes so malformed input never leaves a live
        // batch containing a partially reset lane.
        if (side < 3 || side > 256) throw std::invalid_argument("invalid map side");
        std::vector<Lane> fresh(count);
        for (int k = 0; k < count; ++k) {
            if (indices[k] < 0 || indices[k] >= static_cast<int>(b->lanes.size()))
                throw std::invalid_argument("invalid batch index");
            fresh[k].sim.reset(maps + k * side * side, side, b->team, b->horizon, b->mode, b->radio);
            fresh[k].history.reset(fresh[k].sim);
            fresh[k].coord.reset();
        }
        b->layout.reset(side);
        for (int k = 0; k < count; ++k) b->lanes[indices[k]] = std::move(fresh[k]);
    });
}

LUNAR_API int lm_observe(Batch* b, float* actor, float* critic, uint8_t* mask) {
    return guarded([&]() {
        for (size_t lane = 0; lane < b->lanes.size(); ++lane) {
            auto& e = b->lanes[lane];
            const size_t i = lane * b->team;
            lunar::observe(e.sim, b->layout, e.history, b->blackout,
                           actor + i * lunar::kActorDim,
                           critic ? critic + i * lunar::kCriticDim : nullptr,
                           mask + i * 4);
        }
    });
}

LUNAR_API int lm_reactive(Batch* b, float* obs) {
    return guarded([&]() {
        constexpr int dx[4] = {0, 1, 0, -1}, dy[4] = {-1, 0, 1, 0};
        for (const auto& lane : b->lanes) {
            const auto& sim = lane.sim;
            for (int i = 0; i < sim.n; ++i, obs += 80) {
                std::fill_n(obs, 80, 0.0f);
                const int p = sim.pos[i], x = p % sim.side, y = p / sim.side;
                const int h = sim.heading[i], r = (h + 1) % 4;
                int k = 0;
                for (int f = 0; f <= lunar::SENSOR_RANGE; ++f) {
                    for (int l = -f; l <= f; ++l, ++k) {
                        const int nx = x + dx[h] * f + dx[r] * l;
                        const int ny = y + dy[h] * f + dy[r] * l;
                        if (nx < 0 || ny < 0 || nx >= sim.side || ny >= sim.side) {
                            obs[3*k + 1] = 1;
                            continue;
                        }
                        const int c = ny * sim.side + nx;
                        if (!sim.line_of_sight(p, c)) continue;
                        obs[3*k] = 1;
                        obs[3*k + 1] = sim.terrain[c] == lunar::HAZARD || c == sim.lander;
                        obs[3*k + 2] = sim.terrain[c] == lunar::POI;
                    }
                }
                const int to_x = sim.lander % sim.side - x, to_y = sim.lander / sim.side - y;
                obs[75] = static_cast<float>(sim.t) / sim.horizon;
                obs[76] = static_cast<float>(to_x * dx[h] + to_y * dy[h]) / (sim.side - 1);
                obs[77] = static_cast<float>(to_x * dx[r] + to_y * dy[r]) / (sim.side - 1);
                obs[78] = sim.links[i][lunar::LANDER_LINK];
                for (int j = 0; j < sim.n; ++j) if (sim.links[i][j]) obs[79] = 1;
            }
        }
    });
}

LUNAR_API int lm_step(Batch* b, const int* actions, float* reward, uint8_t* done) {
    return guarded([&]() {
        const size_t count = b->lanes.size() * b->team;
        if (std::any_of(actions, actions + count, [](int a){ return a < 0 || a > 3; }))
            throw std::invalid_argument("unknown rover action");
        for (size_t lane = 0; lane < b->lanes.size(); ++lane) {
            auto& e = b->lanes[lane];
            const auto offset = lane * b->team;
            auto* r = reward + 4 * offset;
            if (e.sim.done) std::fill_n(r, 4 * b->team, 0.0f);
            else {
                e.step(actions + offset, b->blackout);
                for (int i = 0; i < b->team; ++i) {
                    r[4*i] = static_cast<float>(e.sim.reward.team);
                    r[4*i+1] = static_cast<float>(e.sim.reward.difference[i]);
                    r[4*i+2] = static_cast<float>(e.sim.reward.shaping[i]);
                    r[4*i+3] = static_cast<float>(e.sim.reward.flat);
                }
            }
            done[lane] = e.sim.done;
        }
    });
}

LUNAR_API int lm_heuristic(Batch* b, int q, int* actions) {
    return guarded([&]() {
        for (size_t lane = 0; lane < b->lanes.size(); ++lane) {
            auto& e = b->lanes[lane];
            for (int i = 0; i < b->team; ++i)
                actions[lane*b->team+i] = lunar::frontier_action(e.sim, e.history, i, q, b->blackout);
        }
    });
}

// Teammate-aware frontier hand rule. params: beta, radius, extra, q_send, q_peer, q_home, sweep_k,
// commit, send_gap. Computes one action per rover without stepping.
LUNAR_API int lm_coord(Batch* b, const double* params, int* actions) {
    return guarded([&]() {
        lunar::CoordParams p;
        p.beta = params[0]; p.radius = params[1]; p.extra = params[2];
        p.q_send = static_cast<int>(params[3]); p.q_peer = static_cast<int>(params[4]);
        p.q_home = static_cast<int>(params[5]); p.sweep_k = static_cast<int>(params[6]);
        p.commit = static_cast<int>(params[7]); p.send_gap = static_cast<int>(params[8]);
        for (size_t lane = 0; lane < b->lanes.size(); ++lane) {
            auto& e = b->lanes[lane];
            for (int i = 0; i < b->team; ++i)
                actions[lane*b->team+i] = lunar::coord_action(e.sim, e.history, e.coord, i, p);
        }
    });
}

LUNAR_API int lm_run_heuristic(Batch* b, int q) {
    return guarded([&]() {
        for (auto& e : b->lanes) {
            int actions[lunar::MAX_ROVERS];
            while (!e.sim.done) {
                for (int i = 0; i < b->team; ++i)
                    actions[i] = lunar::frontier_action(e.sim, e.history, i, q, b->blackout);
                e.step(actions, b->blackout);
            }
        }
    });
}

LUNAR_API int lm_metrics(Batch* b, double* out) {
    return guarded([&]() {
        for (size_t lane = 0; lane < b->lanes.size(); ++lane) {
            const auto metrics = b->lanes[lane].sim.metrics();
            std::copy(metrics.begin(), metrics.end(), out + lane * metrics.size());
        }
    });
}

LUNAR_API int lm_state(Batch* b, int* pos, int* heading, int* times, int* delivered, int* target) {
    return guarded([&]() {
        for (size_t k = 0; k < b->lanes.size(); ++k) {
            const auto& sim = b->lanes[k].sim;
            std::copy_n(sim.pos, sim.n, pos + k*b->team);
            std::copy_n(sim.heading, sim.n, heading + k*b->team);
            times[k] = sim.t;
            delivered[k] = sim.delivered_count;
            target[k] = sim.target_count;
        }
    });
}

// One byte per cell: a heading-up crop x crop view of the rover's own map (flags), and 8 north-up planes of
// per-block counts at side/pool resolution. Reads only the rover's own knowledge.
LUNAR_API int lm_map_planes(Batch* b, int crop, int pool, uint8_t* ego, uint8_t* coarse) {
    return guarded([&]() {
        if (crop < 3 || crop % 2 == 0) throw std::invalid_argument("crop must be odd and >= 3");
        for (size_t lane = 0; lane < b->lanes.size(); ++lane) {
            const auto& e = b->lanes[lane];
            if (e.sim.side % pool) throw std::invalid_argument("pool must divide the map side");
            const int g = e.sim.side / pool, area = g * g;
            for (int i = 0; i < e.sim.n; ++i) {
                const size_t r = lane * b->team + i;
                ego_crop(e.sim, i, crop, ego + r * crop * crop);
                if (e.sim.side == 64 && pool == 4) coarse_fast64(e.sim, e.history, i, coarse + r * 8 * area);
                else coarse_generic(e.sim, e.history, i, pool, coarse + r * 8 * area);
            }
        }
    });
}
