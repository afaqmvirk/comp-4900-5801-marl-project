// Frozen-policy transport intervention. The original simulator and encoder are
// linked unchanged. This scorer never enters an actor feature or action mask.
#include "features.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using namespace lunar;
using Stats = std::array<double, 13>;

struct Trial {
    Sim rover;
    FeatureState history;
    Bits accepted;
    int count = 0, poi_count = 0, useful = 0;
    double area = 0, arrival_sum = 0;
    Stats full_result{};
    bool full_finished = false, direct_finished = false;

    void reset(const uint8_t* map, int side, int n, int horizon, int range) {
        rover.reset(map, side, n, horizon, BROADCAST, range);
        history.reset(rover);
        accepted = rover.initial;
    }

    void direct_uploads(const int* actions) {
        bool useful_send[MAX_ROVERS]{};
        for (size_t w = 0; w < accepted.size(); ++w) {
            uint64_t upload = 0;
            for (int i = 0; i < rover.n; ++i) {
                if (actions[i] != SEND) continue;
                if (rover.links[i][LANDER_LINK]) {
                    const auto direct = rover.seen[i][w];
                    useful_send[i] |= bool(direct & rover.target[w] & ~accepted[w]);
                    upload |= direct;
                }
                for (int j = 0; j < rover.n; ++j) {
                    if (rover.links[i][j])
                        useful_send[i] |= bool(rover.known[i][w] & rover.target[w] & ~rover.known[j][w]);
                }
            }
            const auto fresh = upload & rover.target[w] & ~accepted[w];
            const int points = __builtin_popcountll(fresh & rover.pois[w]);
            count += __builtin_popcountll(fresh);
            poi_count += points;
            arrival_sum += (rover.t + 1) * points;
            accepted[w] |= upload;
        }
        useful += std::count(useful_send, useful_send + rover.n, true);
    }

    void step(const int* actions, bool blackout) {
        if (direct_finished) return;
        direct_uploads(actions);
        int previous[MAX_ROVERS]{};
        std::copy_n(rover.pos, rover.n, previous);
        rover.step(actions);
        history.after_step(rover, actions, previous, blackout);
        area += count;
        if (rover.done && !full_finished) {
            full_finished = true;
            full_result = rover.metrics();
        }
        direct_finished = count == rover.target_count || rover.t == rover.horizon;
        // Full completion may precede direct-only completion. Continue the
        // physical mission exclusively to give the second condition its own
        // horizon. The first condition's terminal metrics are already sealed.
        if (!direct_finished) rover.done = false;
    }

    Stats direct_result() const {
        // Sight, movements and sends come from this trajectory's actual endpoint.
        auto result = rover.metrics();
        const bool complete = count == rover.target_count;
        const double padded_area = area + (complete ? (rover.horizon - rover.t) * count : 0);
        result[0] = padded_area / (double(rover.horizon) * rover.target_count);
        result[1] = double(count) / rover.target_count;
        result[2] = complete;
        result[4] = rover.poi_count ? (arrival_sum + (rover.poi_count-poi_count)*rover.horizon) / rover.poi_count : 0.;
        result[6] = result[9] ? useful / result[9] : 0.;
        result[8] = 0.;
        result[12] = rover.poi_count ? double(poi_count) / rover.poi_count : 0.;
        return result;
    }
};

struct PairedBatch {
    std::vector<Trial> trials;
    Layout layout;
    int team = 0;
    bool blackout = false;
};

thread_local std::string error;
template<class Fn> int guarded(Fn fn) {
    try { fn(); return 0; }
    catch (const std::exception& exc) { error = exc.what(); return -1; }
}
}  // namespace

API const char* tp_error() { return error.c_str(); }

API int tp_create(const uint8_t* maps, int batch, int side, int n, int horizon,
                  int blackout, int range, PairedBatch** output) {
    return guarded([&] {
        if (!maps || batch < 1 || side < 3 || side > 256 || !output)
            throw std::invalid_argument("invalid paired map batch");
        auto env = std::make_unique<PairedBatch>();
        env->team = n;
        env->blackout = blackout != 0;
        env->trials.resize(batch);
        for (int e = 0; e < batch; ++e)
            env->trials[e].reset(maps + e*side*side, side, n, horizon, range);
        env->layout.reset(side);
        *output = env.release();
    });
}
API void tp_destroy(PairedBatch* env) { delete env; }

API int tp_observe(PairedBatch* env, float* actor, uint8_t* mask) {
    return guarded([&] {
        for (const auto& trial : env->trials) {
            lunar::observe(trial.rover, env->layout, trial.history, env->blackout, actor, nullptr, mask);
            actor += env->team * lunar::kActorDim;
            mask += env->team * 4;
        }
    });
}
API int tp_step(PairedBatch* env, const int* actions, uint8_t* done) {
    return guarded([&] {
        if (std::any_of(actions, actions + env->team * env->trials.size(),
                        [](int a) { return a < lunar::LEFT || a > lunar::SEND; }))
            throw std::invalid_argument("invalid action");
        for (auto& trial : env->trials) {
            trial.step(actions, env->blackout);
            *done++ = trial.direct_finished;
            actions += env->team;
        }
    });
}
API int tp_metrics(PairedBatch* env, double* output) {
    return guarded([&] {
        for (const auto& trial : env->trials) {
            const auto full = trial.full_finished ? trial.full_result : trial.rover.metrics();
            const auto direct = trial.direct_result();
            output = std::copy(full.begin(), full.end(), output);
            output = std::copy(direct.begin(), direct.end(), output);
        }
    });
}
