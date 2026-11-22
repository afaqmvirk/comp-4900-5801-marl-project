#include "../native/sim.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using namespace lunar;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void near(double a, double b, const char* message) { check(std::abs(a - b) < 1e-8, message); }

std::vector<std::uint8_t> board(int side) {
    std::vector<std::uint8_t> grid(side * side);
    grid[(side / 2) * side + side / 2] = LANDER;
    return grid;
}
void act(Sim& s, std::array<int, MAX_ROVERS> actions) { s.step(actions.data()); }

void test_geometry() {
    auto grid = board(13);
    grid[2 * 13 + 6] = HAZARD;
    Sim s;
    s.reset(grid.data(), 13, 3, 20);
    check(has(s.seen[0], 2 * 13 + 6), "first obstacle must be visible");
    check(!has(s.seen[0], 13 + 6), "cell past blocker must be occluded");
    check(has(s.seen[0], 4 * 13 + 7), "cone includes its 45-degree boundary");
    check(!has(s.seen[0], 4 * 13 + 8), "outside cone");
    check(!has(s.seen[0], 6 * 13 + 6), "rear cell outside sight");
    check(!has(s.target, 2 * 13 + 6) && !has(s.target, s.lander), "target excludes obstacles and lander");
    check(!s.line_of_sight(13 + 6, 2 * 13 + 7), "line touching corner of hazard is blocked");
    for (int a = 0; a < 13 * 13; ++a)
        for (int b = 0; b < 13 * 13; ++b)
            check(s.line_of_sight(a, b) == s.line_of_sight(b, a), "LOS must be symmetric");
}

void test_collisions() {
    auto grid = board(9);
    Sim s;
    s.reset(grid.data(), 9, 3, 20);
    const int north = s.pos[0], east = s.pos[2];
    s.heading[0] = 1;
    s.heading[2] = 0;
    act(s, {FORWARD, SEND, FORWARD});
    check(s.pos[0] == north && s.pos[2] == east, "simultaneous conflict blocked");
    near(s.metrics()[10], 2, "failed forward count");
    s.heading[0] = 2;
    act(s, {FORWARD, SEND, LEFT});
    check(s.pos[0] == north, "cannot enter lander");
    s.reset(grid.data(), 9, 5, 20);
    s.heading[0] = 1;
    s.heading[4] = 3;
    const int northeast = s.pos[4];
    act(s, {FORWARD, SEND, LEFT, RIGHT, FORWARD});
    check(s.pos[0] == north && s.pos[4] == northeast, "cannot swap");
    s.heading[4] = 0;
    act(s, {FORWARD, SEND, LEFT, RIGHT, FORWARD});
    check(s.pos[0] == north && s.pos[4] == northeast - 9, "occupied at start blocks a following move");
    s.reset(grid.data(), 9, 2, 20);
    for (int t = 0; t < 5; ++t) act(s, {FORWARD, LEFT});
    check(s.pos[0] == 4 && s.metrics()[10] == 2, "boundary is impassable");
    grid[2 * 9 + 4] = HAZARD;
    s.reset(grid.data(), 9, 2, 20);
    act(s, {FORWARD, SEND});
    check(s.pos[0] == north, "hazard is impassable");
}

// A separate, scalar implementation enumerates all sets of agents carried by
// physical routes, instead of deleting one agent and propagating bit planes.
// It also recomputes the actual lander map from the packet schedule.
struct RouteOracle {
    using Routes = std::uint32_t;  // bit S means coalition S supports a path
    std::vector<std::vector<Routes>> packets;
    std::vector<Routes> lander;
    std::array<double, MAX_ROVERS> shaping_total{};
    std::array<double, MAX_ROVERS> initial_phi{};
    int redundant_deliveries = 0;
    explicit RouteOracle(const Sim& s)
        : packets(s.n, std::vector<Routes>(s.side * s.side)), lander(s.side * s.side) {
        observe(s);
        for (int i = 0; i < s.n; ++i)
            for (int c = 0; c < s.side * s.side; ++c)
                if (has(s.target, c) && has(s.known[i], c)) initial_phi[i] += .25 * (1 + 5 * has(s.pois, c));
    }
    void observe(const Sim& s) {
        for (int i = 0; i < s.n; ++i)
            for (int c = 0; c < s.side * s.side; ++c)
                if (has(s.seen[i], c)) packets[i][c] |= Routes{1} << (1 << i);
    }
    void verify(Sim& s, std::array<int, MAX_ROVERS> actions) {
        auto previous = packets;
        auto old_lander = lander;
        for (int i = 0; i < s.n; ++i) {
            if (actions[i] != SEND && s.mode != AUTOMATIC) continue;
            for (int c = 0; c < s.side * s.side; ++c) {
                const auto routes = previous[i][c];
                if (!routes) continue;
                if (s.links[i][LANDER_LINK]) lander[c] |= routes;
                for (int j = 0; j < s.n; ++j) {
                    if (!s.links[i][j]) continue;
                    for (int set = 1; set < 1 << s.n; ++set)
                        if (routes & (Routes{1} << set)) packets[j][c] |= Routes{1} << (set | (1 << j));
                }
            }
        }
        act(s, actions);
        observe(s);
        std::array<double, MAX_ROVERS> marginal{};
        std::array<bool, MAX_ROVERS> absent_from_complete{};
        double team = 0, flat = 0;
        int mapped = 0;
        for (int c = 0; c < s.side * s.side; ++c) {
            if (!has(s.target, c)) continue;
            check(bool(lander[c]) == has(s.delivered, c), "cell-by-cell lander oracle disagrees");
            for (int i = 0; i < s.n; ++i)
                check(bool(packets[i][c]) == has(s.known[i], c), "cell-by-cell private map oracle disagrees");
            if (!lander[c]) continue;
            ++mapped;
            const bool fresh = !old_lander[c];
            const double weight = (1 + .05 * (1. - double(s.t) / s.horizon)) + 5 * has(s.pois, c);
            if (fresh) { team += weight; flat += 1; }
            bool anyone_essential = false;
            for (int i = 0; i < s.n; ++i) {
                bool essential = true;
                for (int set = 1; set < 1 << s.n; ++set)
                    if ((lander[c] & (Routes{1} << set)) && !(set & (1 << i))) essential = false;
                if (essential && fresh) marginal[i] += weight;
                absent_from_complete[i] |= essential;
                anyone_essential |= essential;
            }
            if (fresh && !anyone_essential) ++redundant_deliveries;
        }
        if (mapped == s.target_count) {
            team += .1 * mapped;
            for (int i = 0; i < s.n; ++i) if (absent_from_complete[i]) marginal[i] += .1 * mapped;
        }
        near(s.reward.team, team, "team reward disagrees");
        near(s.reward.flat, flat, "flat reward disagrees");
        for (int i = 0; i < s.n; ++i) {
            near(s.reward.difference[i], marginal[i], "trajectory deletion disagrees with enumerated paths");
            shaping_total[i] += std::pow(.99, s.t - 1) * s.reward.shaping[i];
            if (s.done) near(shaping_total[i], -initial_phi[i], "finite horizon potential must telescope");
        }
    }
};

void test_relay_and_interventions() {
    auto grid = board(13);
    const int token = 6;  // Row zero, visible only to the north explorer on this trace.
    grid[token] = POI;
    for (int mode : {BROADCAST, LANDER_ONLY}) {
        Sim s;
        s.reset(grid.data(), 13, 3, 6, mode, 2);
        RouteOracle oracle(s);
        oracle.verify(s, {FORWARD, LEFT, LEFT});
        oracle.verify(s, {FORWARD, RIGHT, FORWARD});
        oracle.verify(s, {RIGHT, LEFT, LEFT});
        oracle.verify(s, {RIGHT, RIGHT, FORWARD});
        check(has(s.seen[0], token) && !has(s.known[2], token), "relay test source payload");
        check(!s.links[0][LANDER_LINK] && s.links[0][2] == (mode == BROADCAST), "relay topology");
        oracle.verify(s, {SEND, LEFT, SEND});
        check(!has(s.delivered, token), "no same-tick multi-hop");
        check(has(s.known[2], token) == (mode == BROADCAST), "recipient knowledge follows physical links");
        check(!has(s.acked[0], token), "peer transfer never creates direct ACK");
        oracle.verify(s, {LEFT, LEFT, SEND});
        check(has(s.delivered, token) == (mode == BROADCAST), "second hop reaches lander");
        check(!has(s.acked[0], token), "lander never broadcasts delivery status");
        if (mode == BROADCAST) {
            check(s.metrics()[8] >= 1 && s.reward.difference[0] > 0 && s.reward.difference[2] > 0,
                  "essential explorer and relay both earn credit");
            check(has(s.acked[2], token), "only direct sender records ACK");
        }
    }
}

void test_reward_and_metrics() {
    auto grid = board(9);
    grid[0] = POI;
    std::mt19937 rng(20261121);
    int redundant = 0;
    for (int mode : {BROADCAST, LANDER_ONLY, AUTOMATIC}) {
        for (int n : {2, 3, 4, 5}) {
            Sim s;
            s.reset(grid.data(), 9, n, 40, mode);
            RouteOracle oracle(s);
            double coverage_sum = 0;
            while (!s.done) {
                std::array<int, MAX_ROVERS> actions{};
                for (int i = 0; i < n; ++i) actions[i] = int(rng() % 4);
                oracle.verify(s, actions);
                coverage_sum += double(s.delivered_count) / s.target_count;
            }
            redundant += oracle.redundant_deliveries;
            const auto m = s.metrics();
            near(m[0], (coverage_sum + (s.horizon - s.t) * m[2]) / s.horizon, "normalized AUC");
            check(m[4] > 0 && m[4] <= 40, "censored POI arrival");
            if (mode == LANDER_ONLY) near(m[8], 0., "lander-only cannot relay");
            if (mode == AUTOMATIC) near(m[9], s.t * n, "automatic packets are sent with motor actions");
        }
    }
    check(redundant > 0, "oracle exercised redundant independent deliveries");
    auto small = board(3);
    Sim s;
    s.reset(small.data(), 3, 5, 20, AUTOMATIC);
    RouteOracle oracle(s);
    while (!s.done) oracle.verify(s, {RIGHT, RIGHT, RIGHT, RIGHT, RIGHT});
    check(s.t < 20 && s.metrics()[2] == 1, "early completion exercised");
    check(s.metrics()[0] > .5 && s.metrics()[1] == 1., "completed AUC padded through horizon");
}
}  // namespace

int main() {
    try {
        test_geometry();
        test_collisions();
        test_relay_and_interventions();
        test_reward_and_metrics();
        std::cout << "Simulator geometry, transitions, credit paths, shaping and metrics passed.\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
