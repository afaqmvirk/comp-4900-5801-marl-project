#include "coord.hpp"
#include <algorithm>
#include <cstdlib>
#include <limits>

namespace lunar {
namespace {
constexpr int dx[4] = {0, 1, 0, -1};
constexpr int dy[4] = {-1, 0, 1, 0};

int popcount_all(const Bits& b) {
    int n = 0;
    for (auto w : b) n += __builtin_popcountll(w);
    return n;
}
int manhattan(const Sim& s, int a, int b) {
    return std::abs(a % s.side - b % s.side) + std::abs(a / s.side - b / s.side);
}
int neighbour(const Sim& s, int cell, int d) {
    const int x = cell % s.side + dx[d], y = cell / s.side + dy[d];
    return x < 0 || x >= s.side || y < 0 || y >= s.side ? -1 : y * s.side + x;
}
bool free_known(const Sim& s, int i, int c) {
    return has(s.known[i], c) && s.terrain[c] != HAZARD && c != s.lander;
}
bool frontier(const Sim& s, int i, int c) {
    for (int d = 0; d < 4; ++d) {
        const int n = neighbour(s, c, d);
        if (n >= 0 && !has(s.known[i], n)) return true;
    }
    return false;
}
int step_toward(const Sim& s, int i, int next) {
    const int p = s.pos[i], h = s.heading[i];
    int d = 0;
    for (; d < 4; ++d) if (neighbour(s, p, d) == next) break;
    const int delta = (d - h + 4) % 4;
    if (delta == 0) return FORWARD;
    if (delta == 1) return RIGHT;
    if (delta == 3) return LEFT;
    return (s.t / 13) % 2 ? RIGHT : LEFT;
}

// Breadth-first search over known free cells. score(c, d) < 0 means "not a goal". Returns the path
// (excluding the start) to the lowest-scoring goal found, searching to d_first + extra once a goal
// is found (extra < 0: whole region). found=false if no goal.
template <class Score>
std::vector<int> bfs(const Sim& s, const FeatureState& hist, int i, Score score, double extra, bool& found) {
    thread_local std::vector<int> prev, dist, queue;
    const int cells = s.side * s.side, start = s.pos[i], h = s.heading[i];
    prev.assign(cells, -2); dist.assign(cells, 0); queue.clear();
    prev[start] = -1; queue.push_back(start);
    const int launch = hist.launch[i];
    const int sign = (launch % s.side + launch / s.side + s.t / 13) % 2;
    const int turn = sign ? 1 : 3;
    const int order[4] = {h, (h + turn) % 4, (h + 4 - turn) % 4, (h + 2) % 4};
    int best = -1;
    double best_score = std::numeric_limits<double>::infinity();
    double limit = std::numeric_limits<double>::infinity();
    for (size_t k = 0; k < queue.size(); ++k) {
        const int c = queue[k];
        if (dist[c] > limit) break;
        const double sc = score(c, dist[c]);
        if (sc >= 0) {
            if (best < 0 || sc < best_score) { best = c; best_score = sc; }
            if (extra >= 0 && limit == std::numeric_limits<double>::infinity()) limit = dist[c] + extra;
        }
        for (int d : order) {
            const int n = neighbour(s, c, d);
            if (n < 0 || prev[n] != -2 || !free_known(s, i, n)) continue;
            if (c == start && n == hist.blocked_cell[i] && s.t < hist.blocked_until[i]) continue;
            prev[n] = c; dist[n] = dist[c] + 1; queue.push_back(n);
        }
    }
    found = best >= 0;
    std::vector<int> path;
    for (int c = best; found && c != start; c = prev[c]) path.push_back(c);
    std::reverse(path.begin(), path.end());
    return path;
}
}  // namespace

int coord_action(const Sim& s, const FeatureState& hist, CoordMemory& m, int i, const CoordParams& p) {
    if (s.done) return LEFT;
    const int pos = s.pos[i], h = s.heading[i], t_left = s.horizon - s.t;
    auto& plan = m.plan[i];
    // Keep the plan consistent with what happened last tick.
    if (hist.last_forward_failure[i]) plan.clear();
    if (!plan.empty() && plan.front() == pos) plan.erase(plan.begin());

    int pending = 0;
    for (size_t w = 0; w < s.target.size(); ++w)
        pending += __builtin_popcountll(s.known[i][w] & ~s.acked[i][w] & s.target[w]);
    const int home = manhattan(s, pos, s.lander);
    const bool lander_link = s.links[i][LANDER_LINK];
    if (s.mode != 2 && lander_link && pending > 0 && (pending >= p.q_send || t_left <= home + 6)) {
        m.last_send[i] = s.t; m.last_shared[i] = popcount_all(s.known[i]);
        return SEND;
    }
    bool peer_link = false;
    for (int j = 0; j < s.n; ++j) if (j != i && s.links[i][j]) peer_link = true;
    const int known_count = popcount_all(s.known[i]);
    if (s.mode == 0 && p.q_peer > 0 && peer_link && known_count - m.last_shared[i] >= p.q_peer &&
        s.t - m.last_send[i] >= p.send_gap) {
        m.last_send[i] = s.t; m.last_shared[i] = known_count;
        return SEND;
    }
    const bool going_home = !lander_link && pending > 0 &&
        ((p.q_home > 0 && pending >= p.q_home) || t_left < 2 * home + 5);
    if (going_home) {
        bool found = false;
        auto path = bfs(s, hist, i, [&](int c, int d) { return manhattan(s, c, s.lander) * 1000.0 + d; }, -1.0, found);
        if (found && !path.empty()) return step_toward(s, i, path.front());
    }
    if (p.sweep_k > 0) {
        const int ahead = neighbour(s, pos, h);
        bool occupied = false;
        for (int j = 0; j < s.n; ++j) if (s.pos[j] == ahead) occupied = true;
        if (ahead >= 0 && free_known(s, i, ahead) && !occupied) {
            const int x = pos % s.side, y = pos / s.side, r = (h + 1) % 4;
            int unknown = 0;
            for (int l = -4; l <= 4; ++l) {
                const int cx = x + 5 * dx[h] + l * dx[r], cy = y + 5 * dy[h] + l * dy[r];
                if (cx >= 0 && cy >= 0 && cx < s.side && cy < s.side && !has(s.known[i], cy * s.side + cx)) ++unknown;
            }
            if (unknown >= p.sweep_k) return FORWARD;
        }
    }
    if (!plan.empty() && s.t - m.plan_t[i] < p.commit && frontier(s, i, plan.back()) &&
        free_known(s, i, plan.front()) && manhattan(s, plan.front(), pos) == 1)
        return step_toward(s, i, plan.front());
    int peers[MAX_ROVERS], np = 0;
    for (int j = 0; j < s.n; ++j) if (j != i && s.last_peer[i][j] >= 0) peers[np++] = s.last_peer[i][j];
    bool found = false;
    auto path = bfs(s, hist, i, [&](int c, int d) {
        if (!frontier(s, i, c)) return -1.0;
        double pen = 0;
        if (p.beta > 0) for (int k = 0; k < np; ++k) {
            const int md = manhattan(s, c, peers[k]);
            if (md < p.radius) pen += p.beta * (p.radius - md);
        }
        return d + pen;
    }, p.beta > 0 ? p.extra * p.beta * p.radius : 0.0, found);
    if (!found) { plan.clear(); return LEFT; }
    if (path.empty()) {
        plan.clear();
        const int order[4] = {h, (h + 1) % 4, (h + 3) % 4, (h + 2) % 4};
        for (int d : order) {
            const int n = neighbour(s, pos, d);
            if (n >= 0 && !has(s.known[i], n)) return d == h ? FORWARD : ((d - h + 4) % 4 == 1 ? RIGHT : LEFT);
        }
        return LEFT;
    }
    plan = path; m.plan_t[i] = s.t;
    return step_toward(s, i, path.front());
}

}  // namespace lunar
