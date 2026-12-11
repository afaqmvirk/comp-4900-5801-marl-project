#include "sim.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace lunar {
namespace {

constexpr int dx[] = {0, 1, 0, -1};
constexpr int dy[] = {-1, 0, 1, 0};
constexpr std::uint32_t UNCOMPUTED = 1u << 31;
constexpr double gamma = .99;

int count(std::uint64_t x) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

double fraction(double a, double b) { return b ? a / b : 0.; }

}  // namespace

void Sim::reset(const std::uint8_t* grid, int size, int rovers, int limit,
                int radio_mode, int range) {
    if (!grid || size < 3 || size > 256 || rovers < 2 || rovers > MAX_ROVERS || limit < 1 ||
        radio_mode < BROADCAST || radio_mode > AUTOMATIC || range < 0 || range > 1024)
        throw std::invalid_argument("invalid dimensions, team size, horizon, or radio configuration");
    side = size;
    n = rovers;
    horizon = limit;
    mode = radio_mode;
    radio_range = range;
    terrain.assign(grid, grid + side * side);
    words = (side * side + 63) / 64;
    initial.assign(words, 0);
    target.assign(words, 0);
    pois.assign(words, 0);
    lander = -1;
    for (int c = 0; c < side * side; ++c) {
        if (terrain[c] > LANDER) throw std::invalid_argument("unknown terrain code");
        if (terrain[c] == LANDER) {
            if (lander >= 0) throw std::invalid_argument("multiple landers");
            lander = c;
        }
    }
    if (lander < 0 || lander % side < 1 || lander % side >= side - 1 ||
        lander / side < 1 || lander / side >= side - 1)
        throw std::invalid_argument("lander must have an interior 3x3 neighbourhood");
    // Reserve the same deployable neighbourhood for all supported team sizes.
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            if (terrain[lander + y * side + x] == HAZARD)
                throw std::invalid_argument("lander neighbourhood obstructed");
    const int starts[] = {-side, side, 1, -1, 1 - side};
    constexpr int outward[] = {0, 2, 1, 3, 1};
    mark(initial, lander);
    for (int i = 0; i < n; ++i) {
        pos[i] = lander + starts[i];
        heading[i] = outward[i];
        mark(initial, pos[i]);
    }
    target_count = 0;
    poi_count = 0;
    for (int c = 0; c < side * side; ++c) {
        if (has(initial, c) || terrain[c] == HAZARD) continue;
        mark(target, c);
        ++target_count;
        if (terrain[c] == POI) {
            mark(pois, c);
            ++poi_count;
        }
    }
    if (!target_count) throw std::invalid_argument("empty mapping target");
    t = 0;
    done = false;
    delivered = initial;
    delivered_count = delivered_poi_count = 0;
    coverage_sum = poi_arrival_sum = 0;
    relay_cells = sends = useful_sends = forwards = failed_forwards = 0;
    reward = {};
    for (int i = 0; i < n; ++i) {
        known[i] = initial;
        seen[i].assign(words, 0);
        acked[i] = initial;
        shadow_lander[i] = initial;
        shadow_delivered_count[i] = 0;
        for (int j = 0; j < n; ++j) {
            shadow[i][j] = initial;
            last_peer[i][j] = last_seen_peer[i][j] = pos[j];
        }
    }
    cone_cache.assign(side * side * 4, UNCOMPUTED);
    for (int h = 0; h < 4; ++h) {
        int k = 0;
        cell_offset[h][k++] = 0;
        for (int f = 1; f <= SENSOR_RANGE; ++f)
            for (int l = -f; l <= f; ++l)
                cell_offset[h][k++] = (dy[h] * f + dx[h] * l) * side + dx[h] * f - dy[h] * l;
    }
    update_links();
    for (int i = 0; i < n; ++i) {
        sense(i);
        phi[i] = potential(i);
    }
}

// Closed-cell supercover between cell centres. At a grid corner both adjoining
// side cells are touched. Endpoints are excluded so a first hazard can be seen.
bool Sim::line_of_sight(int from, int to) const {
    const int diff_x = to % side - from % side, diff_y = to / side - from / side;
    const int nx = std::abs(diff_x), ny = std::abs(diff_y);
    const int step_x = (diff_x > 0) - (diff_x < 0);
    const int step_y = ((diff_y > 0) - (diff_y < 0)) * side;
    int c = from, cross_x = ny, cross_y = nx;
    while (c != to) {
        if (cross_x == cross_y) {
            if (terrain[c + step_x] == HAZARD || terrain[c + step_y] == HAZARD) return false;
            c += step_x + step_y;
            cross_x += 2 * ny;
            cross_y += 2 * nx;
        } else if (cross_x < cross_y) {
            c += step_x;
            cross_x += 2 * ny;
        } else {
            c += step_y;
            cross_y += 2 * nx;
        }
        if (c != to && terrain[c] == HAZARD) return false;
    }
    return true;
}

void Sim::update_links() {
    auto reachable = [this](int a, int b) {
        const int x = a % side - b % side, y = a / side - b / side;
        return (!radio_range || x * x + y * y <= radio_range * radio_range) && line_of_sight(a, b);
    };
    for (int i = 0; i < n; ++i) {
        links[i][i] = false;
        links[i][LANDER_LINK] = reachable(pos[i], lander);
        for (int j = 0; j < i; ++j)
            links[i][j] = links[j][i] = mode != LANDER_ONLY && reachable(pos[i], pos[j]);
    }
}

void Sim::sense(int i) {
    const int origin = pos[i], h = heading[i];
    auto& mask = cone_cache[4 * origin + h];
    if (mask == UNCOMPUTED) {
        mask = 1;
        int k = 1;
        for (int f = 1; f <= SENSOR_RANGE; ++f) {
            for (int l = -f; l <= f; ++l, ++k) {
                const int x = origin % side + dx[h] * f - dy[h] * l;
                const int y = origin / side + dy[h] * f + dx[h] * l;
                if (x >= 0 && x < side && y >= 0 && y < side &&
                    line_of_sight(origin, y * side + x))
                    mask |= std::uint32_t{1} << k;
            }
        }
    }
    for (int k = 0; k < 25; ++k) {
        if (!(mask & (std::uint32_t{1} << k))) continue;
        const int c = origin + cell_offset[h][k];
        if (has(seen[i], c)) continue;
        mark(seen[i], c);
        mark(known[i], c);
        for (int removed = 0; removed < n; ++removed)
            if (removed != i) mark(shadow[removed][i], c);
    }
    // A visible peer is current information even when the terrain was known.
    for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        const int x = pos[j] % side - origin % side, y = pos[j] / side - origin / side;
        const int forward = dx[h] * x + dy[h] * y;
        const int lateral = -dy[h] * x + dx[h] * y;
        if (forward >= 1 && forward <= SENSOR_RANGE && std::abs(lateral) <= forward &&
            line_of_sight(origin, pos[j]))
            last_peer[i][j] = last_seen_peer[i][j] = pos[j];
    }
}

double Sim::potential(int i) const {
    int weight = 0;
    for (int w = 0; w < words; ++w) {
        const auto pending = known[i][w] & target[w] & ~delivered[w];
        weight += count(pending) + 5 * count(pending & pois[w]);
    }
    return .25 * weight;
}

void Sim::transmit(const bool* sending) {
    // Each word is an independent packet slice. Snapshot all senders before
    // merging into any receiver: a packet can advance at most one hop per tick.
    bool useful[MAX_ROVERS]{};
    for (int i = 0; i < n; ++i) {
        if (!sending[i]) continue;
        ++sends;
        for (int j = 0; j < n; ++j)
            if (links[i][j]) last_peer[j][i] = pos[i];
    }
    const double cell_value = 1. + .05 * (1. - double(t) / horizon);
    for (int w = 0; w < words; ++w) {
        std::uint64_t incoming[MAX_ROVERS]{}, lander_packet = 0, direct = 0;
        for (int i = 0; i < n; ++i) {
            if (!sending[i]) continue;
            const auto packet = known[i][w];
            if (links[i][LANDER_LINK]) {
                useful[i] |= bool(packet & target[w] & ~delivered[w]);
                lander_packet |= packet;
                direct |= seen[i][w];
                acked[i][w] |= packet;
            }
            for (int j = 0; j < n; ++j) {
                if (!links[i][j]) continue;
                useful[i] |= bool(packet & target[w] & ~known[j][w]);
                incoming[j] |= packet;
            }
        }
        const auto fresh = lander_packet & target[w] & ~delivered[w];
        const int cells = count(fresh), points = count(fresh & pois[w]);
        delivered_count += cells;
        delivered_poi_count += points;
        relay_cells += count(fresh & ~direct);
        poi_arrival_sum += double(t) * points;
        reward.flat += cells;
        reward.team += cells * cell_value + 5 * points;
        delivered[w] |= lander_packet;
        for (int i = 0; i < n; ++i) known[i][w] |= incoming[i];

        for (int removed = 0; removed < n; ++removed) {
            std::uint64_t remaining_in[MAX_ROVERS]{}, remaining_delivery = 0;
            for (int i = 0; i < n; ++i) {
                if (!sending[i] || i == removed) continue;
                const auto packet = shadow[removed][i][w];
                if (links[i][LANDER_LINK]) remaining_delivery |= packet;
                for (int j = 0; j < n; ++j)
                    if (links[i][j] && j != removed) remaining_in[j] |= packet;
            }
            shadow_delivered_count[removed] += count(remaining_delivery & target[w] & ~shadow_lander[removed][w]);
            shadow_lander[removed][w] |= remaining_delivery;
            const auto lost = fresh & ~shadow_lander[removed][w];
            reward.difference[removed] += cell_value * count(lost) + 5 * count(lost & pois[w]);
            for (int j = 0; j < n; ++j) shadow[removed][j][w] |= remaining_in[j];
        }
    }
    for (int i = 0; i < n; ++i) useful_sends += useful[i];
    if (delivered_count == target_count) {
        const double bonus = .1 * target_count;
        reward.team += bonus;
        for (int i = 0; i < n; ++i)
            if (shadow_delivered_count[i] != target_count) reward.difference[i] += bonus;
    }
}

void Sim::step(const int* actions) {
    if (done || !actions) throw std::invalid_argument("step requires an active episode and joint action");
    bool sending[MAX_ROVERS]{}, moving[MAX_ROVERS]{};
    int destination[MAX_ROVERS]{};
    for (int i = 0; i < n; ++i)
        if (actions[i] < LEFT || actions[i] > SEND) throw std::invalid_argument("unknown rover action");
    for (int i = 0; i < n; ++i) {
        const int a = actions[i];
        sending[i] = mode == AUTOMATIC || a == SEND;
        if (a != FORWARD) continue;
        ++forwards;
        const int x = pos[i] % side + dx[heading[i]], y = pos[i] / side + dy[heading[i]];
        if (x < 0 || x >= side || y < 0 || y >= side) continue;
        const int target_cell = y * side + x;
        if (target_cell == lander || terrain[target_cell] == HAZARD ||
            std::find(pos, pos + n, target_cell) != pos + n) continue;
        moving[i] = true;
        destination[i] = target_cell;
    }
    for (int i = 0; i < n; ++i) {
        if (!moving[i]) continue;
        for (int j = i + 1; j < n; ++j) {
            if (moving[j] && destination[i] == destination[j]) {
                // Keep scanning: a third or fourth rover can request the same cell.
                moving[i] = moving[j] = false;
            }
        }
    }
    reward = {};
    ++t;
    if (std::find(sending, sending + n, true) != sending + n) transmit(sending);
    bool any_moved = false;
    for (int i = 0; i < n; ++i) {
        if (actions[i] == LEFT) heading[i] = (heading[i] + 3) % 4;
        if (actions[i] == RIGHT) heading[i] = (heading[i] + 1) % 4;
        if (moving[i]) {
            pos[i] = destination[i];
            any_moved = true;
        } else if (actions[i] == FORWARD) ++failed_forwards;
    }
    if (any_moved) update_links();
    done = t == horizon || delivered_count == target_count;
    for (int i = 0; i < n; ++i) {
        sense(i);
        const double after = done ? 0. : potential(i);
        reward.shaping[i] = gamma * after - phi[i];
        phi[i] = after;
    }
    coverage_sum += delivered_count;
}

std::array<double, 13> Sim::metrics() const {
    int all_seen = 0, multiply_seen = 0;
    for (int w = 0; w < words; ++w) {
        std::uint64_t observed = 0, overlapping = 0;
        for (int i = 0; i < n; ++i) {
            overlapping |= observed & seen[i][w];
            observed |= seen[i][w];
        }
        all_seen += count(observed & target[w]);
        multiply_seen += count(overlapping & target[w]);
    }
    const bool complete = target_count == delivered_count;
    const double padded_area = coverage_sum + (complete ? double(horizon - t) * target_count : 0.);
    return {fraction(padded_area, double(horizon) * target_count),
            fraction(delivered_count, target_count), double(complete), double(t),
            fraction(poi_arrival_sum + double(horizon) * (poi_count - delivered_poi_count), poi_count),
            fraction(multiply_seen, all_seen), fraction(useful_sends, sends), fraction(all_seen, target_count),
            double(relay_cells), double(sends), double(failed_forwards), double(forwards),
            fraction(delivered_poi_count, poi_count)};
}

}  // namespace lunar
