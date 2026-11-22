"""Verify a mission's raw action trace without the native simulator or a learner."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from math import isclose
from pathlib import Path


DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))


def clear_segment(a, b, hazards):
    """Intersect the closed line segment with closed hazard squares in integer arithmetic.

    A square intersects if its projections overlap the segment on x, y and the
    segment's perpendicular. This separates along polygon normals instead of
    walking grid crossings as the native simulator does.
    """
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    for y in range(min(ay, by), max(ay, by) + 1):
        for x in range(min(ax, bx), max(ax, bx) + 1):
            p = x, y
            if p in hazards and p != a and p != b:
                if 2 * abs(dx * (y - ay) - dy * (x - ax)) <= abs(dx) + abs(dy):
                    return False
    return True


def verify(trace):
    """Rebuild positions, knowledge, deliveries and mission statistics at every step."""
    grid = trace["terrain"]
    side = len(grid)
    if not side or any(len(row) != side for row in grid):
        raise ValueError("trace requires a square grid")
    board = {(x, y): value for y, row in enumerate(grid) for x, value in enumerate(row)}
    hazards = {p for p, tile in board.items() if tile == 1}
    pois = {p for p, tile in board.items() if tile == 2}
    lander, = [p for p, tile in board.items() if tile == 3]
    frames = trace["frames"]
    if not frames:
        raise ValueError("empty episode")
    horizon = trace["horizon"]
    n = len(frames[0]["actions"])
    if n not in (2, 3, 4, 5) or not 1 <= len(frames) <= horizon:
        raise ValueError("invalid team size or trace duration")
    start_offsets = ((0, -1), (0, 1), (1, 0), (-1, 0), (1, -1))
    positions = [(lander[0] + dx, lander[1] + dy) for dx, dy in start_offsets[:n]]
    headings = [0, 2, 1, 3, 1][:n]
    common = {lander, *positions}
    targets = board.keys() - hazards - common
    pois &= targets
    seen = [set() for _ in positions]
    known = [set(common) for _ in positions]
    delivered = set(common)
    number_sends = useful_sends = failed = attempts = relayed = poi_arrivals = 0
    coverage_sum = 0
    peer = trace.get("peer", True)
    automatic = trace.get("auto_send", False)
    radio_range = trace.get("radio_range", 0)

    @lru_cache(maxsize=None)
    def los(a, b):
        return clear_segment(a, b, hazards)

    def linked(a, b):
        dist_sq = (a[0] - b[0])**2 + (a[1] - b[1])**2
        return (not radio_range or dist_sq <= radio_range**2) and los(a, b)

    def sense():
        for i, ((x, y), heading) in enumerate(zip(positions, headings)):
            forward_x, forward_y = DIRECTIONS[heading]
            for f in range(5):
                for l in range(-f, f + 1):
                    cell = x + f*forward_x - l*forward_y, y + f*forward_y + l*forward_x
                    if cell in board and los((x, y), cell):
                        seen[i].add(cell)
            known[i].update(seen[i])

    def check(actual, expected, name, t):
        if isinstance(actual, float):
            equal = isclose(actual, expected, rel_tol=2e-6, abs_tol=1e-7)
        else:
            equal = actual == expected
        if not equal:
            raise ValueError(f"step {t} {name}: replay {actual}, recorded {expected}")

    def indices():
        return [y * side + x for x, y in positions]

    sense()
    for t, frame in enumerate(frames, 1):
        check(t, frame["t"], "clock", t)
        check(indices(), frame["pos"], "starting positions", t)
        check(headings, frame["heading"], "starting headings", t)
        actions = frame["actions"]
        if len(actions) != n or any(a not in (0, 1, 2, 3) for a in actions):
            raise ValueError(f"invalid joint action at step {t}")
        packets = [set() for _ in positions]
        upload = set()
        upload_seen_directly = set()
        for i, (p, a) in enumerate(zip(positions, actions)):
            if a != 3 and not automatic:
                continue
            useful = False
            number_sends += 1
            if linked(p, lander):
                useful = bool((known[i] - delivered) & targets)
                upload.update(known[i])
                upload_seen_directly.update(seen[i])
            for j, receiver in enumerate(positions):
                if peer and j != i and linked(p, receiver):
                    useful |= bool((known[i] - known[j]) & targets)
                    packets[j].update(known[i])
            useful_sends += useful
        for i, packet in enumerate(packets):
            known[i].update(packet)
        fresh = (upload - delivered) & targets
        delivered.update(upload)
        relayed += len(fresh - upload_seen_directly)
        fresh_pois = len(fresh & pois)
        poi_arrivals += fresh_pois * t
        reached = len(delivered & targets)
        complete = reached == len(targets)
        coverage = reached / len(targets)
        coverage_sum += coverage
        reward = (1 + .05 * (1 - t / horizon)) * len(fresh) + 5 * fresh_pois
        if complete:
            reward += .1 * len(targets)
        check(coverage, frame["coverage"], "delivered coverage", t)
        check(relayed, frame["relay_cells"], "relay-only deliveries", t)
        check(number_sends, frame["sends"], "broadcast attempts", t)
        check(reward, frame["team_reward"], "shared reward", t)

        destinations = []
        for (x, y), h, a in zip(positions, headings, actions):
            dx, dy = DIRECTIONS[h]
            dest = x + dx, y + dy
            legal = a == 2 and dest in board and dest not in hazards and dest not in positions and dest != lander
            destinations.append(dest if legal else None)
        reservations = Counter(destinations)
        for i, (a, dest) in enumerate(zip(actions, destinations)):
            if a == 2:
                attempts += 1
                if dest is None or reservations[dest] != 1:
                    failed += 1
                else:
                    positions[i] = dest
            elif a in (0, 1):
                headings[i] = (headings[i] + 2*a - 1) % 4
        sense()
        if complete and t != len(frames):
            raise ValueError("trace contains actions after mission completion")
    if not complete and t != horizon:
        raise ValueError("trace ends before the episode limit without completion")
    check(indices(), trace["end_pos"], "final positions", t)
    if "end_heading" in trace:
        check(headings, trace["end_heading"], "final headings", t)
    frequencies = Counter(p for view in seen for p in view & targets)
    delivered_pois = len(pois & delivered)
    result = {
        "coverage_auc": (coverage_sum + (horizon - t)*int(complete)) / horizon,
        "coverage": coverage, "complete": int(complete), "steps": t,
        "poi_time": (poi_arrivals + horizon*(len(pois) - delivered_pois)) / len(pois) if pois else 0.,
        "overlap": sum(c >= 2 for c in frequencies.values()) / len(frequencies) if frequencies else 0.,
        "useful_send_fraction": useful_sends / number_sends if number_sends else 0.,
        "seen": len(frequencies) / len(targets), "relay_cells": relayed, "sends": number_sends,
        "failed_forward": failed, "attempted_forward": attempts,
        "poi_coverage": delivered_pois / len(pois) if pois else 0.,
    }
    for name, expected in trace.get("final_metrics", {}).items():
        check(result[name], expected, name, t)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.traces:
        result = verify(json.loads(path.read_text(encoding="utf-8")))
        print(json.dumps({"trace": str(path), "verified": True, **result}))


if __name__ == "__main__":
    main()
