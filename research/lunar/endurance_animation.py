"""Reproduce the matched map-17 GIF from released policies, logs and the guided trace."""

import csv
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .endurance import DRAW, MAPS, OUT, checkpoint
from .env import BatchEnv, METRICS
from .evaluate import uniforms_for
from .learn import load_policy
from .maps import load_pool
from .replay_check import DIRECTIONS, clear_segment, verify


SEED, MAP_ID, LIMIT = 11, 17, 8192
FOLDER = Path("results/extension/figures")
NAME = "endurance_map17_lander_coverage"
TILE = {"undelivered": "#D6DFDE", "delivered": "#229487", "hazard": "#324650",
        "launch": "#A9BABD", "lander": "#F7C76D", "rover": "#F27348"}
PAPER, INK, SECONDARY = "#FAF9F5", "#18323D", "#47616A"


def archived_row(kind):
    path = OUT / "raw" / kind / str(SEED) / f"episodes_{LIMIT}.csv"
    with path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["map"]) == MAP_ID]
    if len(rows) != 1 or int(rows[0]["draw_seed"]) != DRAW:
        raise ValueError(f"Expected one matching fixed-draw archive record in {path}")
    if hashlib.sha256(checkpoint(kind, SEED).read_bytes()).hexdigest() != rows[0]["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint has changed for {kind}")
    return rows[0]


def primitive_trace(grid):
    """Native primitive-policy rerun at the original announced deadline and action draws."""
    actor = load_policy(checkpoint("full", SEED))
    draws = uniforms_for(DRAW, [MAP_ID], LIMIT, 3)
    frames = []
    with BatchEnv(1, team_size=3, horizon=LIMIT) as env:
        env.reset(grid[None])
        for t, u in enumerate(draws, 1):
            start = env.state()
            local, mask = env.local()
            actions = actor.act(local, mask, uniforms=u)
            reward, done = env.step(actions)
            metrics = env.metrics()
            frames.append(dict(t=t, pos=start["pos"][0].tolist(), heading=start["heading"][0].tolist(),
                               actions=actions[0].tolist(), coverage=float(metrics["coverage"][0]),
                               relay_cells=int(metrics["relay_cells"][0]), sends=int(metrics["sends"][0]),
                               team_reward=float(reward[0, 0, 0])))
            if done[0]:
                break
        end = env.state()
        return dict(terrain=grid.tolist(), horizon=LIMIT, frames=frames, end_pos=end["pos"][0].tolist(),
                    end_heading=end["heading"][0].tolist(), final_metrics={k:float(v[0]) for k,v in metrics.items()})


def check_archive(trace, kind, row):
    metrics = verify(trace)
    for key in METRICS:
        np.testing.assert_allclose(metrics[key], float(row[key]), atol=1.e-8, rtol=0)
    coverage = np.array([f["coverage"] for f in trace["frames"]])
    coverage = np.pad(coverage, (0, LIMIT - len(coverage)), mode="edge")
    path = OUT / "raw" / kind / str(SEED) / f"prefixes_{LIMIT}.csv"
    with path.open(newline="") as f:
        prefixes = [r for r in csv.DictReader(f) if int(r["map"]) == MAP_ID]
    if {int(r["tick"]) for r in prefixes} != {512,1024,2048,4096,8192}:
        raise ValueError("Incomplete archived prefixes")
    for r in prefixes:
        tick = int(r["tick"])
        np.testing.assert_allclose([coverage[tick-1], coverage[:tick].mean()],
                                   [float(r["coverage"]), float(r["coverage_auc"])], atol=1.e-10, rtol=0)
    return metrics


def received_cells(trace, times):
    """Reconstruct the spatial target-cell ledger from sensor cones and single-hop radio."""
    grid = np.array(trace["terrain"])
    side = len(grid)
    hazards = {(int(x), int(y)) for y,x in zip(*np.where(grid == 1))}
    lander = int(np.flatnonzero(grid.ravel() == 3)[0])
    frames = trace["frames"]
    starts = frames[0]["pos"]
    targets = set(np.flatnonzero((grid.ravel() != 1) & (grid.ravel() != 3)).tolist()) - set(starts)
    def xy(idx):
        return idx % side, idx // side

    @lru_cache(maxsize=None)
    def los(a, b):
        return clear_segment(xy(a), xy(b), hazards)

    @lru_cache(maxsize=None)
    def cone(idx, heading):
        px, py = xy(idx)
        dx, dy = DIRECTIONS[heading]
        bits = 0
        for f in range(5):
            for l in range(-f, f+1):
                x, y = px + f*dx - l*dy, py + f*dy + l*dx
                c = y*side + x
                if 0 <= x < side and 0 <= y < side and c in targets and los(idx, c):
                    bits |= 1 << c
        return bits

    known = [0]*len(starts)
    lander_bits = 0
    snapshots = {0: (lander_bits, starts, frames[0]["heading"])}
    for i, frame in enumerate(frames):
        pos, heading = frame["pos"], frame["heading"]
        for rover, (p, h) in enumerate(zip(pos, heading)):
            known[rover] |= cone(p, h)
        outgoing = known.copy()
        for sender, action in enumerate(frame["actions"]):
            if action != 3:
                continue
            if los(pos[sender], lander):
                lander_bits |= outgoing[sender]
            for receiver, p in enumerate(pos):
                if receiver != sender and los(pos[sender], p):
                    known[receiver] |= outgoing[sender]
        t = i + 1
        np.testing.assert_allclose(lander_bits.bit_count() / len(targets), frame["coverage"], atol=1.e-10, rtol=0)
        if t in times or t == len(frames):
            p = frames[t]["pos"] if t < len(frames) else trace["end_pos"]
            h = frames[t]["heading"] if t < len(frames) else trace["end_heading"]
            snapshots[t] = lander_bits, p, h
    if len(frames) < LIMIT:
        if lander_bits.bit_count() != len(targets):
            raise ValueError("A carried-forward mission must be complete")
        for time in times:
            if time > len(frames):
                snapshots[time] = snapshots[len(frames)]
    return snapshots, len(targets)


@lru_cache(maxsize=None)
def font(size, bold=False, mono=False):
    family = "DejaVu Sans Mono" if mono else "DejaVu Sans"
    prop = font_manager.FontProperties(family=family, weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def terrain_image(grid, starts, ledger):
    side = len(grid)
    palette = np.array([[int(TILE[k][j:j+2], 16) for j in (1,3,5)]
                        for k in ("undelivered", "delivered", "hazard", "launch")], dtype=np.uint8)
    data = np.frombuffer(ledger.to_bytes((grid.size + 7)//8, "little"), dtype=np.uint8)
    mask = np.unpackbits(data, bitorder="little", count=grid.size).reshape(grid.shape)
    mask[grid == 1] = 2
    mask.flat[starts] = 3
    return Image.fromarray(palette[mask]).resize((side*6, side*6), Image.Resampling.NEAREST)


def frame_image(grid, starts, lander, t, finish, target, states):
    image = Image.new("RGB", (900, 654), PAPER)
    d = ImageDraw.Draw(image)
    d.text((38,21), "What reached the lander?", font=font(31, True), fill=INK)
    d.text((39,68), "Endurance map 17   ·   64 × 64 cells   ·   Three rovers   ·   Training seed 11",
           font=font(14), fill=SECONDARY)
    d.text((862,23), "DEADLINE" if t == LIMIT else "MISSION TICK", anchor="ra", font=font(12, True), fill=SECONDARY)
    d.text((862,43), f"{t:,} / {LIMIT:,}", anchor="ra", font=font(21, True, True), fill=INK)
    d.line((38,98,862,98), fill="#CBD3D2", width=1)
    for x, name, (bits, pos, headings) in zip((38,478), ("Planner-guided MAPPO","Primitive MAPPO"), states):
        count = bits.bit_count()
        d.text((x,111), name, font=font(21, True), fill=INK)
        d.text((x,145), f"{count/target:.1%} delivered", font=font(17, True), fill="#08665E")
        d.text((x+384,148), f"{count:,} / {target:,} cells", anchor="ra", font=font(13, mono=True), fill=SECONDARY)
        y = 178
        image.paste(terrain_image(grid, starts, bits), (x,y))
        def center(c):
            return x+(c%64)*6+3, y+(c//64)*6+3
        lx, ly = center(lander)
        d.polygon([(lx,ly-6),(lx+6,ly),(lx,ly+6),(lx-6,ly)], fill=TILE["lander"], outline=INK, width=1)
        for p, heading in zip(pos, headings):
            cx, cy = center(p)
            dx, dy = DIRECTIONS[heading]
            tri = [(cx+5*dx,cy+5*dy),(cx-3*dx-4*dy,cy-3*dy+4*dx),(cx-3*dx+4*dy,cy-3*dy-4*dx)]
            d.polygon(tri, fill=TILE["rover"], outline=INK, width=1)
        text = ""
        if name == "Planner-guided MAPPO" and t >= finish:
            text = f"Complete at tick {finish:,}"
        if name == "Primitive MAPPO" and t == LIMIT:
            text = f"Timed out with {target-count:,} cells undelivered"
        if text:
            d.text((x,571), text, font=font(13, True), fill=INK)
    d.line((38,599,862,599),fill="#CBD3D2")
    legend = [("undelivered","Undelivered target"),("delivered","Delivered target"),("hazard","Hazard (reference)"),
              ("rover","Rover"),("lander","Lander")]
    x = 38
    for key, label in legend:
        cx, cy = x+7, 624
        if key == "rover":
            d.polygon([(cx,cy-7),(cx-6,cy+5),(cx+6,cy+5)],fill=TILE[key],outline=INK)
        elif key == "lander":
            d.polygon([(cx,cy-7),(cx+7,cy),(cx,cy+7),(cx-7,cy)],fill=TILE[key],outline=INK)
        else:
            d.rectangle((x,cy-6,x+13,cy+6), fill=TILE[key], outline="#74898F")
        d.text((x+21,614), label, font=font(14),fill=INK)
        x += 47 + int(d.textlength(label,font=font(14)))
    return image


def main():
    torch.set_num_threads(1)
    grid = load_pool(MAPS)[MAP_ID]
    rows = {kind: archived_row(kind) for kind in ("guided", "full")}
    terrain_hash = hashlib.sha256(grid).hexdigest()
    if any(r["map_hash"] != terrain_hash for r in rows.values()):
        raise ValueError("Selected map differs from the endurance archive")
    guided_file = OUT / "guided_median_success.json.gz"
    proof = json.loads((OUT / "guided_trace_verification.json").read_text())
    if proof["artifact_sha256"] != hashlib.sha256(guided_file.read_bytes()).hexdigest():
        raise ValueError("Guided trace differs from its verified archive")
    guided = json.loads(gzip.decompress(guided_file.read_bytes()))
    if (guided["map"], guided["draw_seed"], guided["horizon"]) != (MAP_ID, DRAW, LIMIT):
        raise ValueError("Guided episode identity mismatch")
    np.testing.assert_array_equal(guided["terrain"], grid)
    primitive = primitive_trace(grid)
    finish = len(guided["frames"])
    times = sorted({*range(0, finish, 16), finish, LIMIT})
    evidence = {}
    panels = []
    for kind, trace in (("guided", guided), ("full", primitive)):
        result = check_archive(trace, kind, rows[kind])
        states, targets = received_cells(trace, set(times))
        panels.append(states)
        evidence[kind] = dict(checkpoint=checkpoint(kind, SEED).as_posix(),
                              checkpoint_sha256=rows[kind]["checkpoint_sha256"], final_metrics=result,
                              delivered_targets_at_guided_finish=states[finish][0].bit_count(),
                              delivered_targets_at_deadline=states[LIMIT][0].bit_count())
    starts = guided["frames"][0]["pos"]
    lander = int(np.flatnonzero(grid.ravel() == 3)[0])
    images = [frame_image(grid, starts, lander, t, finish, targets, [p[t] for p in panels]) for t in times]
    # A common palette preserves marker and terrain colors across GIF frames.
    palette = images[-1].quantize(256, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    duration = [950 if t == 0 else 1400 if t == finish else 3200 if t == LIMIT else 110 for t in times]
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / f"{NAME}.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=duration, loop=0, disposal=1, optimize=False)
    with Image.open(path) as saved:
        if saved.n_frames != len(times) or saved.size != (900, 654):
            raise ValueError("GIF frame count or dimensions changed during encoding")
        for idx, ms in enumerate(duration):
            saved.seek(idx)
            if saved.info["duration"] != ms:
                raise ValueError(f"Timing mismatch in frame {idx}")
    data = dict(title="What reached the lander?", map=MAP_ID, scale="64x64", training_seed=SEED,
                action_draw_seed=DRAW, announced_horizon=LIMIT, map_sha256=terrain_hash, target_cells=targets,
                selection="Lower-median completed mission of planner-guided seed 11, ordered by finish tick then map ID.",
                verified="Independent action replay matched all archived terminal metrics; both 512/1024/2048/4096/8192 "
                         "coverage and area prefixes match, and target-cell ledger counts agree at every active tick.",
                frames=times, duration_ms=sum(duration), guided_terminal_state_carried_forward=True,
                gif_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **evidence)
    (FOLDER / f"{NAME}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(path, "verified", len(times), "frames,", targets, "target cells", flush=True)


if __name__ == "__main__":
    main()
