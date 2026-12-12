"""Run one held-out map with a checkpoint, frontier policy and random policy."""
import argparse
import json
from pathlib import Path

from .evaluate import evaluate
from .study import SCALES, selected_frontier_q


def demo(scale, map_id, checkpoint=None, replay=None):
    project = Path(__file__).resolve().parents[1]
    _, _, split, horizon, _, _ = SCALES[scale]
    checkpoint = (Path(checkpoint) if checkpoint is not None else
                  project / "results" / "runs" / scale / "full" / "11" / "best.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint unavailable at {checkpoint}")
    config_file = checkpoint.parent / "run.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))["config"] if config_file.exists() else {}
    opts = dict(n=config.get("team_size", 3), radio_range=config.get("radio_range", 0),
                peer=not config.get("peer_off", False), auto_send=config.get("auto_send", False),
                only=[map_id], horizon=horizon, audit=True)
    pool = project / "data" / (split + ".npz")
    q = selected_frontier_q(scale, project / "results" / "frontier_validation.csv")
    results = {}
    for controller in ("learned", "frontier", "random"):
        rows = evaluate(pool, checkpoint if controller == "learned" else None,
                        controller=controller, q=q, trace_path=replay if controller == "learned" else None,
                        **opts)
        results[controller] = rows[0]

    print(f"Held-out {scale} map {map_id} | {opts['n']} rovers | {horizon} joint steps")
    print(f"Map SHA-256 {results['learned']['map_hash']}")
    print(f"Checkpoint {checkpoint}")
    print(f"Frontier report threshold {q} cells | action-stream seed 81041")
    print()
    print(f"{'Policy':<12}{'Mean coverage':>15}{'Final coverage':>16}{'Completed':>12}"
          f"{'Steps':>8}{'POIs delivered':>17}{'Relay cells':>13}")
    for controller, row in results.items():
        print(f"{controller:<12}{row['coverage_auc']:>14.1%} {row['coverage']:>15.1%} "
              f"{('yes' if row['complete'] else 'no'):>11}{int(row['steps']):>8}"
              f"{row['poi_coverage']:>17.1%}{int(row['relay_cells']):>13}")
    print()
    print("Mean coverage averages the delivered map fraction over the full time limit.")
    print("Relay cells count first deliveries for which every uploader learned the cell from a teammate.")
    if replay:
        print(f"Learned episode replay {Path(replay).resolve()}")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", choices=["base", "large"], default="base",
                   help="base is 16x16 and large is 64x64")
    p.add_argument("--map", type=int, default=0, dest="map_id", help="zero-based held-out map ID")
    p.add_argument("--checkpoint", type=Path, help="defaults to full MAPPO, training seed 11")
    p.add_argument("--replay", type=Path, help="optional JSON replay of learned actions and deliveries")
    args = p.parse_args()
    try:
        demo(**vars(args))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
