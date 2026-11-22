"""Race eligible teams on development terrains and lock the release and its controls."""
import argparse
import numpy as np

from .ship_mission import ROOT, read, save
from .ship_tournament import (BASE_RADIOS, OLD, decisions, fit, grids, outcomes, race,
                              sites, split_arm)

RADIOS = BASE_RADIOS + ["overlap-selected", "overlap-hand", "sweep-radio", "sweep-radio-hand"]
HAND_RADIOS = ["hand", "h063", "overlap-hand", "sweep-radio-hand"]
LEARNED_RADIOS = ["transfer", "fork", "residual", "overlap-selected", "sweep-radio"]
STRIP = ["strip-selected", "strip-second", "strip-third"]
VIEW = ["view-learned", "view-hand", "view-view", "view-balanced_5_96", "view-near_contact_5_160"]
PLANNERS = ["planner-outcome_tuned","planner-structured","planner-fixed_sweep","planner-sweep",
            "planner-sector","planner-closest","roles-learned","roles-hand"]


def arms(motors, radios):
    return [f"{m}+{r}" for m in motors for r in radios]


def substitute(spec, motor=None, radio=None):
    options = []
    for arm in spec["arms"]:
        m, r = split_arm(arm)
        options.append(f"{motor or m}+{radio or r}")
    if len(set(options)) == 1:
        return dict(kind="fixed",arms=[options[0]])
    return dict(spec,arms=options)


def best_radio(spec, radios):
    coordinates = sites(grids("development"))
    def score(candidate):
        chosen = decisions(candidate, coordinates)
        return np.mean([outcomes(arm,"development")[i,0] for i,arm in enumerate(chosen)])
    return max((substitute(spec,radio=r) for r in radios),key=score)


def choose():
    previous = fit("historical",arms(OLD,BASE_RADIOS))
    release = fit("release",arms(OLD,BASE_RADIOS)+arms(STRIP+VIEW+PLANNERS,RADIOS))
    fixed = fit("geographic_hand",arms(["planner-structured","planner-fixed_sweep","planner-sweep",
                                         "planner-sector","planner-closest","view-hand"]+STRIP,HAND_RADIOS))
    shipped_hand_radio = best_radio(release,HAND_RADIOS)
    shipped_learned_radio = best_radio(release,LEARNED_RADIOS)
    roster = dict(release=release,historical=previous,
                  historical_terrain=read(ROOT/"selection/historical_terrain.json"),
                  historical_science=read(ROOT/"selection/historical_science.json"),
                  historical_cells=read(ROOT/"selection/historical_cells.json"),
                  historical_points=read(ROOT/"selection/historical_points.json"),
                  geographic_hand=fixed, matched_hand_radio=shipped_hand_radio,
                  matched_learned_radio=shipped_learned_radio,
                  transferred_one_bit=substitute(release,radio="transfer"))
    for name, motor in {"fixed_sweep":"planner-fixed_sweep","structured":"planner-structured",
                        "common_tuned":"planner-outcome_tuned","shuffled_training":"planner-sham",
                        "no_roles":"planner-no_roles","next_view":"view-learned",
                        "tuned_roles":"roles-learned","shuffled_roles":"roles-sham","hand_roles":"roles-hand"}.items():
        roster[name]=substitute(release,motor=motor)
    if previous["kind"]=="fixed":
        roster["previous_motor"]=substitute(release,motor=split_arm(previous["arms"][0])[0])
    save(ROOT/"confirmation/roster.json",roster)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("race","select"))
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if args.stage=="race":
        race(arms(OLD,BASE_RADIOS)+arms(STRIP+VIEW+PLANNERS,RADIOS),args.workers)
    else:
        choose()
