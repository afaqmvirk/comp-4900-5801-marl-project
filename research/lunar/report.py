"""Recreate tables and compile the written research report from audited outputs."""

import argparse
import csv
from pathlib import Path
import subprocess


REPORT = Path("report")
RESULT = Path("results")
NAMES = {"full":"Full MAPPO","shared":"Shared MAPPO","flat":"Flat MAPPO",
         "lander":"Lander-only MAPPO","frontier":"Frontier planner","random":"Masked random",
         "difference":"Difference only","shaping":"Shaping only","ippo":"IPPO",
         "recurrent":"Current view + GRU","auto":"Free auto-broadcast"}
METRICS = {"auc":"coverage_auc","rate":"complete","end":"coverage","age":"poi_time",
           "use":"useful_send_fraction","relay":"relay_cells"}


def load(path, keys):
    with path.open(newline="") as f:
        return {tuple(row[k] for k in keys): tuple(float(row[k]) for k in ("mean","low","high"))
                for row in csv.DictReader(f)}


def triplet(value, digits, factor=1):
    m,l,h = [v*factor for v in value]
    return f"{m:.{digits}f} [{l:.{digits}f}, {h:.{digits}f}]"


def signed(x):
    return f"{x:+.2f}".replace("-", "$-$")


def tails(x):
    return f"{signed(100*x[0])} [{signed(100*x[1])}, {signed(100*x[2])}]"


def write_inputs():
    summary = load(RESULT/"summary.csv",("scale","condition","method","metric"))
    contrasts = load(RESULT/"contrasts.csv",("scale","condition","comparison","metric"))
    def measure(s, m, k, cond="nominal"):
        return summary[(s,cond,m,METRICS.get(k,k))]
    def export(name, rows):
        (REPORT/f"{name}.tex").write_text("\n".join(" & ".join(row)+r" \\" for row in rows)+"\n",
                                         encoding="utf-8")
    rows = []
    for m in ("full","shared","flat","lander","frontier","random"):
        items = [NAMES[m]]
        for scale in ("base","large"):
            items.extend((f"{measure(scale,m,'auc')[0]:.3f}",
                          f"{100*measure(scale,m,'end')[0]:.1f}",
                          f"{100*measure(scale,m,'rate')[0]:.1f}"))
        rows.append(items)
    export("main-table",rows)
    rows = []
    for m in ("full","shared","difference","shaping","ippo","recurrent","auto","lander","flat","frontier","random"):
        rows.append([NAMES[m], triplet(measure("base",m,"auc"),3),
                     f"{100*measure('base',m,'rate')[0]:.1f}",
                     f"{measure('base',m,'steps')[0]:.1f}", f"{measure('base',m,'age')[0]:.1f}",
                     f"{100*measure('base',m,'use')[0]:.1f}", f"{measure('base',m,'relay')[0]:.1f}"])
    export("ablation-table",rows)
    labels = {"nominal":"Training setting","small":r"$12\times12$, 128 steps",
              "size24":r"$24\times24$, 128 steps","size64":r"$64\times64$, 512 steps",
              "sparse":"8\\% hazards","dense":"25\\% hazards","team2":"2 rovers","team4":"4 rovers",
              "team5":"5 rovers","blackout":"Hide received information",
              "no_peers":"Disable peer links","range6":"Six-cell radio range"}
    rows = []
    for c,label in labels.items():
        rows.append([label, f"{measure('base','full','auc',c)[0]:.3f}",
                     f"{measure('base','shared','auc',c)[0]:.3f}",
                     tails(contrasts["base",c,"full_minus_shared","coverage_auc"]),
                     f"{100*measure('base','full','rate',c)[0]:.1f}",
                     f"{measure('base','full','relay',c)[0]:.1f}"])
    export("transfer-table",rows)
    rows = []
    for scale, key, label in [("base","full_minus_shared","Full minus shared, base"),
                               ("large","full_minus_shared","Full minus shared, original scale"),
                               ("base","difference_main","Difference main effect"),
                               ("base","shaping_main","Shaping main effect"),
                               ("base","interaction","Difference--shaping interaction")]:
        rows.append([label,tails(contrasts[scale,"nominal",key,"coverage_auc"]),
                     tails(contrasts[scale,"nominal",key,"complete"])])
    export("effects-table",rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables-only",action="store_true")
    if p.parse_args().tables_only:
        write_inputs()
        return
    write_inputs()
    for _ in range(2):
        subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","lunar-mapping.tex"],
                       cwd=REPORT,check=True,stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
