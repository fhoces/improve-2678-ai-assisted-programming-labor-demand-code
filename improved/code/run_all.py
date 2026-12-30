"""One command for the whole chain:

    python3 code/run_all.py <inputs folder> [--out <folder>] [--draws 1000]

Reads the private GitHub and Revelio files described in inputs/README.txt, builds the firm-quarter panel, and
estimates Appendix Table A.9 (Panel A technical hires, Panel B technical separations): reduced form, first stage,
Wald ratio and its firm-block bootstrap interval, at quarters +1 to +4 after the scheduled contract review.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
import build  # noqa: E402
import bjs  # noqa: E402


def load_cfg(path=None):
    with open(path or os.path.join(HERE, "config.json")) as f:
        return json.load(f)


def estimate(qp, cfg, outcome, draws):
    H = cfg["horizons"]
    mats = build.to_matrices(qp, outcome)
    rf, fs, info = bjs.two_legs(mats, H)
    bs = bjs.bootstrap(mats, H, draws, cfg["seed"]) if draws else None
    rows = []
    for h in H:
        r = {"l": h, "rf": rf[h], "fs": fs[h], "wald": rf[h] / fs[h] if fs[h] else np.nan,
             "n_rf": info["n_rf"][h], "n_fs": info["n_fs"][h]}
        if bs is not None:
            a = bs[h]
            r["rf_se"] = float(np.nanstd(a[:, 0], ddof=1))
            r["fs_se"] = float(np.nanstd(a[:, 1], ddof=1))
            r["lo"], r["hi"] = (float(x) for x in np.nanpercentile(a[:, 2], [2.5, 97.5]))
        rows.append(r)
    return rows, info, mats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    draws = cfg["bootstrap_draws"] if a.draws is None else a.draws
    os.makedirs(a.out, exist_ok=True)

    firms, qp, steps = build.build(a.inputs, cfg)
    lines = ["Made-up or real? This file reports whatever inputs were given. On made-up files it means nothing.",
             f"Inputs: {os.path.basename(os.path.abspath(a.inputs))}", "", "Sample construction (Table A.3 steps)"]
    lines += [f"  {s}: {n:,}" for s, n in steps]
    lines.append(f"  firm-quarters in the panel: {len(qp):,}")
    for name, col in [("Panel A. Technical hires", "hires"), ("Panel B. Technical separations", "separations")]:
        rows, info, mats = estimate(qp, cfg, col, draws)
        lines += ["", name, "  l   reduced form (se)    first stage (se)     Wald     95% interval      n_rf   n_fs"]
        for r in rows:
            se = (f"({r['rf_se']:.3f})", f"({r['fs_se']:.3f})", f"[{r['lo']:.3f}, {r['hi']:.3f}]") if draws else ("", "", "")
            lines.append(f"  +{r['l']}  {r['rf']:8.3f} {se[0]:9s}  {r['fs']:8.3f} {se[1]:9s}  {r['wald']:7.3f}  "
                         f"{se[2]:18s} {r['n_rf']:6d} {r['n_fs']:6d}")
        lines.append(f"  treated cells not imputable (dropped): reduced form {info['dropped_rf']}, first stage {info['dropped_fs']}")
        if col == "hires":
            r4 = rows[-1]
            lines.append(f"  quarter +4 as a percent change: {100 * (np.exp(r4['wald']) - 1):.1f}")
    lines.append(f"\nBootstrap draws: {draws}; seed {cfg['seed']}")
    txt = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "main.txt"), "w").write(txt)
    qp.to_csv(os.path.join(a.out, "panel_quarterly.csv"), index=False)
    firms.to_csv(os.path.join(a.out, "firms_kept.csv"), index=False)
    print(txt)


if __name__ == "__main__":
    main()
