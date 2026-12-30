"""Plant one error at a time in a copy of the code and confirm that test_all.py then fails.

    python3 test/planted.py [--out <file>] [--fake <folder>]

Each plant replaces one exact piece of text that must occur once; a plant that cannot be applied counts as a
failure of this harness, never as a pass.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")

PLANTS = [
    ("P1 firm-quarter misaligned (month-to-quarter index shifted by one month)", "build.py",
     "return np.floor_divide(np.asarray(m, dtype=np.int64), 3)",
     "return np.floor_divide(np.asarray(m, dtype=np.int64) + 1, 3)"),
    ("P2 non-technical clusters with 'Engineer' in the name counted as technical", "build.py",
     'tech = wf[wf["technical_role"].notna() & wf["technical_role"].isin(cfg["technical_roles"])]',
     'tech = wf[wf["technical_role"].isin(cfg["technical_roles"]) | wf["role_k150"].str.contains("Engineer")]'),
    ("P3 instrument dated a quarter late", "build.py",
     'qp["l"] = qp["q"] - qp["review_q"]', 'qp["l"] = qp["q"] - (qp["review_q"] + 1)'),
    ("P4 levels of hires in place of logs", "build.py",
     "logy = np.where(flow > 0, np.log(flow), np.nan)", "logy = np.where(flow > 0, flow, np.nan)"),
    ("P5 low-confidence agent matches kept", "build.py",
     'ok = mt["rcid"].notna() & ((mt["match_method"] == "algorithmic") | mt["confidence"].isin(keep_conf))',
     'ok = mt["rcid"].notna()'),
    ("P6 wrong region filter (Southern Europe left out)", "config.json",
     '"Northern Europe", "Western Europe", "Southern Europe"]', '"Northern Europe", "Western Europe"]'),
    ("P7 duplicate accounts not consolidated (first account's review and adoption kept)", "build.py",
     'review_m=("review_m", agg_rev),\n                                     adopt_m=("adopt_m", "min")',
     'review_m=("review_m", "first"),\n                                     adopt_m=("adopt_m", "first")'),
    ("P8 quarterly hires from the last month of the quarter only", "build.py",
     'hires=("inflow", "sum"), separations=("outflow", "sum")',
     'hires=("inflow", "last"), separations=("outflow", "last")'),
    ("P9 first stage on the positive-hires sample", "bjs.py",
     'fs, n_fs, d_fs = imputation(g(mats["D"]), ins, tr, L, horizons)',
     'fs, n_fs, d_fs = imputation(g(mats["D"]), ins & np.isfinite(g(mats["logy"])), tr, L, horizons)'),
    ("P10 post-review quarters of the last-treated cohort kept as untreated", "build.py",
     "in_sample = ~(late & (L >= 0))", "in_sample = np.ones(late.shape, bool)"),
    ("P11 the two legs of the bootstrap drawn independently", "bjs.py",
     "rf, fs, _ = two_legs(mats, horizons, rows)",
     "rf, _, _ = two_legs(mats, horizons, rows)\n        _, fs, _ = two_legs(mats, horizons, rng.integers(0, F, F))"),
    # Added at the second check (29 December 2026). P12, P16 and P17 passed the first 25 tests; T7, T8, T9 catch them.
    ("P12 last-treated cut-off half a year late (reviews of early 2024 treated, not comparison)", "config.json",
     '"last_treated_after": "2023-12"', '"last_treated_after": "2024-06"'),
    ("P13 licence filter on the mean over the whole panel, not the pre-launch months", "build.py",
     'pre = wf[(wf["m"] >= pre0) & (wf["m"] <= pre1)]\n    n_pre = pre1 - pre0 + 1',
     'pre = wf[(wf["m"] >= pre0) & (wf["m"] <= p1)]\n    n_pre = p1 - pre0 + 1'),
    ("P14 duplicate accounts: latest adoption month kept", "build.py",
     'adopt_m=("adopt_m", "min")', 'adopt_m=("adopt_m", "max")'),
    ("P15 licence filter on software-engineer headcount in place of total headcount", "build.py",
     'firms["pre_total_mean"] = firms["pre_total_sum"] / n_pre',
     'firms["pre_total_mean"] = firms["pre_swe_sum"] / n_pre'),
    ("P16 active filter on licences in any month of 2022, not September 2022", "build.py",
     'act = lic[(lic["m"] == active_m) & (lic["ghe_licenses"] > 0)][["account_id", "ghe_licenses"]]',
     'act = lic[(lic["m"] >= active_m - 8) & (lic["m"] <= active_m + 3) & (lic["ghe_licenses"] > 0)]'
     '.drop_duplicates("account_id")[["account_id", "ghe_licenses"]]'),
    ("P17 duplicate accounts: licences of the first account only, not summed", "build.py",
     'firms = acc.groupby("rcid").agg(ghe_licenses=("ghe_licenses", "sum")',
     'firms = acc.groupby("rcid").agg(ghe_licenses=("ghe_licenses", "first")'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--fake", default=os.path.join(HERE, "..", "fake"))
    a = ap.parse_args()
    lines, caught = [], 0
    for name, fname, old, new in PLANTS:
        tmp = tempfile.mkdtemp(prefix="plant2678-")
        code = os.path.join(tmp, "code")
        shutil.copytree(CODE, code, ignore=shutil.ignore_patterns("__pycache__"))
        p = os.path.join(code, fname)
        s = open(p).read()
        if s.count(old) != 1:
            lines.append(f"HARNESS FAILURE\t{name}\ttext found {s.count(old)} times")
            continue
        open(p, "w").write(s.replace(old, new))
        r = subprocess.run([sys.executable, os.path.join(HERE, "test_all.py"), "--code", code, "--fake", a.fake],
                           capture_output=True, text=True)
        failed = [ln.split("\t")[1] for ln in r.stdout.splitlines() if ln.startswith("FAILED")]
        if r.returncode != 0 and failed:
            caught += 1
            lines.append(f"passed\t{name}\tcaught by: " + "; ".join(failed))
        else:
            lines.append(f"NOT CAUGHT\t{name}\texit {r.returncode}")
        shutil.rmtree(tmp)
    lines.append(f"{caught} of {len(PLANTS)} planted errors caught.")
    txt = "\n".join(lines) + "\n"
    if a.out:
        open(a.out, "w").write(txt)
    print(txt)
    sys.exit(0 if caught == len(PLANTS) else 1)


if __name__ == "__main__":
    main()
