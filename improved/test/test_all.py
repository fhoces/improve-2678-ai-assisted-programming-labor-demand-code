"""Tests of the chain on made-up files.

    python3 test/test_all.py [--code <code folder>] [--fake <folder for made-up files>] [--out <checks file>]

Exit status 1 when any check fails. Made-up files are generated once into --fake (kept between runs).
"""
import argparse
import importlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_fake  # noqa: E402

PLANTED_EFFECT = -0.20   # ours, set in make_fake; not a number of the paper
results = []


def check(name, ok, pair=""):
    results.append((bool(ok), name, pair))


def load_code(code_dir):
    sys.path.insert(0, code_dir)
    for m in ("build", "bjs"):
        if m in sys.modules:
            del sys.modules[m]
    build = importlib.import_module("build")
    bjs = importlib.import_module("bjs")
    cfg = json.load(open(os.path.join(code_dir, "config.json")))
    return build, bjs, cfg


def dummy_imputation(df, ycol, horizons):
    """Independent version: least squares with explicit firm and period dummies on untreated rows."""
    d = df[np.isfinite(df[ycol])]
    u = d[~d["treated"]]
    firms = sorted(u["firm"].unique())
    pers = sorted(u["per"].unique())
    X = np.zeros((len(u), len(firms) + len(pers) - 1))
    fi = {f: k for k, f in enumerate(firms)}
    pi = {p: k for k, p in enumerate(pers)}
    X[np.arange(len(u)), [fi[f] for f in u["firm"]]] = 1
    for r, p in enumerate(u["per"]):
        if pi[p] > 0:
            X[r, len(firms) + pi[p] - 1] = 1
    beta = np.linalg.lstsq(X, u[ycol].values, rcond=None)[0]
    a = dict(zip(firms, beta[:len(firms)]))
    lam = {p: (0.0 if pi[p] == 0 else beta[len(firms) + pi[p] - 1]) for p in pers}
    tr = d[d["treated"] & d["firm"].isin(a) & d["per"].isin(lam)]
    tau = tr[ycol].values - tr["firm"].map(a).values - tr["per"].map(lam).values
    return {h: float(tau[tr["l"].values == h].mean()) for h in horizons}


def t0_estimator(bjs):
    rng = np.random.default_rng(7)
    F, T = 60, 12
    R = rng.integers(4, 16, F)                        # some never treated inside the window
    L = np.arange(T)[None, :] - R[:, None]
    Y = rng.normal(0, 1, F)[:, None] + rng.normal(0, 1, T)[None, :] + 0.3 * (L >= 0) + rng.normal(0, 0.2, (F, T))
    Y[rng.random((F, T)) < 0.15] = np.nan            # zeros of a log outcome
    tr = L >= 0
    valid = np.ones((F, T), bool)
    est, n, _ = bjs.imputation(Y, valid, tr, L, [0, 1, 2, 3])
    df = pd.DataFrame({"firm": np.repeat(np.arange(F), T), "per": np.tile(np.arange(T), F), "y": Y.ravel(),
                       "treated": tr.ravel(), "l": L.ravel()})
    ref = dummy_imputation(df, "y", [0, 1, 2, 3])
    gap = max(abs(est[h] - ref[h]) for h in ref)
    check("T0 imputation estimator against dummy-variable least squares (largest gap < 1e-8)", gap < 1e-8, f"{gap:.2e}")


def t1_t2_build(build, cfg, fake):
    firms, qp, steps = build.build(fake, cfg)
    tf = pd.read_csv(os.path.join(fake, "truth", "truth_firms.csv"))
    tc = pd.read_csv(os.path.join(fake, "truth", "truth_counts.csv"))
    kept_t = set(tf.loc[tf["reason"] == "kept", "rcid"])
    kept_c = set(firms["rcid"])
    check("T1 firms kept: same set as the truth file", kept_t == kept_c,
          f"{len(kept_c)} vs {len(kept_t)}; {len(kept_c ^ kept_t)} differ")
    want = {"initial sample (accounts)": int(tc["n_initial_accounts"][0])}
    order = ["initial", "match", "quality", "private", "region"]
    names = ["matched to Revelio (firms)", "match quality filter", "private firms", "headquarters in the Americas or Europe"]
    for k, nm in enumerate(names):
        want[nm] = int((~tf["reason"].isin(order[:k + 2])).sum())
    got = dict(steps)
    for nm, w in want.items():
        check(f"T1 step count '{nm}'", got.get(nm) == w, f"{got.get(nm)} vs {w}")

    tp = pd.read_csv(os.path.join(fake, "truth", "truth_panel.csv"))
    m = qp.merge(tp, on=["rcid", "q"], how="outer", indicator=True)
    check("T2 same firm-quarter rows as the truth file", (m["_merge"] == "both").all() and len(qp) == len(tp),
          f"{len(qp)} vs {len(tp)}")
    b = m[m["_merge"] == "both"]
    gh = float(np.abs(b["hires"] - b["tech_hires"]).max()) if len(b) else math.inf
    gs = float(np.abs(b["separations"] - b["tech_separations"]).max()) if len(b) else math.inf
    check("T2 technical hires by firm-quarter (largest gap < 1e-6)", gh < 1e-6, f"{gh:.3g}")
    check("T2 technical separations by firm-quarter (largest gap < 1e-6)", gs < 1e-6, f"{gs:.3g}")
    check("T2 adoption D by firm-quarter (cells that differ)", (b["D_x"] == b["D_y"]).all(), f"{int((b['D_x'] != b['D_y']).sum())}")
    check("T2 event time by firm-quarter (cells that differ)", (b["l_x"] == b["l_y"]).all(), f"{int((b['l_x'] != b['l_y']).sum())}")
    return qp, tp


def t3_recovery(build, bjs, cfg, fake_low):
    firms, qp, _ = build.build(fake_low, cfg)
    for col, truth in (("hires", PLANTED_EFFECT), ("separations", 0.0)):
        mats = build.to_matrices(qp, col)
        rf, fs, _ = bjs.two_legs(mats, cfg["horizons"])
        for h in cfg["horizons"]:
            w = rf[h] / fs[h]
            check(f"T3 low-noise panel, {col}, Wald at +{h} within 0.05 of the planted {truth:+.2f}",
                  abs(w - truth) < 0.05, f"{w:.3f} vs {truth:.2f}")


def t4_bootstrap(bjs):
    rng = np.random.default_rng(11)
    F, T, c = 80, 14, -0.37
    R = rng.integers(5, 18, F)
    L = (np.arange(T)[None, :] - R[:, None]).astype(float)
    late = R > 12
    ad = np.where(rng.random(F) < 0.5, R + rng.integers(0, 3, F), np.where(rng.random(F) < 0.3, rng.integers(5, T, F), 99))
    D = (np.arange(T)[None, :] >= ad[:, None]).astype(float)
    Y = rng.normal(0, 1, F)[:, None] + rng.normal(0, 1, T)[None, :] + c * D
    ins = ~(late[:, None] & (L >= 0))
    mats = {"logy": Y, "D": D, "L": L, "in_sample": ins, "treated": (L >= 0) & ~late[:, None]}
    out = bjs.bootstrap(mats, [1, 2], 30, 3)
    gap = max(float(np.nanmax(np.abs(out[h][:, 2] - c))) for h in out)
    check("T4 bootstrap: both legs on the same draw (Y = FE + c*D gives c in every draw, gap < 1e-8)", gap < 1e-8, f"{gap:.2e}")


def t6_legs(build, bjs, cfg, tp):
    """Both legs from the code's matrices against the dummy-variable version built here from the truth panel."""
    sub = tp[tp["rcid"].isin(sorted(tp["rcid"].unique())[:220])].copy()
    rq = sub["q"] - sub["l"]
    sub["late"] = rq > (2023 * 12 + 11) // 3
    qp = sub.rename(columns={"tech_hires": "hires", "tech_separations": "separations"})
    mats = build.to_matrices(qp, "hires")
    rf, fs, _ = bjs.two_legs(mats, cfg["horizons"])
    df = sub[~(sub["late"] & (sub["l"] >= 0))].copy()
    df["firm"], df["per"] = df["rcid"], df["q"]
    df["treated"] = (df["l"] >= 0) & ~df["late"]
    df["logy"] = np.where(df["tech_hires"] > 0, np.log(df["tech_hires"].where(df["tech_hires"] > 0, 1.0)), np.nan)
    df["Df"] = df["D"].astype(float)
    ref_rf = dummy_imputation(df, "logy", cfg["horizons"])
    ref_fs = dummy_imputation(df, "Df", cfg["horizons"])
    g1 = max(abs(rf[h] - ref_rf[h]) for h in ref_rf)
    g2 = max(abs(fs[h] - ref_fs[h]) for h in ref_fs)
    nz = int((sub["tech_hires"] <= 0).sum())
    check(f"T6 reduced form (log hires, positive quarters) against dummy version, {nz} zero quarters (gap < 1e-8)", g1 < 1e-8, f"{g1:.2e}")
    check("T6 first stage (full panel) against dummy version (gap < 1e-8)", g2 < 1e-8, f"{g2:.2e}")


def t7_last_treated(build, cfg, fake):
    """Added at the second check (29 December 2026). Section 4.2: cohorts whose review is after 2023 are the
    comparison group. The flag is computed here from the review quarter (q - l), not from config.json."""
    _, qp, _ = build.build(fake, cfg)
    want = (qp["q"] - qp["l"]) > 2023 * 4 + 3
    bad = int((qp["late"].astype(bool) != want).sum())
    check("T7 last-treated cohort = reviews after December 2023 (firm-quarters that differ)", bad == 0, f"{bad}")


def _variant(fake, tmp, lic):
    """A copy of a made-up folder with another licence file; the other files are links."""
    os.makedirs(tmp, exist_ok=True)
    for f in os.listdir(fake):
        if f.endswith(".csv") and f != "github_licences.csv":
            os.symlink(os.path.join(os.path.abspath(fake), f), os.path.join(tmp, f))
    lic.to_csv(os.path.join(tmp, "github_licences.csv"), index=False)
    return tmp


def t8_t9_licences(build, cfg, fake):
    """Added at the second check (29 December 2026). Perturbed copies of the made-up licence file.
    T8: an account with licences in every month but September 2022 leaves the sample (sections 3.1, B.7).
    T9: licences of two accounts of one firm are summed in the licence filter (B.4, B.5): each account at 60 percent
    of the firm's pre-launch mean headcount drops the firm; each at 45 percent keeps it."""
    import tempfile
    lic = pd.read_csv(os.path.join(fake, "github_licences.csv"), dtype={"month": str})
    mt = pd.read_csv(os.path.join(fake, "github_revelio_match.csv"), dtype={"confidence": str})
    crm = pd.read_csv(os.path.join(fake, "github_crm_2022_12.csv"), dtype={"next_review_month": str})
    tf = pd.read_csv(os.path.join(fake, "truth", "truth_firms.csv"))
    kept = set(tf.loc[tf["reason"] == "kept", "rcid"])
    sep = lic[lic["month"] == "2022-09"].set_index("account_id")["ghe_licenses"]
    okm = mt["rcid"].notna() & ((mt["match_method"] == "algorithmic") | mt["confidence"].isin(["high", "medium"]))
    rev = crm.set_index("account_id")["next_review_month"]
    good = mt[okm & mt["account_id"].map(lambda a: sep.get(a, 0) > 0)
              & mt["account_id"].map(lambda a: isinstance(rev.get(a), str) and rev.get(a) >= "2023-01")]
    per = mt[mt["rcid"].notna()].groupby("rcid")["account_id"].apply(list)
    singles = [int(r) for r, a in per.items() if len(a) == 1 and int(r) in kept and a[0] in set(good["account_id"])]
    pairs = [int(r) for r, a in per.items() if len(a) == 2 and int(r) in kept and set(a) <= set(good["account_id"])]
    base = tempfile.mkdtemp(prefix="t8t9-")
    # T8
    r8 = singles[0]
    acc = per[r8][0]
    l8 = lic.copy()
    l8.loc[(l8["account_id"] == acc) & (l8["month"] == "2022-09"), "ghe_licenses"] = 0
    firms, _, steps = build.build(_variant(fake, os.path.join(base, "t8"), l8), cfg)
    check("T8 account inactive only in September 2022 leaves the sample", r8 not in set(firms["rcid"]),
          f"firm {r8} {'kept' if r8 in set(firms['rcid']) else 'dropped'}")
    # T9
    if not pairs:
        check("T9 duplicate accounts: a firm with two kept accounts exists in the made-up files", False, "none")
        return
    r9 = pairs[0]
    wf = pd.read_csv(os.path.join(fake, "revelio_workforce_role_k150.csv"), usecols=["rcid", "month", "count"],
                     dtype={"month": str})
    w = wf[(wf["rcid"] == r9) & (wf["month"] >= "2021-01") & (wf["month"] <= "2022-12")]
    H = w["count"].sum() / 24.0
    res = {}
    for share, tag in ((0.60, "hi"), (0.45, "lo")):
        l9 = lic.copy()
        sel = l9["account_id"].isin(per[r9]) & (l9["month"] == "2022-09")
        l9.loc[sel, "ghe_licenses"] = int(math.ceil(share * H)) if share > 0.5 else int(math.floor(share * H))
        firms, _, _ = build.build(_variant(fake, os.path.join(base, "t9" + tag), l9), cfg)
        res[tag] = r9 in set(firms["rcid"])
    check("T9 licences of two accounts summed in the licence filter (60% each: dropped; 45% each: kept)",
          (not res["hi"]) and res["lo"], f"firm {r9}: 60% {'kept' if res['hi'] else 'dropped'}, "
                                         f"45% {'kept' if res['lo'] else 'dropped'}")
    import shutil
    shutil.rmtree(base, ignore_errors=True)


def t5_printed():
    # Printed values of Appendix Table A.9, Panel A, quarter +4 (the only place printed targets live).
    rf, fs, wald, pct = -0.073, 0.215, -0.340, -29
    check("T5 printed arithmetic: -0.073 / 0.215 rounds to -0.340", round(rf / fs, 3) in (-0.340, -0.339) and
          abs(rf / fs - wald) / abs(wald) < 0.04, f"{rf / fs:.4f} vs {wald}")
    check("T5 printed arithmetic: exp(-0.340) - 1 rounds to -29 percent", round(100 * (math.exp(wald) - 1)) == pct,
          f"{100 * (math.exp(wald) - 1):.2f} vs {pct}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=os.path.join(HERE, "..", "code"))
    ap.add_argument("--fake", default=os.path.join(HERE, "..", "fake"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    f1, f2 = os.path.join(a.fake, "f1"), os.path.join(a.fake, "low")
    if not os.path.exists(os.path.join(f1, "truth", "truth_panel.csv")):
        make_fake.main(f1, accounts=900, seed=1)
    if not os.path.exists(os.path.join(f2, "truth", "truth_panel.csv")):
        make_fake.main(f2, accounts=1200, seed=2, low_noise=True)
    build, bjs, cfg = load_code(os.path.abspath(a.code))
    for fn, args in ((t0_estimator, (bjs,)), (t1_t2_build, (build, cfg, f1)), (t3_recovery, (build, bjs, cfg, f2)),
                     (t4_bootstrap, (bjs,)), (t7_last_treated, (build, cfg, f1)), (t8_t9_licences, (build, cfg, f1)),
                     (t5_printed, ())):
        try:
            r = fn(*args)
            if fn is t1_t2_build:
                t6_legs(build, bjs, cfg, r[1])
        except Exception as e:  # a crash is a failure, never a pass
            check(f"{fn.__name__} ran without error", False, repr(e)[:200])
    lines = [f"{'passed' if ok else 'FAILED'}\t{name}\t{pair}" for ok, name, pair in results]
    n_ok = sum(ok for ok, _, _ in results)
    lines.append(f"{n_ok} of {len(results)} checks passed.")
    txt = "\n".join(lines) + "\n"
    if a.out:
        open(a.out, "w").write(txt)
    print(txt)
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
