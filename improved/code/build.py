"""From the GitHub and Revelio records, as the paper describes them, to the firm-quarter panel.

Steps follow Appendix Table A.3 (sample) and sections 3, 4.2 (variables). Every open choice is read from config.json.
"""
import os
import sys

import numpy as np
import pandas as pd


def month_index(s):
    """'YYYY-MM' -> integer months since year 0 (NaN for blank)."""
    s = pd.Series(s, dtype="object")
    out = pd.Series(np.nan, index=s.index)
    ok = s.notna() & (s.astype(str).str.len() >= 7)
    y = s[ok].astype(str).str.slice(0, 4).astype(int)
    m = s[ok].astype(str).str.slice(5, 7).astype(int)
    out[ok] = y * 12 + (m - 1)
    return out


def quarter_of(m):
    """Calendar quarter index of a month index (months 0-2 of a year are its first quarter)."""
    return np.floor_divide(np.asarray(m, dtype=np.int64), 3)


def _mi(text):
    return int(month_index([text]).iloc[0])


def read_inputs(folder, cfg):
    f = cfg["files"]
    need = ["licences", "crm", "match", "company", "workforce", "role_map"]
    for k in need:
        p = os.path.join(folder, f[k])
        if not os.path.exists(p):
            sys.exit(f"Missing input: {p} ({k}). See inputs/README.txt for what each file holds.")
    d = {k: pd.read_csv(os.path.join(folder, f[k]), dtype={"rcid": "Int64"}) for k in need}
    kw = os.path.join(folder, f["public_keywords"])
    d["public_keywords"] = ([w.strip().lower() for w in open(kw) if w.strip()] if os.path.exists(kw) else [])
    md = os.path.join(folder, f["manual_drops"])
    d["manual_drops"] = set(pd.read_csv(md)["rcid"].astype(int)) if os.path.exists(md) else set()
    return d


def build(folder, cfg):
    d = read_inputs(folder, cfg)
    active_m, launch_m = _mi(cfg["active_month"]), _mi(cfg["launch_month"])
    pre0, pre1 = _mi(cfg["prelaunch_first"]), _mi(cfg["prelaunch_last"])
    p0, p1 = _mi(cfg["panel_first"]), _mi(cfg["panel_last"])
    steps = []  # (step name, units left)

    # 1. Active GitHub customers in the active month, with a post-launch review in the December 2022 CRM snapshot.
    lic = d["licences"].copy()
    lic["m"] = month_index(lic["month"]).astype(int)
    act = lic[(lic["m"] == active_m) & (lic["ghe_licenses"] > 0)][["account_id", "ghe_licenses"]]
    crm = d["crm"].copy()
    crm["review_m"] = month_index(crm["next_review_month"])
    acc = act.merge(crm[["account_id", "review_m"]], on="account_id", how="left")
    acc = acc[acc["review_m"].notna() & (acc["review_m"] >= launch_m)].copy()
    steps.append(("initial sample (accounts)", len(acc)))

    # Adoption month of each account: first month with Copilot licences > 0 (absorbing).
    first = lic[lic["copilot_licenses"] > 0].groupby("account_id")["m"].min().rename("adopt_m")
    acc = acc.merge(first, on="account_id", how="left")

    # 2. Match to Revelio: algorithmic matches, and agent matches of the kept confidence.
    mt = d["match"].copy()
    keep_conf = set(cfg["agent_confidence_kept"])
    ok = mt["rcid"].notna() & ((mt["match_method"] == "algorithmic") | mt["confidence"].isin(keep_conf))
    acc = acc.merge(mt.loc[ok, ["account_id", "rcid"]], on="account_id", how="inner")
    acc["rcid"] = acc["rcid"].astype(int)

    # Consolidate accounts that match the same firm (B.4): licences summed, earliest review and adoption.
    rule = cfg["duplicate_review_rule"]
    agg_rev = "min" if rule == "earliest" else "max"
    firms = acc.groupby("rcid").agg(ghe_licenses=("ghe_licenses", "sum"), review_m=("review_m", agg_rev),
                                     adopt_m=("adopt_m", "min"), n_accounts=("account_id", "size")).reset_index()
    steps.append(("matched to Revelio (firms)", len(firms)))

    # 3. Match quality filters (B.5), on pre-launch Revelio data.
    rm = d["role_map"].copy()
    wf = d["workforce"].copy()
    wf["m"] = month_index(wf["month"]).astype(int)
    wf = wf.merge(rm[["role_k150", "technical_role"]], on="role_k150", how="left")
    pre = wf[(wf["m"] >= pre0) & (wf["m"] <= pre1)]
    n_pre = pre1 - pre0 + 1
    tot = pre.groupby("rcid")["count"].sum().rename("pre_total_sum")
    swe = pre[pre["technical_role"] == cfg["swe_role"]].groupby("rcid")["count"].sum().rename("pre_swe_sum")
    firms = firms.merge(tot, on="rcid", how="left").merge(swe, on="rcid", how="left")
    firms[["pre_total_sum", "pre_swe_sum"]] = firms[["pre_total_sum", "pre_swe_sum"]].fillna(0.0)
    firms["pre_total_mean"] = firms["pre_total_sum"] / n_pre
    fa = (firms["pre_total_sum"] > 0) & (firms["pre_swe_sum"] > 0)
    fb = firms["pre_total_mean"] >= firms["ghe_licenses"]
    firms = firms[fa & fb].copy()
    steps.append(("match quality filter", len(firms)))

    # 4. Private firms (B.7 note 15) and 5. headquarters region (note 16).
    co = d["company"].copy()
    firms = firms.merge(co[["rcid", "company_name", "naics2", "hq_region"]], on="rcid", how="left")
    name = firms["company_name"].fillna("").str.lower()
    is_pub = firms["naics2"].isin(cfg["public_naics2"]) | firms["rcid"].isin(d["manual_drops"])
    for w in d["public_keywords"]:
        is_pub = is_pub | name.str.contains(w, regex=False)
    firms = firms[~is_pub].copy()
    steps.append(("private firms", len(firms)))
    firms = firms[firms["hq_region"].isin(cfg["regions_kept"])].copy()
    steps.append(("headquarters in the Americas or Europe", len(firms)))
    firms = firms.sort_values("rcid").reset_index(drop=True)

    # 6. Balanced monthly panel of technical hires (and separations), then calendar quarters.
    tech = wf[wf["technical_role"].notna() & wf["technical_role"].isin(cfg["technical_roles"])]
    tech = tech[tech["rcid"].isin(firms["rcid"]) & (tech["m"] >= p0) & (tech["m"] <= p1)]
    fm = tech.groupby(["rcid", "m"])[["inflow", "outflow"]].sum()
    months = np.arange(p0, p1 + 1)
    idx = pd.MultiIndex.from_product([firms["rcid"].values, months], names=["rcid", "m"])
    mp = fm.reindex(idx, fill_value=0.0).reset_index()
    mp = mp.merge(firms[["rcid", "review_m", "adopt_m"]], on="rcid", how="left")
    mp["D"] = (mp["adopt_m"].notna() & (mp["m"] >= mp["adopt_m"])).astype(int)
    mp["q"] = quarter_of(mp["m"])

    qp = mp.groupby(["rcid", "q"]).agg(hires=("inflow", "sum"), separations=("outflow", "sum"),
                                       D=("D", "last"), review_m=("review_m", "first")).reset_index()
    qp["review_q"] = quarter_of(qp["review_m"].astype(np.int64))
    qp["l"] = qp["q"] - qp["review_q"]
    qp["late"] = qp["review_m"] > _mi(cfg["last_treated_after"])
    return firms, qp, steps


def to_matrices(qp, outcome):
    """Firm x quarter matrices for the estimator. Returns dict of arrays and the quarter labels."""
    qs = np.sort(qp["q"].unique())
    fs = np.sort(qp["rcid"].unique())
    fi = np.searchsorted(fs, qp["rcid"].values)
    ti = np.searchsorted(qs, qp["q"].values)
    F, T = len(fs), len(qs)

    def mat(col, fill):
        a = np.full((F, T), fill, dtype=float)
        a[fi, ti] = qp[col].values
        return a

    flow = mat(outcome, np.nan)
    D = mat("D", np.nan)
    L = mat("l", np.nan)
    late = mat("late", np.nan).astype(bool)
    # Last-treated cohort: only quarters before its review enter (section 4.2).
    in_sample = ~(late & (L >= 0))
    treated = (L >= 0) & ~late
    with np.errstate(divide="ignore", invalid="ignore"):
        logy = np.where(flow > 0, np.log(flow), np.nan)
    return {"logy": logy, "D": D, "L": L, "in_sample": in_sample, "treated": treated,
            "firms": fs, "quarters": qs}
