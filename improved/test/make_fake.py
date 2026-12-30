"""Made-up GitHub and Revelio files shaped like the ones the paper describes, plus truth files for the tests.

    python3 test/make_fake.py <out folder> [--accounts 900] [--seed 1] [--low-noise] [--effect -0.20]

The inputs mean nothing about any real firm. The effect planted on technical hires after adoption is ours (default
-0.20 log points), never a number of the paper. Truth files (truth_*.csv) are computed from the generator's own
latent variables, not from the code under test, and go in a separate subfolder 'truth/'.
"""
import argparse
import os

import numpy as np
import pandas as pd

TECH = {
    "software engineer": ["Software Engineer", "Full Stack Developer", "Mobile Developer"],
    "data engineer": ["Data Engineer", "Data Platform Engineer"],
    "quality-assurance engineer": ["QA Engineer", "Test Automation Engineer"],
    "infrastructure engineer": ["Infrastructure Engineer", "DevOps Engineer"],
    "systems engineer": ["Systems Engineer"],
    "cybersecurity engineer": ["Security Engineer"],
    "design engineer": ["UX Engineer"],
    "application developer": ["Application Developer", "Salesforce Developer"],
}
ENG_NONTECH = ["Sales Engineer", "Mechanical Engineer", "Civil Engineer", "Electrical Engineer", "Process Engineer"]
OTHER = ["Accountant", "Sales Representative", "Customer Service", "Nurse", "Project Manager", "Data Scientist",
         "Marketing Specialist", "Human Resources", "Consultant", "Operations Manager"]
REGIONS_IN = {"Northern America": ["United States", "Canada"], "Western Europe": ["Germany", "France", "Netherlands",
              "Switzerland"], "Northern Europe": ["United Kingdom", "Sweden", "Ireland"], "Southern Europe": ["Italy",
              "Spain", "Portugal"], "Southern America": ["Brazil", "Argentina", "Chile"],
              "Central America and the Caribbean": ["Mexico", "Costa Rica"]}
REGIONS_OUT = {"Eastern Asia": ["Japan", "South Korea"], "Southern Asia": ["India"], "South-Eastern Asia": ["Singapore"],
               "Western Asia": ["Israel", "United Arab Emirates"], "Oceania": ["Australia"], "Eastern Europe": ["Poland"],
               "Northern Africa": ["Egypt"]}
N_LIC = 59    # 2021-01 .. 2025-11
N_REV = 54    # 2021-01 .. 2025-06
PRE = 24      # 2021-01 .. 2022-12


def mlabel(k):
    return f"{2021 + k // 12}-{k % 12 + 1:02d}"


def main(out, accounts=900, seed=1, low_noise=False, effect=-0.20):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(out, "truth"), exist_ok=True)
    clusters = [c for v in TECH.values() for c in v] + ENG_NONTECH + OTHER
    clusters += [f"Role cluster {k:03d}" for k in range(len(clusters) + 1, 151)]
    tech_set = {c for v in TECH.values() for c in v}
    swe_set = set(TECH["software engineer"])
    pd.DataFrame({"role_k150": clusters,
                  "technical_role": [next((r for r, v in TECH.items() if c in v), "") for c in clusters]}
                 ).to_csv(os.path.join(out, "role_k150_to_technical.csv"), index=False)

    # Calendar pattern of hiring: boom in 2021, fall through 2022, low after; small seasonality.
    t = np.arange(N_REV)
    rate = np.where(t < 12, 0.025 + 0.005 * t / 12, np.where(t < 24, 0.030 - 0.011 * (t - 12) / 12, 0.019))
    rate = rate * (1 + 0.08 * np.sin(2 * np.pi * t / 12))
    eps_sd, scale_mult = (0.02, 20.0) if low_noise else (0.15, 1.0)
    p_comp = 0.6 if low_noise else 0.4

    lic_rows, crm_rows, match_rows, comp_rows, wf_parts = [], [], [], [], []
    truth_firms, truth_panel = [], []
    acc_id = 100000
    rcid = 500000
    n_initial = 0
    for k in range(accounts):
        rcid += 7
        status = rng.choice(["ok", "inactive", "noreview", "unmatched", "lowconf"], p=[0.84, 0.05, 0.02, 0.05, 0.04])
        fstat = rng.choice(["ok", "zero_total", "zero_swe", "thin", "public", "region"],
                           p=[0.73, 0.01, 0.02, 0.04, 0.05, 0.15])
        dup = status == "ok" and rng.random() < 0.04
        region = rng.choice(list(REGIONS_OUT)) if fstat == "region" else rng.choice(list(REGIONS_IN), p=[.55, .13, .12, .08, .07, .05])
        country = rng.choice((REGIONS_OUT if fstat == "region" else REGIONS_IN)[region])
        naics = 92 if fstat == "public" else int(rng.choice([51, 52, 54, 33, 44, 62, 48, 21]))
        name = (f"Ministry of Services {k}" if fstat == "public" else f"Firm {k} {rng.choice(['Inc.', 'GmbH', 'S.A.', 'Ltd', 'LLC'])}")
        comp_rows.append((rcid, name, naics, region, country))

        # Review month (first post-launch scheduled review, as recorded in December 2022).
        u = rng.random()
        if u < 0.82:
            rv = 24 + int(rng.choice(12, p=np.r_[np.full(6, 0.11), np.full(6, 0.0567)] / np.r_[np.full(6, 0.11), np.full(6, 0.0567)].sum()))
        elif u < 0.94:
            rv = 36 + int(rng.integers(0, 18))
        else:
            rv = 54 + int(rng.integers(0, 18))
        # Adoption: always-takers, compliers (soon after the review), never-takers.
        typ = rng.choice(["always", "complier", "never"], p=[0.2, p_comp, 0.8 - p_comp])
        if typ == "always":
            ad = 24 + int(rng.integers(0, 30))
        elif typ == "complier":
            ad = rv + int(rng.geometric(0.35)) - 1
        else:
            ad = 10 ** 6
        ad = ad if ad < N_LIC else None

        # Workforce by cluster.
        s = float(np.exp(rng.normal(np.log(3.0), 1.1))) * scale_mult
        present = [c for v in TECH.values() for c in v if rng.random() < 0.6]   # list order: reproducible
        if fstat == "zero_swe":
            present = [c for c in present if c not in swe_set]
        elif "Software Engineer" not in present:
            present.append("Software Engineer")
        if fstat == "zero_swe" and not present:
            present = ["Data Engineer"]
        present += [c for c in ENG_NONTECH if rng.random() < 0.4]
        present += list(rng.choice(OTHER + clusters[30:], size=6, replace=False))
        start = 26 if fstat == "zero_total" else (int(rng.integers(0, 8)) if rng.random() < 0.1 else 0)
        firm_mult = float(np.exp(rng.normal(0, 0.3)))
        D = np.array([1 if (ad is not None and m >= ad) else 0 for m in range(N_REV)])
        epsq = rng.normal(0, eps_sd, N_REV // 3 + 1)[t // 3]   # firm-quarter shocks
        hires_tech = np.zeros(N_REV)
        seps_tech = np.zeros(N_REV)
        head_tech = 0.0
        head_tot = np.zeros(N_REV)
        for c in present:
            head = s * (rng.uniform(5, 40) if c in tech_set else rng.uniform(10, 80))
            adj = rng.uniform(1.0, 1.3)
            mu = head * rate * firm_mult * np.exp(epsq) * (np.exp(effect * D) if c in tech_set else 1.0)
            h = np.round(rng.poisson(mu) * adj, 3)
            o = np.round(rng.poisson(head * 0.02 * np.ones(N_REV)) * adj, 3)
            cnt = np.round(head * (1 + rng.normal(0, 0.01, N_REV)), 2)
            live = t >= start
            h, o, cnt = h * live, o * live, cnt * live
            if c in tech_set:
                hires_tech += h
                seps_tech += o
                head_tech += head
            head_tot += cnt
            sel = live
            wf_parts.append(pd.DataFrame({"rcid": rcid, "month": [mlabel(m) for m in t[sel]], "role_k150": c,
                                          "count": cnt[sel], "inflow": h[sel], "outflow": o[sel]}))
        pre_mean = head_tot[:PRE].sum() / PRE
        ghe = int(pre_mean * 1.5) + 5 if fstat == "thin" else max(1, int(0.9 * head_tech))
        if fstat != "thin":
            ghe = min(ghe, max(1, int(pre_mean)))

        # Accounts of this firm (one, or two for a parent and a subsidiary).
        accs = []
        if dup and ghe >= 5:   # second account has the earlier review and the earlier adoption
            ad2 = (ad - 2) if ad is not None and ad - 2 >= 24 else ad
            accs = [(acc_id + 1, int(ghe * 0.6), rv + 2, ad), (acc_id + 2, ghe - int(ghe * 0.6), rv, ad2)]
        else:
            accs = [(acc_id + 1, ghe, rv, ad)]
        acc_id += 3
        for (aid, g, r, a) in accs:
            first_lic = 26 if status == "inactive" else 0
            for m in range(first_lic, N_LIC):
                lic_rows.append((aid, mlabel(m), g, (int(max(1, 0.7 * g)) if (a is not None and m >= a) else 0)))
            crm_rows.append((aid, "" if status == "noreview" else mlabel(r)))
            if status == "unmatched":
                match_rows.append((aid, None, "", ""))
            elif status == "lowconf":
                match_rows.append((aid, rcid, "agent", rng.choice(["low", "no_match"])))
            else:
                meth = rng.choice(["algorithmic", "agent"], p=[0.67, 0.33])
                match_rows.append((aid, rcid, meth, "" if meth == "algorithmic" else rng.choice(["high", "medium"])))
        if status not in ("inactive", "noreview"):
            n_initial += len(accs)

        # Truth, from the latent status (order of Table A.3).
        if status in ("inactive", "noreview"):
            reason = "initial"
        elif status in ("unmatched", "lowconf"):
            reason = "match"
        elif fstat in ("zero_total", "zero_swe", "thin"):
            reason = "quality"
        elif fstat == "public":
            reason = "private"
        elif fstat == "region":
            reason = "region"
        else:
            reason = "kept"
        truth_firms.append((rcid, reason))
        if reason == "kept":
            rv_f = min(a[2] for a in accs)
            ad_f = min((a[3] for a in accs if a[3] is not None), default=None)
            Dm = np.array([1 if (ad_f is not None and m >= ad_f) else 0 for m in range(N_REV)])
            for qi in range(N_REV // 3):
                q = (2021 * 12) // 3 + qi
                truth_panel.append((rcid, q, hires_tech[3 * qi:3 * qi + 3].sum(), seps_tech[3 * qi:3 * qi + 3].sum(),
                                    int(Dm[3 * qi + 2]), q - ((2021 * 12 + rv_f) // 3)))

    pd.DataFrame(lic_rows, columns=["account_id", "month", "ghe_licenses", "copilot_licenses"]).to_csv(
        os.path.join(out, "github_licences.csv"), index=False)
    pd.DataFrame(crm_rows, columns=["account_id", "next_review_month"]).to_csv(
        os.path.join(out, "github_crm_2022_12.csv"), index=False)
    mt = pd.DataFrame(match_rows, columns=["account_id", "rcid", "match_method", "confidence"])
    mt["rcid"] = mt["rcid"].astype("Int64")
    mt.to_csv(os.path.join(out, "github_revelio_match.csv"), index=False)
    pd.DataFrame(comp_rows, columns=["rcid", "company_name", "naics2", "hq_region", "hq_country"]).to_csv(
        os.path.join(out, "revelio_company.csv"), index=False)
    wf = pd.concat(wf_parts, ignore_index=True).sort_values(["rcid", "month", "role_k150"])
    wf.to_csv(os.path.join(out, "revelio_workforce_role_k150.csv"), index=False)
    tf = pd.DataFrame(truth_firms, columns=["rcid", "reason"])
    tf.to_csv(os.path.join(out, "truth", "truth_firms.csv"), index=False)
    pd.DataFrame(truth_panel, columns=["rcid", "q", "tech_hires", "tech_separations", "D", "l"]).to_csv(
        os.path.join(out, "truth", "truth_panel.csv"), index=False)
    pd.DataFrame({"n_initial_accounts": [n_initial]}).to_csv(os.path.join(out, "truth", "truth_counts.csv"), index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--accounts", type=int, default=900)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--low-noise", action="store_true")
    ap.add_argument("--effect", type=float, default=-0.20)
    a = ap.parse_args()
    main(a.out, a.accounts, a.seed, a.low_noise, a.effect)
