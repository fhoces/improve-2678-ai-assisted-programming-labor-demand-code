"""Imputation estimator of Borusyak, Jaravel and Spiess (2024) on a firm x period matrix, the Wald ratio of
equation (5), and the firm-block bootstrap of section 4.2.

Firm and period effects are fitted on untreated observations only, by solving the normal equations exactly
(periods are few: the firm effects are eliminated and a small period system is solved).
"""
import numpy as np


def fit_fe(Y, U):
    """Two-way fixed effects of Y on the cells where U is True. Returns (alpha, lam); NaN where not identified."""
    W = U.astype(float)
    Ys = np.where(U, Y, 0.0)
    n_i = W.sum(1)
    n_t = W.sum(0)
    fi = n_i > 0
    ti = n_t > 0
    Wf, Yf = W[fi][:, ti], Ys[fi][:, ti]
    inv = 1.0 / n_i[fi]
    M = np.diag(n_t[ti]) - (Wf * inv[:, None]).T @ Wf
    b = Yf.sum(0) - (Wf * (Yf.sum(1) * inv)[:, None]).sum(0)
    lam_t = np.linalg.lstsq(M, b, rcond=None)[0]
    lam = np.full(Y.shape[1], np.nan)
    lam[ti] = lam_t
    alpha = np.full(Y.shape[0], np.nan)
    alpha[fi] = (Yf.sum(1) - Wf @ lam_t) * inv
    return alpha, lam


def imputation(Y, valid, treated, L, horizons):
    """Effect at each horizon: mean over imputable treated cells of Y - alpha_i - lam_t (unweighted)."""
    U = valid & ~treated & np.isfinite(Y)
    alpha, lam = fit_fe(Y, U)
    tau = Y - alpha[:, None] - lam[None, :]
    Tm = valid & treated & np.isfinite(Y)
    ok = Tm & np.isfinite(tau)
    est, n = {}, {}
    for h in horizons:
        sel = ok & (L == h)
        n[h] = int(sel.sum())
        est[h] = float(tau[sel].mean()) if n[h] else np.nan
    dropped = int((Tm & ~np.isfinite(tau)).sum())
    return est, n, dropped


def two_legs(mats, horizons, rows=None):
    """Reduced form (log flow, positive quarters only) and first stage (adoption, full panel), same firms."""
    g = (lambda a: a) if rows is None else (lambda a: a[rows])
    L, tr, ins = g(mats["L"]), g(mats["treated"]), g(mats["in_sample"])
    rf, n_rf, d_rf = imputation(g(mats["logy"]), ins, tr, L, horizons)
    fs, n_fs, d_fs = imputation(g(mats["D"]), ins, tr, L, horizons)
    return rf, fs, {"n_rf": n_rf, "n_fs": n_fs, "dropped_rf": d_rf, "dropped_fs": d_fs}


def bootstrap(mats, horizons, draws, seed):
    """Firm-block bootstrap: each draw resamples firms with replacement; both legs and their ratio on it."""
    rng = np.random.default_rng(seed)
    F = mats["L"].shape[0]
    out = {h: np.full((draws, 3), np.nan) for h in horizons}
    for b in range(draws):
        rows = rng.integers(0, F, F)
        rf, fs, _ = two_legs(mats, horizons, rows)
        for h in horizons:
            out[h][b] = (rf[h], fs[h], rf[h] / fs[h] if fs[h] else np.nan)
    return out
