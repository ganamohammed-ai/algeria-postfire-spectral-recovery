# -*- coding: utf-8 -*-
"""
22_Repeated_fire.py
Does recovery slow down after repeated fires?  (eastern Algeria, MODIS NDVI and NBR, MCD64A1 2001-2025)

Re-uses the machinery of 21_East_feasibility.py (must sit in the same folder).

Unit        : fire patch x fire order  (n = 1, 2, 3+ ; 8-neighbour connected burned cells of one year)
Eligible    : cell burned in year Y, natural cover, Y-3 >= 2003 and Y+3 <= 2025,
              no new fire in Y+1..Y+3 (so k = 1..3 is clean) and, for n >= 2, previous fire >= 5 years earlier
              (so the 3-year baseline is not contaminated by the previous recovery).
              This conditioning on "no refire within 3 years" is a selection that must be stated.
Controls    : natural cells never burned up to Y+3 (and not within 2 cells of a burn), matched on
              cover class x elevation tercile x baseline tercile (as in script 21).
Outcomes    : control-adjusted ratio to the pre-fire baseline, k = -3..5 (values after a later fire are masked),
              Kaplan-Meier recovery (two consecutive years >= 0.90), "legacy" = pre-fire level before the
              n-th fire relative to the pre-fire level before the first fire (both control-adjusted).
Covariates  : severity = 1 - NBR ratio at k = +1; years since previous fire.
Fire before 2001 is unknown: "n = 1" may hide an earlier fire (left censoring).

Usage: python 22_Repeated_fire.py [--wilayas A,B,...] [--selftest] [--list]
"""
import os, sys, math, glob, datetime, warnings, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("east21", os.path.join(HERE, "21_East_feasibility.py"))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

OUT_ROOT = r"C:\Users\User25\Desktop\VEGETATION est\Repeated_fire"
DEFAULT_WILAYAS = ["Skikda", "Jijel", "Annaba", "El Tarf", "Guelma", "Souk Ahras", "Bejaia"]
ALIASES = {"bejaia": ["Bejaia", "Bejaya", "Béjaïa", "Bejaia (Bougie)"],
           "el tarf": ["El Tarf", "El Taref", "ElTarf"],
           "souk ahras": ["Souk Ahras", "Souk-Ahras", "SoukAhras"],
           "guelma": ["Guelma"], "annaba": ["Annaba"]}
KS, PRE, THR = E.KS, E.PRE, E.THR
FIRE_YEARS, NDVI_YEARS = E.FIRE_YEARS, E.NDVI_YEARS
GAP_PREV_MIN = 5
CLEAN_AFTER = 3
NBOOT = 600
GROUPS = [("n=1", 1), ("n=2", 2), ("n=3+", 3)]


def log(*a):
    E.log(*a)


# ----------------------------------------------------------------------------
def strata_from(ctrl, base, cls, elev_t):
    okc = ctrl & ~np.isnan(base) & (base > 0.05)
    if okc.sum() < 100:
        return None
    q = np.quantile(base[okc], [1 / 3, 2 / 3])
    return cls * 9 + elev_t * 3 + np.digitize(np.nan_to_num(base, nan=0.0), q)


def rel_level(M, ctrl, strata, cells_idx):
    """cell mean level / control mean level of its stratum. M 2-D array; cells_idx (n,2)."""
    ok = ctrl & ~np.isnan(M) & (M > 0.05)
    sums = np.bincount(strata[ok], weights=M[ok], minlength=18)
    cnts = np.bincount(strata[ok], minlength=18)
    rc = np.where(cnts >= E.MIN_CTRL_PER_STRATUM, sums / np.maximum(cnts, 1), np.nan)
    return M[cells_idx[:, 0], cells_idx[:, 1]] / rc[strata[cells_idx[:, 0], cells_idx[:, 1]]]


def analyse_events(P, years, burn, natural, cls, elev):
    """Return rows: dict(year, n, label, ncells, a[9], gap_prev, legacy, elev)."""
    from scipy import ndimage
    h, w = natural.shape
    fy = [y for y in FIRE_YEARS]
    bstack = np.stack([burn[y] for y in fy])                  # (T,h,w)
    e = elev[natural & ~np.isnan(elev)]
    if e.size < 50:
        elev_t = np.zeros((h, w), int)
    else:
        eq = np.quantile(e, [1 / 3, 2 / 3])
        elev_t = np.digitize(np.nan_to_num(elev, nan=float(np.median(e))), eq)
    first = np.full((h, w), 0, int)
    for y in fy:
        first[(first == 0) & burn[y]] = y
    s33 = np.ones((3, 3), bool)
    rows = []
    count_before = np.zeros((h, w), int)
    last_fire = np.zeros((h, w), int)
    cum_any = np.zeros((h, w), bool)                           # burns up to Y+CLEAN_AFTER
    for y in fy:
        if y <= fy[0] + CLEAN_AFTER:
            pass
    for yi, Y in enumerate(fy):
        # update cumulative window to Y+3
        cum_any = np.zeros((h, w), bool)
        for y in fy:
            if y <= Y + CLEAN_AFTER:
                cum_any |= burn[y]
        b = burn[Y] & natural
        if Y - PRE >= years[0] and Y + CLEAN_AFTER <= years[-1] and b.any():
            future = np.zeros((h, w), bool)
            for g in range(1, CLEAN_AFTER + 1):
                if yi + g < len(fy):
                    future |= bstack[yi + g]
            gap_prev = np.where(last_fire > 0, Y - last_fire, 999)
            n_arr = count_before + 1
            elig = b & ~future & ((n_arr == 1) | (gap_prev >= GAP_PREV_MIN))
            if elig.sum() >= E.MIN_CELLS_PER_PATCH:
                near = E._dilate(cum_any, 2)
                ctrl = natural & ~near
                base = E.mean_of_years(P, years, Y - PRE, Y, PRE)
                strata = strata_from(ctrl, base, cls, elev_t)
                lab, _ = ndimage.label(burn[Y], structure=s33)
                if strata is not None:
                    for gname, gval in GROUPS:
                        cohort = elig & ((n_arr == gval) if gval < 3 else (n_arr >= 3))
                        if cohort.sum() < E.MIN_CELLS_PER_PATCH:
                            continue
                        coords, a = E.adj_ratios(P, years, Y, cohort, ctrl, base, cls, elev_t)
                        if coords is None:
                            continue
                        # mask years after a later fire
                        nxt = np.full(len(coords), 99)
                        for ci, (r, c) in enumerate(coords):
                            col = bstack[yi + 1:, r, c]
                            if col.any():
                                nxt[ci] = int(np.argmax(col)) + 1
                        for j, k in enumerate(KS):
                            if k > 0:
                                a[nxt < k, j] = np.nan
                        # legacy: level before this fire relative to level before the first fire
                        leg = np.full(len(coords), np.nan)
                        if gval >= 2:
                            rel_n = rel_level(base, ctrl, strata, coords)
                            fy1 = first[coords[:, 0], coords[:, 1]]
                            for Y1 in np.unique(fy1):
                                if Y1 - PRE < years[0] or Y1 <= 0 or Y1 >= Y:
                                    continue
                                sel = fy1 == Y1
                                M1 = E.mean_of_years(P, years, int(Y1) - PRE, int(Y1), PRE)
                                rel_1 = rel_level(M1, ctrl, strata, coords[sel])
                                leg[sel] = rel_n[sel] / rel_1
                        labs = lab[coords[:, 0], coords[:, 1]]
                        for l in np.unique(labs):
                            sel = labs == l
                            sub = a[sel]
                            valid = np.sum(~np.isnan(sub), axis=0)
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                m = np.nanmean(sub, axis=0)
                                lg = np.nanmedian(leg[sel]) if np.any(~np.isnan(leg[sel])) else np.nan
                            m[valid < E.MIN_CELLS_PER_PATCH] = np.nan
                            if np.sum(~np.isnan(m)) >= 3 and not np.isnan(m[KS.index(1)]):
                                rows.append({"year": Y, "n": gname, "label": int(l), "ncells": int(sel.sum()), "a": m,
                                             "gap_prev": float(np.median(np.where(gap_prev[coords[sel][:, 0], coords[sel][:, 1]] < 999,
                                                                                  gap_prev[coords[sel][:, 0], coords[sel][:, 1]], np.nan)))
                                             if gval >= 2 else np.nan,
                                             "legacy": float(lg) if not np.isnan(lg) else np.nan,
                                             "elev": float(np.nanmean(elev[coords[sel][:, 0], coords[sel][:, 1]]))})
        # update history after processing year Y
        count_before += burn[Y].astype(int)
        last_fire[burn[Y]] = Y
    return rows


# ----------------------------------------------------------------------------
def med_ci(v, nboot=NBOOT, seed=1):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return (np.nan, np.nan, np.nan, len(v))
    rng = np.random.default_rng(seed)
    bs = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(nboot)]
    return (float(np.median(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v))


def diff_ci(v1, v2, nboot=NBOOT, seed=2):
    v1 = np.asarray(v1, float); v1 = v1[~np.isnan(v1)]
    v2 = np.asarray(v2, float); v2 = v2[~np.isnan(v2)]
    if len(v1) < 5 or len(v2) < 5:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = [np.median(v2[rng.integers(0, len(v2), len(v2))]) - np.median(v1[rng.integers(0, len(v1), len(v1))]) for _ in range(nboot)]
    return (float(np.median(v2) - np.median(v1)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def ols_boot(X, y, nboot=NBOOT, seed=3):
    ok = ~np.isnan(y) & ~np.any(np.isnan(X), axis=1)
    X, y = X[ok], y[ok]
    if len(y) < 20:
        return None
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(y), len(y))
        bs.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0])
    bs = np.array(bs)
    return beta, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0), len(y)


def group_M(rows, gname):
    return np.array([r["a"] for r in rows if r["n"] == gname])


def build_report(allrows, wil):
    """allrows: {'NDVI': rows, 'NBR': rows}. Returns lines, tables, figure data."""
    L = ["REPEATED-FIRE REPORT (%s)  wilayas: %s" % (datetime.date.today(), ", ".join(wil)), ""]
    tabs = {}
    fig = {}
    ik = {k: KS.index(k) for k in KS}
    for idx in ("NDVI", "NBR"):
        rows = allrows[idx]
        L.append("%s" % idx)
        counts = {g: sum(1 for r in rows if r["n"] == g) for g, _ in GROUPS}
        L.append("  usable patches by fire order: %s" % counts)
        tab = []
        for g, _ in GROUPS:
            M = group_M(rows, g)
            if len(M) < 3:
                L.append("  %s: too few patches" % g)
                continue
            st = E.stats_from_M(M)
            ci = E.bootstrap(M, nboot=NBOOT)
            L.append("  %s (n=%d patches): median ratio k=+1 %.3f, +2 %.3f, +3 %.3f | below 0.90 at +3: %d (%.0f%%) | KM recovery +2 %.0f%%, +3 %.0f%%, +5 %.0f%% (dip patches %d)"
                     % (g, len(M), st["med_1"], st["med_2"], st["med_3"], st["n_below90_k3"], 100 * st["below90_k3"],
                        100 * st["km_2"], 100 * st["km_3"], 100 * st["km_5"], st["n_dip"]))
            for k in KS:
                lo, hi = ci.get("med_%d" % k, (np.nan, np.nan))
                tab.append({"index": idx, "group": g, "k": k, "n_patches": st["n_%d" % k], "median": round(st["med_%d" % k], 4),
                            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
            fig[(idx, g)] = (st, ci, M)
        tabs[idx] = tab
        # differences vs n=1
        M1 = group_M(rows, "n=1")
        for g in ("n=2", "n=3+"):
            Mg = group_M(rows, g)
            if len(M1) >= 5 and len(Mg) >= 5:
                for k in (1, 2, 3):
                    d, lo, hi = diff_ci(M1[:, ik[k]], Mg[:, ik[k]])
                    flag = "  <-- CI excludes 0" if (not np.isnan(lo)) and (lo > 0 or hi < 0) else ""
                    L.append("  difference %s - n=1, median ratio at k=+%d: %+.3f (95%% CI %+.3f to %+.3f)%s" % (g, k, d, lo, hi, flag))
        # legacy
        leg = []
        for g, _ in GROUPS[1:]:
            v = [r["legacy"] for r in rows if r["n"] == g]
            m, lo, hi, n = med_ci(v)
            if n >= 3:
                L.append("  legacy (pre-fire level before this fire / before first fire, control-adjusted) %s: median %.3f (CI %.3f-%.3f), n=%d" % (g, m, lo, hi, n))
                leg.append({"index": idx, "group": g, "median": round(m, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "n": n})
        tabs[idx + "_legacy"] = leg
        # gap since previous fire
        gp = [(r["gap_prev"], r["a"][ik[3]]) for r in rows if r["n"] != "n=1" and not np.isnan(r["gap_prev"])]
        gtab = []
        if len(gp) >= 20:
            g_arr = np.array(gp)
            bins = [(5, 7), (8, 11), (12, 99)]
            for lo_b, hi_b in bins:
                sel = (g_arr[:, 0] >= lo_b) & (g_arr[:, 0] <= hi_b)
                m, lo, hi, n = med_ci(g_arr[sel, 1])
                if n >= 3:
                    lab = "%d-%d yr" % (lo_b, hi_b) if hi_b < 99 else ">=%d yr" % lo_b
                    L.append("  repeat fires, ratio at k=+3 by gap since previous fire %s: median %.3f (CI %.3f-%.3f), n=%d" % (lab, m, lo, hi, n))
                    gtab.append({"index": idx, "gap_bin": lab, "median_k3": round(m, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "n": n})
        tabs[idx + "_gap"] = gtab
        L.append("")
    # regression: ratio at k=+3 on fire order, severity (1 - NBR k=1), elevation
    sevmap = {(r["year"], r["label"], r["n"]): 1.0 - r["a"][ik[1]] for r in allrows["NBR"]}
    # key must also contain wilaya
    sevmap = {(r["wilaya"], r["year"], r["label"], r["n"]): 1.0 - r["a"][ik[1]] for r in allrows["NBR"]}
    for idx in ("NDVI", "NBR"):
        rows = allrows[idx]
        X, y = [], []
        for r in rows:
            s = sevmap.get((r["wilaya"], r["year"], r["label"], r["n"]), np.nan)
            X.append([1.0, float(r["n"] == "n=2"), float(r["n"] == "n=3+"), s, (r["elev"] - 300.0) / 100.0 if not np.isnan(r["elev"]) else np.nan])
            y.append(r["a"][ik[3]])
        res = ols_boot(np.array(X, float), np.array(y, float))
        if res is None:
            L.append("Regression %s: too few patches" % idx)
            continue
        beta, lo, hi, n = res
        names = ["intercept", "n=2 (vs 1)", "n=3+ (vs 1)", "severity (1-NBR k+1)", "elevation (per 100 m)"]
        L.append("Regression on %s ratio at k=+3 (patch level, n=%d; bootstrap CI ignores spatial clustering, indicative only):" % (idx, n))
        for i, nm in enumerate(names):
            L.append("   %-24s %+.3f  (%+.3f to %+.3f)" % (nm, beta[i], lo[i], hi[i]))
        tabs["reg_" + idx] = [{"term": names[i], "coef": round(float(beta[i]), 4), "ci_lo": round(float(lo[i]), 4), "ci_hi": round(float(hi[i]), 4), "n": n} for i in range(5)]
    L.append("")
    # go / no-go set beforehand
    n2 = sum(1 for r in allrows["NBR"] if r["n"] == "n=2")
    n3 = sum(1 for r in allrows["NBR"] if r["n"] == "n=3+")
    M1, M2 = group_M(allrows["NBR"], "n=1"), group_M(allrows["NBR"], "n=2")
    sig = False
    if len(M1) >= 5 and len(M2) >= 5:
        for k in (2, 3):
            d, lo, hi = diff_ci(M1[:, ik[k]], M2[:, ik[k]])
            if not np.isnan(lo) and (lo > 0 or hi < 0):
                sig = True
    L.append("Heuristic criteria set beforehand: >=40 patches of order 2: %s (%d); >=15 patches of order 3+: %s (%d); NBR n=2 vs n=1 CI excludes 0 at k=+2 or +3: %s"
             % ("YES" if n2 >= 40 else "NO", n2, "YES" if n3 >= 15 else "NO", n3, "YES" if sig else "NO"))
    L += ["", "LIMITS",
          "  - Only fires without a new fire in the 3 following years, and with >= 5 years since the previous fire, are analysed (selection; slow-recovery cells that burn again quickly are excluded).",
          "  - Fire before 2001 is unknown, so some n=1 patches are really repeated fires (left censoring).",
          "  - MCD64A1 covers June-October only, at 500 m; undetected small fires make control cells and 'no refire' cells impure.",
          "  - Natural-cover mask: WorldCover 2020 tree/shrub minus ESRI 2025 built (not a 2000 baseline).",
          "  - Matching removes shared climate and observed site differences, not unobserved confounding; bootstrap CIs resample patches and ignore spatial clustering."]
    return L, tabs, fig


def make_figures(fig, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"n=1": "#2c6e49", "n=2": "#e08e0b", "n=3+": "#c0504d"}
    f, axs = plt.subplots(1, 2, figsize=(11, 4), squeeze=False)
    for ax, idx in zip(axs[0], ("NDVI", "NBR")):
        for g, _ in GROUPS:
            if (idx, g) not in fig:
                continue
            st, ci, M = fig[(idx, g)]
            med = [st["med_%d" % k] for k in KS]
            ax.plot(KS, med, "o-", color=cols[g], label="%s (n=%d)" % (g, len(M)))
            lo = [ci["med_%d" % k][0] for k in KS]
            hi = [ci["med_%d" % k][1] for k in KS]
            ax.fill_between(KS, lo, hi, color=cols[g], alpha=0.15)
        ax.axhline(1, color="k", lw=0.6); ax.axhline(THR, color="k", lw=0.6, ls=":"); ax.axvline(0.5, color="k", lw=0.6, ls=":")
        ax.set_title("%s: control-adjusted ratio by fire order" % idx)
        ax.set_xlabel("Years from fire year"); ax.set_ylabel("Ratio to pre-fire baseline"); ax.legend(frameon=False)
    f.tight_layout(); f.savefig(os.path.join(outdir, "fig_event_by_order.png"), dpi=200); plt.close(f)
    f, axs = plt.subplots(1, 2, figsize=(10, 3.8), squeeze=False)
    for ax, idx in zip(axs[0], ("NDVI", "NBR")):
        for g, _ in GROUPS:
            if (idx, g) not in fig:
                continue
            st, ci, M = fig[(idx, g)]
            ks = [1, 2, 3, 4, 5]
            ax.plot(ks, [0.0] + [st["km_%d" % k] for k in range(2, 6)], "o-", color=cols[g], label="%s (dip patches %d)" % (g, st["n_dip"]))
        ax.set_ylim(0, 1); ax.set_title("%s: cumulative recovery of dip patches" % idx); ax.set_xlabel("Years after fire"); ax.legend(frameon=False)
    f.tight_layout(); f.savefig(os.path.join(outdir, "fig_recovery_km_by_order.png"), dpi=200); plt.close(f)


# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(5)
    years = list(range(2003, 2026))
    h = w = 150
    base0 = rng.uniform(0.5, 0.8, (h, w))
    P = np.stack([base0 * (1 + rng.normal(0, 0.02, (h, w))) for _ in years]).astype("float32")
    burn = {y: np.zeros((h, w), bool) for y in FIRE_YEARS}
    natural = np.ones((h, w), bool)
    cls = (rng.random((h, w)) < 0.5).astype(int)
    elev = rng.uniform(0, 600, (h, w)).astype("float32")
    # 30 sites on the left half, 6x6 blocks, first fire 2008, second fire 2016 (slower recovery)
    sites = []
    for i in range(30):
        r = 5 + (i // 6) * 25
        c = 5 + (i % 6) * 12
        sites.append((r, c))
    for (r, c) in sites:
        burn[2008][r:r + 6, c:c + 6] = True
        burn[2016][r:r + 6, c:c + 6] = True
        for t, y in enumerate(years):
            if y >= 2008:
                k = y - 2008
                f1 = 1 - 0.3 * np.exp(-0.9 * k) if k < 8 else 1.0
                P[t, r:r + 6, c:c + 6] *= f1
            if y >= 2016:
                k = y - 2016
                f2 = 1 - 0.4 * np.exp(-0.45 * k)
                P[t, r:r + 6, c:c + 6] *= f2
    # some extra single fires elsewhere for n=1 controls of comparable size
    for i in range(30):
        r = 5 + (i // 6) * 25
        c = 85 + (i % 6) * 10
        burn[2012][r:r + 6, c:c + 6] = True
        for t, y in enumerate(years):
            if y >= 2012:
                P[t, r:r + 6, c:c + 6] *= 1 - 0.3 * np.exp(-0.9 * (y - 2012))
    rows = analyse_events(P, years, burn, natural, cls, elev)
    n1 = [r for r in rows if r["n"] == "n=1"]
    n2 = [r for r in rows if r["n"] == "n=2"]
    print("patches n=1: %d, n=2: %d" % (len(n1), len(n2)))
    m1 = np.nanmedian([r["a"][KS.index(2)] for r in n1])
    m2 = np.nanmedian([r["a"][KS.index(2)] for r in n2])
    print("median ratio at k=+2: n=1 %.3f, n=2 %.3f" % (m1, m2))
    assert len(n2) >= 20 and m2 < m1 - 0.05, "selftest failed"
    leg = np.nanmedian([r["legacy"] for r in n2])
    print("legacy median n=2: %.3f (expected about 1: the site had fully recovered)" % leg)
    allrows = {"NDVI": [dict(r, wilaya="T", index="NDVI") for r in rows], "NBR": [dict(r, wilaya="T", index="NBR") for r in rows]}
    L, tabs, fig = build_report(allrows, ["test"])
    print("\n".join(L[:14]))
    print("SELFTEST OK")


# ----------------------------------------------------------------------------
def alias_loader():
    orig = E.load_polygon

    def patched(name, ref_proj):
        tried = [name] + [a for a in ALIASES.get(name.lower(), []) if a.lower() != name.lower()]
        err = None
        for nm in tried:
            try:
                return orig(nm, ref_proj)
            except RuntimeError as ex:
                err = ex
        raise err
    E.load_polygon = patched


def main():
    wil = DEFAULT_WILAYAS
    for i, a in enumerate(sys.argv):
        if a == "--wilayas" and i + 1 < len(sys.argv):
            wil = [s.strip() for s in sys.argv[i + 1].split(",") if s.strip()]
    os.makedirs(OUT_ROOT, exist_ok=True)
    E.LOGF = open(os.path.join(OUT_ROOT, "run_log_%s.txt" % datetime.datetime.now().strftime("%H%M%S")), "w", encoding="utf-8")
    log("started", datetime.datetime.now().isoformat(timespec="seconds"), "wilayas:", wil)
    if E.gdal is None:
        raise SystemExit("GDAL not found in this Python.")
    alias_loader()
    ref = None
    for y in NDVI_YEARS:
        fs = sorted(glob.glob(os.path.join(E.MODIS_ROOT, str(y), "MYD13Q1_A%d*_aligned_12bands.vrt" % y)))
        if fs:
            ref = fs[0]
            break
    ds = E.gdal.Open(ref)
    gt, proj, W, H = ds.GetGeoTransform(), ds.GetProjection(), ds.RasterXSize, ds.RasterYSize
    ds = None
    if "--list" in sys.argv:
        try:
            E.load_polygon("__none__", proj)
        except RuntimeError as ex:
            log(str(ex))
        return
    allrows = {"NDVI": [], "NBR": []}
    done = []
    for name in wil:
        odir = os.path.join(OUT_ROOT, name.replace(" ", "_"))
        os.makedirs(odir, exist_ok=True)
        try:
            reg = E.prepare_wilaya(name, gt, proj, W, H)
        except Exception as ex:
            log("[%s] FAILED: %s" % (name, ex))
            continue
        done.append(name)
        for idx, P in (("NDVI", reg["Pn"]), ("NBR", reg["Pb"])):
            rows = analyse_events(P, NDVI_YEARS, reg["burn"], reg["natural"], reg["cls"], reg["elev"])
            for r in rows:
                r["wilaya"], r["index"] = name, idx
            allrows[idx].extend(rows)
            cnt = {g: sum(1 for r in rows if r["n"] == g) for g, _ in GROUPS}
            log("[%s] %s: patches by fire order %s" % (name, idx, cnt))
            out = []
            for r in rows:
                d = {"wilaya": name, "index": idx, "fire_year": r["year"], "order": r["n"], "patch": r["label"], "cohort_cells": r["ncells"],
                     "gap_prev_years": "" if np.isnan(r["gap_prev"]) else r["gap_prev"], "legacy": "" if np.isnan(r["legacy"]) else round(r["legacy"], 4),
                     "elev_m": round(r["elev"], 1)}
                for j, k in enumerate(KS):
                    d["a_k%+d" % k] = "" if np.isnan(r["a"][j]) else round(float(r["a"][j]), 4)
                out.append(d)
            E.wcsv(os.path.join(odir, "events_%s.csv" % idx), out)
        del reg
    pdir = os.path.join(OUT_ROOT, "POOLED")
    os.makedirs(pdir, exist_ok=True)
    if len(allrows["NBR"]) < 10 or len(allrows["NDVI"]) < 10:
        log("Too few usable patches; no pooled report.")
        return
    L, tabs, fig = build_report(allrows, done)
    for key, tab in tabs.items():
        if tab:
            E.wcsv(os.path.join(pdir, "table_%s.csv" % key), tab)
    with open(os.path.join(pdir, "REPEATED_FIRE_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log("\n" + "\n".join(L))
    try:
        make_figures(fig, pdir)
    except Exception as ex:
        log("figures failed:", ex)
    log("Done.")
    E.LOGF.close()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
