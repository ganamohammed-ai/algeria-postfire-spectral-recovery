# -*- coding: utf-8 -*-
"""
26_Robustness_review.py
Answers the reviewer-type objections to the eastern-Algeria fire-recovery paper (scripts 21-25).

  A  Baseline, buffer and period sensitivity (the same event-study, re-run with other choices)
       B1 = mean of years Y-3..Y   (original, includes the fire year)
       B2 = mean of years Y-3..Y-1 (main proposal: the fire year is excluded)
       B3 = mean of years Y-5..Y-1 (fires of 2008 or later)
       B2 with control buffer 1000 m and 2000 m (original 500 m)
       B2 restricted to fires of 2015 or later (the 2020 land-cover mask is closer to the fire: survivorship check)
       thresholds 0.85 / 0.90 / 0.95 for the share not recovered and for Kaplan-Meier recovery
  B  Leads and placebo patches for all wilayas (original pipeline, 21)
  C  Equivalence (TOST) for fire order and for fast refires: 90% bootstrap CI of the difference in medians inside +-delta
  D  Clustering: bootstrap that resamples fire events (wilaya x fire year) instead of patches; leave-one-wilaya-out
  E  Fixed panel: only fires with five full years of follow-up (fire year <= 2020)
  F  Independent severity: immediate dNBR (and RdNBR) from the MODIS 16-day composites that bracket the burn date of
     MCD64A1 (pre-fire composite ending before the burn date, post-fire composite starting after it, each within 32 days),
     control-adjusted with unburned cells given random burn dates.  It does not contain any recovery, so it breaks the
     link between predictor (NBR at +1) and outcome.  Agreement with the old severity, dose-response table, regression.

Needs 21_* ... 25_* in the same folder.  Usage: python 26_Robustness_review.py [--wilayas A,B,...] [--no-placebo] [--no-dnbr] [--selftest]
Run time: several times that of script 22 (each configuration repeats the event analysis).
"""
import os, sys, re, glob, datetime, warnings, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sev25", os.path.join(HERE, "25_Severity_dose_response.py"))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
S, N, R, E = V.S, V.N, V.R, V.E

OUT_ROOT = r"C:\Users\User25\Desktop\VEGETATION est\Robustness_review"
KS, NDVI_YEARS, FIRE_YEARS, PRE = E.KS, E.NDVI_YEARS, E.FIRE_YEARS, E.PRE
IK = {k: KS.index(k) for k in KS}
CLEAN_AFTER, GAP_PREV_MIN = R.CLEAN_AFTER, R.GAP_PREV_MIN
NBOOT = 400
RNG = 20261126

CONFIGS = [
    ("B1", dict(bfrom=3, bto=0, buf=2, ymin=0)),
    ("B2", dict(bfrom=3, bto=-1, buf=2, ymin=0)),
    ("B2_ge2008", dict(bfrom=3, bto=-1, buf=2, ymin=2008)),
    ("B3_ge2008", dict(bfrom=5, bto=-1, buf=2, ymin=2008)),
    ("B2_buffer1000m", dict(bfrom=3, bto=-1, buf=4, ymin=0)),
    ("B2_buffer2000m", dict(bfrom=3, bto=-1, buf=8, ymin=0)),
    ("B2_ge2015", dict(bfrom=3, bto=-1, buf=2, ymin=2015)),
]
MAIN = "B2"


def log(*a):
    E.log(*a)


def wcsv(path, rows):
    """CSV writer that accepts rows with different keys (union of fields, first-seen order)."""
    import csv
    if not rows:
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, restval="")
        wr.writeheader()
        wr.writerows(rows)


# ----------------------------------------------------------------------------
# independent severity: immediate dNBR around the burn date
# ----------------------------------------------------------------------------
def immediate_dnbr(stack, starts, d, max_gap=32):
    """stack (n,h,w) NBR (NaN invalid); starts (n,) day-of-year of the first day of each 16-day composite;
    d (h,w) burn day-of-year (NaN where unknown).  Returns dNBR = pre - post and RdNBR = dNBR / sqrt(|pre|)."""
    n, h, w = stack.shape
    pre = np.full((h, w), np.nan, np.float32)
    post = np.full((h, w), np.nan, np.float32)
    dd = np.asarray(d, float)
    with np.errstate(invalid="ignore"):
        for i in range(n):                      # ascending: the latest qualifying composite wins
            end = starts[i] + 15
            ok = (end < dd) & (dd - end <= max_gap) & ~np.isnan(stack[i])
            pre[ok] = stack[i][ok]
        for i in range(n - 1, -1, -1):          # descending: the earliest qualifying composite wins
            ok = (starts[i] > dd) & (starts[i] - dd <= max_gap) & ~np.isnan(stack[i])
            post[ok] = stack[i][ok]
        dn = pre - post
        rd = dn / np.sqrt(np.maximum(np.abs(pre), 0.001))
    return dn.astype(np.float32), rd.astype(np.float32)


def read_nbr_doy(year, x0, y0, w, h):
    files = sorted(glob.glob(os.path.join(E.MODIS_ROOT, str(year), "MYD13Q1_A%d*_aligned_12bands.vrt" % year)))
    st, starts = [], []
    for fp in files:
        m = re.search(r"_A(\d{4})(\d{3})", os.path.basename(fp))
        if not m:
            continue
        try:
            ds = E.gdal.Open(fp)
            rd = lambda i: ds.GetRasterBand(i).ReadAsArray(x0, y0, w, h).astype("float64")
            nir, mir, rel = rd(5), rd(7), rd(12)
            ds = None
        except Exception as ex:
            log("  read failed", os.path.basename(fp), ex)
            continue
        valid = (nir != E.FILL) & (mir != E.FILL) & (rel >= 0) & (rel <= 1)
        nir, mir = nir * 1e-4, mir * 1e-4
        den = nir + mir
        ok = valid & (nir > 0) & (mir > 0) & (den > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            nb = np.where(ok, (nir - mir) / den, np.nan)
        st.append(nb.astype("float32"))
        starts.append(int(m.group(2)))
    if not st:
        return None, None
    return np.stack(st), np.array(starts)


def burn_days(year, gt, proj, win):
    x0, y0, w, h = win
    d = np.full((h, w), np.nan, np.float32)
    for m in E.FIRE_MONTHS:
        fp = os.path.join(E.FIRE_DIR, "MCD64A1_%d%02d_NordALG.tif" % (year, m))
        if not os.path.exists(fp):
            continue
        try:
            a = E.warp_window(fp, gt, proj, x0, y0, w, h, "near", E.gdal.GDT_Float32, dst_nodata=-9999)
        except Exception:
            continue
        sel = (a >= 1) & (a <= 366)
        d[sel] = a[sel]
    return d


def build_dn(reg, gt, proj, win, seed=RNG):
    """dict year -> (dNBR, RdNBR) for natural cells; controls get burn days drawn at random from the burned cells."""
    rng = np.random.default_rng(seed)
    dn = {}
    for Y in range(NDVI_YEARS[0] + PRE, NDVI_YEARS[-1] - CLEAN_AFTER + 1):
        b = reg["burn"][Y] & reg["natural"]
        if b.sum() < E.MIN_CELLS_PER_PATCH:
            continue
        d = burn_days(Y, gt, proj, win)
        bd = d[b & ~np.isnan(d)]
        if bd.size < E.MIN_CELLS_PER_PATCH:
            continue
        stack, starts = read_nbr_doy(Y, *win)
        if stack is None:
            continue
        dd = d.copy()
        m = reg["natural"] & ~reg["burn"][Y]
        dd[m] = rng.choice(bd, size=int(m.sum()))
        dnb, rdn = immediate_dnbr(stack, starts, dd)
        dnb[~reg["natural"]] = np.nan
        rdn[~reg["natural"]] = np.nan
        dn[Y] = (dnb, rdn)
        log("    dNBR %d: burned natural cells with valid dNBR %.0f%%" % (Y, 100 * np.mean(~np.isnan(dnb[b]))))
    return dn


def strat_mean(arr, ctrl, strata):
    ok = ctrl & ~np.isnan(arr)
    s = np.bincount(strata[ok], weights=arr[ok].astype(float), minlength=18)
    c = np.bincount(strata[ok], minlength=18)
    return np.where(c >= E.MIN_CTRL_PER_STRATUM, s / np.maximum(c, 1), np.nan)


# ----------------------------------------------------------------------------
# event analysis with configurable baseline / buffer / start year
# ----------------------------------------------------------------------------
def events_cfg(P, years, burn, natural, cls, elev, bfrom=3, bto=0, buf=2, ymin=0, dn=None):
    from scipy import ndimage
    h, w = natural.shape
    fy = list(FIRE_YEARS)
    bstack = np.stack([burn[y] for y in fy])
    e = elev[natural & ~np.isnan(elev)]
    if e.size < 50:
        elev_t = np.zeros((h, w), int)
    else:
        eq = np.quantile(e, [1 / 3, 2 / 3])
        elev_t = np.digitize(np.nan_to_num(elev, nan=float(np.median(e))), eq)
    blen = bfrom + bto + 1
    min_n = max(2, blen - 1)
    s33 = np.ones((3, 3), bool)
    rows = []
    count_before = np.zeros((h, w), int)
    last_fire = np.zeros((h, w), int)
    for yi, Y in enumerate(fy):
        b = burn[Y] & natural
        if Y >= ymin and Y - bfrom >= years[0] and Y + CLEAN_AFTER <= years[-1] and b.any():
            future = np.zeros((h, w), bool)
            for g in range(1, CLEAN_AFTER + 1):
                if yi + g < len(fy):
                    future |= bstack[yi + g]
            cum_any = np.zeros((h, w), bool)
            for y in fy:
                if y <= Y + CLEAN_AFTER:
                    cum_any |= burn[y]
            gap_prev = np.where(last_fire > 0, Y - last_fire, 999)
            n_arr = count_before + 1
            elig = b & ~future & ((n_arr == 1) | (gap_prev >= GAP_PREV_MIN))
            if elig.sum() >= E.MIN_CELLS_PER_PATCH:
                ctrl = natural & ~E._dilate(cum_any, buf)
                base = E.mean_of_years(P, years, Y - bfrom, Y + bto, min_n)
                strata = R.strata_from(ctrl, base, cls, elev_t)
                lab, _ = ndimage.label(burn[Y], structure=s33)
                if strata is not None:
                    if dn is not None and Y in dn:
                        mdn = strat_mean(dn[Y][0], ctrl, strata)
                        mrd = strat_mean(dn[Y][1], ctrl, strata)
                    else:
                        mdn = mrd = None
                    for gname, gval in R.GROUPS:
                        cohort = elig & ((n_arr == gval) if gval < 3 else (n_arr >= 3))
                        if cohort.sum() < E.MIN_CELLS_PER_PATCH:
                            continue
                        coords, a = E.adj_ratios(P, years, Y, cohort, ctrl, base, cls, elev_t)
                        if coords is None:
                            continue
                        nxt = np.full(len(coords), 99)
                        for ci, (r, c) in enumerate(coords):
                            col = bstack[yi + 1:, r, c]
                            if col.any():
                                nxt[ci] = int(np.argmax(col)) + 1
                        for j, k in enumerate(KS):
                            if k > 0:
                                a[nxt < k, j] = np.nan
                        if mdn is not None:
                            st_c = strata[coords[:, 0], coords[:, 1]]
                            sd = dn[Y][0][coords[:, 0], coords[:, 1]] - mdn[st_c]
                            sr = dn[Y][1][coords[:, 0], coords[:, 1]] - mrd[st_c]
                        labs = lab[coords[:, 0], coords[:, 1]]
                        for l in np.unique(labs):
                            sel = labs == l
                            sub = a[sel]
                            valid = np.sum(~np.isnan(sub), axis=0)
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                m = np.nanmean(sub, axis=0)
                            m[valid < E.MIN_CELLS_PER_PATCH] = np.nan
                            if np.sum(~np.isnan(m)) >= 3 and not np.isnan(m[IK[1]]):
                                row = {"year": Y, "n": gname, "label": int(l), "ncells": int(sel.sum()), "a": m,
                                       "gap_prev": float(np.median(np.where(gap_prev[coords[sel][:, 0], coords[sel][:, 1]] < 999,
                                                                            gap_prev[coords[sel][:, 0], coords[sel][:, 1]], np.nan))) if gval >= 2 else np.nan,
                                       "elev": float(np.nanmean(elev[coords[sel][:, 0], coords[sel][:, 1]])),
                                       "sevd": np.nan, "sevr": np.nan}
                                if mdn is not None:
                                    vd, vr = sd[sel], sr[sel]
                                    if np.sum(~np.isnan(vd)) >= E.MIN_CELLS_PER_PATCH:
                                        row["sevd"] = float(np.nanmean(vd))
                                    if np.sum(~np.isnan(vr)) >= E.MIN_CELLS_PER_PATCH:
                                        row["sevr"] = float(np.nanmean(vr))
                                rows.append(row)
        count_before += burn[Y].astype(int)
        last_fire[burn[Y]] = Y
    return rows


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def join2(rows_nd, rows_nb):
    sev = {(r["wilaya"], r["year"], r["label"], r["n"]): r for r in rows_nb}
    out = []
    for r in rows_nd:
        k = (r["wilaya"], r["year"], r["label"], r["n"])
        if k not in sev:
            continue
        b = sev[k]
        s = 1.0 - b["a"][IK[1]]
        if np.isnan(s):
            continue
        out.append({"wilaya": r["wilaya"], "year": r["year"], "n": r["n"], "label": r["label"], "ncells": r["ncells"],
                    "elev": r["elev"], "sev": float(s), "aN": r["a"], "aB": b["a"],
                    "sevd": b["sevd"], "sevr": b["sevr"], "cluster": "%s-%d" % (r["wilaya"], r["year"])})
    return out


def share_below(M, k, thr):
    v = M[:, IK[k]]
    v = v[~np.isnan(v)]
    return float(np.mean(v < thr)) if len(v) else np.nan


def med_at(rows, field, k):
    v = np.array([r[field][IK[k]] for r in rows], float)
    v = v[~np.isnan(v)]
    return float(np.median(v)) if len(v) >= 5 else np.nan


KEY_NAMES = ["diff n2-n1 NDVI+3", "diff n2-n1 NBR+3", "diff n3+-n1 NBR+3", "pred NBR+3 at sev 0.30", "pred NBR+3 at sev 0.60",
             "2021 term NBR+3", "sev x 2021 NBR+3", "share<0.90 NBR+3 in top severity octile"]


def key_stats(J):
    out = np.full(len(KEY_NAMES), np.nan)
    if len(J) < 60:
        return out
    n1 = [r for r in J if r["n"] == "n=1"]; n2 = [r for r in J if r["n"] == "n=2"]; n3 = [r for r in J if r["n"] == "n=3+"]
    out[0] = med_at(n2, "aN", 3) - med_at(n1, "aN", 3)
    out[1] = med_at(n2, "aB", 3) - med_at(n1, "aB", 3)
    out[2] = med_at(n3, "aB", 3) - med_at(n1, "aB", 3)
    X = V.design(J)
    y = np.array([r["aB"][IK[3]] for r in J], float)
    ok = ~np.isnan(y) & ~np.any(np.isnan(X), axis=1)
    if ok.sum() >= 60:
        Xo, yo = X[ok], y[ok]
        beta = np.linalg.lstsq(Xo, yo, rcond=None)[0]
        me, ml = Xo[:, 5].mean(), Xo[:, 6].mean()
        for pos, s in ((3, 0.30), (4, 0.60)):
            out[pos] = float(np.array([1.0, s, s * s, 0.0, 0.0, me, ml, 0.0, 0.0]) @ beta)
        out[5], out[6] = beta[3], beta[4]
    sv = np.array([r["sev"] for r in J])
    top = [r for r in J if r["sev"] >= np.quantile(sv, 0.875)]
    v = np.array([r["aB"][IK[3]] for r in top], float)
    v = v[~np.isnan(v)]
    out[7] = float(np.mean(v < 0.90)) if len(v) else np.nan
    return out


def boot_ci(J, nboot=NBOOT, cluster=False, seed=5):
    rng = np.random.default_rng(seed)
    if cluster:
        groups = {}
        for i, r in enumerate(J):
            groups.setdefault(r["cluster"], []).append(i)
        keys = list(groups)
    vals = []
    for _ in range(nboot):
        if cluster:
            pick = rng.integers(0, len(keys), len(keys))
            idx = [i for p in pick for i in groups[keys[p]]]
        else:
            idx = rng.integers(0, len(J), len(J))
        vals.append(key_stats([J[i] for i in idx]))
    vals = np.array(vals)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanpercentile(vals, 2.5, axis=0), np.nanpercentile(vals, 97.5, axis=0)


def tost(v1, v2, deltas, nboot=1000, seed=11, share=False):
    """Difference (v2 - v1) in medians (or in shares below 0.90 if share=True) with the 90% bootstrap CI;
    equivalent within +-delta when the 90% CI lies inside (-delta, +delta)."""
    v1 = np.asarray(v1, float); v1 = v1[~np.isnan(v1)]
    v2 = np.asarray(v2, float); v2 = v2[~np.isnan(v2)]
    if len(v1) < 8 or len(v2) < 8:
        return None
    f = (lambda v: float(np.mean(v < 0.90))) if share else (lambda v: float(np.median(v)))
    d0 = f(v2) - f(v1)
    rng = np.random.default_rng(seed)
    bs = np.array([f(v2[rng.integers(0, len(v2), len(v2))]) - f(v1[rng.integers(0, len(v1), len(v1))]) for _ in range(nboot)])
    lo, hi = np.percentile(bs, 5), np.percentile(bs, 95)
    return {"diff": d0, "lo90": float(lo), "hi90": float(hi), "n1": len(v1), "n2": len(v2),
            "equiv": {d: bool(lo > -d and hi < d) for d in deltas}}


def spearman(x, y):
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < 20:
        return np.nan, int(ok.sum())
    return float(stats.spearmanr(x[ok], y[ok])[0]), int(ok.sum())


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------
def fmt_ci(v, lo, hi, p=3):
    return ("%+." + str(p) + "f (%+." + str(p) + "f to %+." + str(p) + "f)") % (v, lo, hi)


def sens_block(name, rowsN, rowsB, nb=300):
    """Summary lines and a table row for one configuration."""
    J = join2(rowsN, rowsB)
    L = []
    tab = {"config": name}
    for idx, rows in (("NDVI", rowsN), ("NBR", rowsB)):
        by = {g: np.array([r["a"] for r in rows if r["n"] == g]) for g, _ in R.GROUPS}
        L.append("  %s: patches by order %s" % (idx, {g: len(m) for g, m in by.items()}))
        M1 = by["n=1"]
        if len(M1) >= 5:
            L.append("     n=1 median ratio +1 %.3f, +2 %.3f, +3 %.3f" % tuple(float(np.nanmedian(M1[:, IK[k]])) for k in (1, 2, 3)))
            for thr in (0.85, 0.90, 0.95):
                km, nd = E.km_patches(M1, thr)
                L.append("     thr %.2f: share below at +3 %.1f%% | KM recovery +3 %.0f%%, +5 %.0f%% (dip patches %d)"
                         % (thr, 100 * share_below(M1, 3, thr), 100 * km[3], 100 * km[5], nd))
                tab["%s_n1_below%.0f_k3" % (idx, 100 * thr)] = round(100 * share_below(M1, 3, thr), 1)
                tab["%s_n1_KM3_thr%.0f" % (idx, 100 * thr)] = round(100 * km[3], 1)
            tab["%s_n1_med_k3" % idx] = round(float(np.nanmedian(M1[:, IK[3]])), 4)
            tab["%s_patches_n1" % idx] = len(M1)
    ks = key_stats(J)
    for nm, v in zip(KEY_NAMES, ks):
        tab[nm] = round(float(v), 4) if not np.isnan(v) else ""
    lo, hi = boot_ci(J, nboot=nb)
    for nm, v, l, h_ in zip(KEY_NAMES, ks, lo, hi):
        L.append("  %-42s %s" % (nm, fmt_ci(v, l, h_) if not np.isnan(v) else "n/a"))
    return L, tab, J


def build_report(wil, cfg_rows, placebo, fast, indep_rows):
    L = ["ROBUSTNESS REPORT (%s)  wilayas: %s" % (datetime.date.today(), ", ".join(wil)), ""]
    tabs = {}
    # A ---------------------------------------------------------------
    L.append("A. SENSITIVITY TO BASELINE, CONTROL BUFFER AND PERIOD  (patch bootstrap, %d resamples)" % 300)
    L.append("   B1 = Y-3..Y (original) | B2 = Y-3..Y-1 | B3 = Y-5..Y-1 | buffer 500 m = 2 cells | ge2008 / ge2015 = fires of that year or later")
    sens = []
    J_by = {}
    for name, _ in CONFIGS:
        if name not in cfg_rows:
            continue
        L.append("")
        L.append(" [%s]" % name)
        l, tab, J = sens_block(name, cfg_rows[name]["NDVI"], cfg_rows[name]["NBR"])
        L += l
        sens.append(tab)
        J_by[name] = J
    tabs["A_sensitivity"] = sens
    L.append("")
    # B ---------------------------------------------------------------
    L.append("B. PRE-FIRE LEADS AND PLACEBO PATCHES, ALL WILAYAS (original pipeline, baseline B1)")
    for idx in ("NDVI", "NBR"):
        if idx not in placebo or len(placebo[idx]["real"]) < 5:
            continue
        real, pseudo = placebo[idx]["real"], placebo[idx]["pseudo"]
        L.append("  %s: real patches %d, placebo patches %d" % (idx, len(real), len(pseudo)))
        L.append("     real    median k=-3..+5: %s" % [round(float(np.nanmedian(real[:, j])), 3) for j in range(len(KS))])
        if len(pseudo):
            L.append("     placebo median k=-3..+5: %s" % [round(float(np.nanmedian(pseudo[:, j])), 3) for j in range(len(KS))])
            L.append("     share below 0.90: real +1 %.0f%% +3 %.0f%% | placebo +1 %.0f%% +3 %.0f%%"
                     % (100 * share_below(real, 1, 0.9), 100 * share_below(real, 3, 0.9), 100 * share_below(pseudo, 1, 0.9), 100 * share_below(pseudo, 3, 0.9)))
    L.append("")
    # C ---------------------------------------------------------------
    L.append("C. EQUIVALENCE (TOST): 90%% bootstrap CI of the difference inside +-delta means 'no difference larger than delta'")
    L.append("   medians: delta in ratio units (0.02, 0.03, 0.05); shares below 0.90: delta in percentage points (5, 10)")
    J = J_by.get(MAIN, [])
    tost_rows = []
    for idx, field in (("NDVI", "aN"), ("NBR", "aB")):
        for g in ("n=2", "n=3+"):
            v1 = [r[field][IK[3]] for r in J if r["n"] == "n=1"]
            v2 = [r[field][IK[3]] for r in J if r["n"] == g]
            t = tost(v1, v2, (0.02, 0.03, 0.05))
            if t:
                L.append("  %s, %s vs n=1, median ratio at +3 (%s): diff %+.3f, 90%% CI %+.3f to %+.3f | equivalent within 0.02: %s, 0.03: %s, 0.05: %s"
                         % (idx, g, MAIN, t["diff"], t["lo90"], t["hi90"], t["equiv"][0.02], t["equiv"][0.03], t["equiv"][0.05]))
                tost_rows.append({"analysis": "order", "index": idx, "contrast": g + " vs n=1", "type": "median ratio +3", "diff": round(t["diff"], 4), "lo90": round(t["lo90"], 4), "hi90": round(t["hi90"], 4),
                                  "eq_0.02": t["equiv"][0.02], "eq_0.03": t["equiv"][0.03], "eq_0.05": t["equiv"][0.05]})
            ts = tost(v1, v2, (0.05, 0.10), share=True)
            if ts:
                L.append("  %s, %s vs n=1, share below 0.90 at +3: diff %+.1f pp, 90%% CI %+.1f to %+.1f | equivalent within 5 pp: %s, 10 pp: %s"
                         % (idx, g, 100 * ts["diff"], 100 * ts["lo90"], 100 * ts["hi90"], ts["equiv"][0.05], ts["equiv"][0.10]))
                tost_rows.append({"analysis": "order", "index": idx, "contrast": g + " vs n=1", "type": "share <0.90 +3 (pp)", "diff": round(100 * ts["diff"], 2), "lo90": round(100 * ts["lo90"], 2), "hi90": round(100 * ts["hi90"], 2),
                                  "eq_0.05": ts["equiv"][0.05], "eq_0.10": ts["equiv"][0.10]})
    for idx in ("NDVI", "NBR"):
        rows = fast.get(idx, [])
        for g1, g2 in (("g=5-8", "g=1-2"), ("g=5-8", "g=3-4")):
            v1 = [r["a"][IK[3]] for r in rows if r["grp"] == g1]
            v2 = [r["a"][IK[3]] for r in rows if r["grp"] == g2]
            t = tost(v1, v2, (0.02, 0.03, 0.05))
            ts = tost(v1, v2, (0.05, 0.10), share=True)
            if t:
                L.append("  fast refire %s, %s vs %s, median ratio at +3: diff %+.3f, 90%% CI %+.3f to %+.3f | equivalent within 0.02: %s, 0.03: %s, 0.05: %s"
                         % (idx, g2, g1, t["diff"], t["lo90"], t["hi90"], t["equiv"][0.02], t["equiv"][0.03], t["equiv"][0.05]))
                tost_rows.append({"analysis": "fast refire", "index": idx, "contrast": g2 + " vs " + g1, "type": "median ratio +3", "diff": round(t["diff"], 4), "lo90": round(t["lo90"], 4), "hi90": round(t["hi90"], 4),
                                  "eq_0.02": t["equiv"][0.02], "eq_0.03": t["equiv"][0.03], "eq_0.05": t["equiv"][0.05]})
            if ts:
                L.append("  fast refire %s, %s vs %s, share below 0.90 at +3: diff %+.1f pp, 90%% CI %+.1f to %+.1f | equivalent within 5 pp: %s, 10 pp: %s"
                         % (idx, g2, g1, 100 * ts["diff"], 100 * ts["lo90"], 100 * ts["hi90"], ts["equiv"][0.05], ts["equiv"][0.10]))
                tost_rows.append({"analysis": "fast refire", "index": idx, "contrast": g2 + " vs " + g1, "type": "share <0.90 +3 (pp)", "diff": round(100 * ts["diff"], 2), "lo90": round(100 * ts["lo90"], 2), "hi90": round(100 * ts["hi90"], 2),
                                  "eq_0.05": ts["equiv"][0.05], "eq_0.10": ts["equiv"][0.10]})
    tabs["C_equivalence"] = tost_rows
    L.append("")
    # D ---------------------------------------------------------------
    L.append("D. CLUSTERING AND LEAVE-ONE-WILAYA-OUT (%s)" % MAIN)
    if len(J) >= 60:
        full = key_stats(J)
        plo, phi = boot_ci(J, cluster=False, seed=21)
        clo, chi = boot_ci(J, cluster=True, seed=22)
        nclus = len(set(r["cluster"] for r in J))
        L.append("  patches %d, fire events (wilaya x year) %d" % (len(J), nclus))
        dtab = []
        for i, nm in enumerate(KEY_NAMES):
            L.append("  %-42s %+.3f | patch bootstrap %+.3f to %+.3f | event-cluster bootstrap %+.3f to %+.3f" % (nm, full[i], plo[i], phi[i], clo[i], chi[i]))
            dtab.append({"statistic": nm, "estimate": round(float(full[i]), 4), "patch_lo": round(float(plo[i]), 4), "patch_hi": round(float(phi[i]), 4),
                         "cluster_lo": round(float(clo[i]), 4), "cluster_hi": round(float(chi[i]), 4)})
        tabs["D_cluster_bootstrap"] = dtab
        L.append("  leave-one-wilaya-out (statistic when that wilaya is removed):")
        ltab = []
        for w_ in sorted(set(r["wilaya"] for r in J)):
            sub = [r for r in J if r["wilaya"] != w_]
            ks = key_stats(sub)
            L.append("    without %-11s (n=%4d): %s" % (w_, len(sub), " | ".join("%s %+.3f" % (nm.split(" ")[0] + " " + nm.split(" ", 1)[1][:14], v) for nm, v in zip(KEY_NAMES, ks))))
            d = {"left_out": w_, "patches": len(sub)}
            d.update({nm: round(float(v), 4) for nm, v in zip(KEY_NAMES, ks)})
            ltab.append(d)
        tabs["D_leave_one_wilaya_out"] = ltab
    L.append("")
    # E ---------------------------------------------------------------
    L.append("E. FIXED PANEL: fires with five years of follow-up (fire year <= 2020), %s" % MAIN)
    Jp = [r for r in J if r["year"] <= 2020]
    if len(Jp) >= 40:
        L.append("  patches %d" % len(Jp))
        for idx, field in (("NDVI", "aN"), ("NBR", "aB")):
            for g in ("n=1", "n=2", "n=3+"):
                M = np.array([r[field] for r in Jp if r["n"] == g])
                if len(M) >= 5:
                    km, nd = E.km_patches(M, 0.9)
                    L.append("  %s %s (n=%d): median +1..+5 %s | share below 0.90 at +3 %.0f%%, at +5 %.0f%% | KM recovery +3 %.0f%%, +5 %.0f%%"
                             % (idx, g, len(M), [round(float(np.nanmedian(M[:, IK[k]])), 3) for k in range(1, 6)], 100 * share_below(M, 3, 0.9), 100 * share_below(M, 5, 0.9), 100 * km[3], 100 * km[5]))
        sv = np.array([r["sev"] for r in Jp])
        edges = np.quantile(sv, np.linspace(0, 1, 9))
        top = [r for r in Jp if r["sev"] >= edges[7]]
        MB = np.array([r["aB"] for r in top]); MN = np.array([r["aN"] for r in top])
        L.append("  most severe eighth in the fixed panel (n=%d, severity >= %.2f): NBR median +3 %.3f, +5 %.3f; share below 0.90 at +3 %.0f%%, at +5 %.0f%%; NDVI median +3 %.3f, +5 %.3f"
                 % (len(top), edges[7], np.nanmedian(MB[:, IK[3]]), np.nanmedian(MB[:, IK[5]]), 100 * share_below(MB, 3, 0.9), 100 * share_below(MB, 5, 0.9),
                    np.nanmedian(MN[:, IK[3]]), np.nanmedian(MN[:, IK[5]])))
    L.append("")
    # F ---------------------------------------------------------------
    L.append("F. INDEPENDENT SEVERITY: immediate dNBR from composites bracketing the burn date (%s baseline)" % MAIN)
    Jd = [r for r in J if not np.isnan(r["sevd"])]
    fig_dose = None
    if len(Jd) >= 60:
        rho, n = spearman([r["sev"] for r in Jd], [r["sevd"] for r in Jd])
        rho2, _ = spearman([r["sev"] for r in Jd], [r["sevr"] for r in Jd])
        L.append("  patches with valid independent severity: %d of %d" % (len(Jd), len(J)))
        sd = np.array([r["sevd"] for r in Jd])
        L.append("  dNBR (control-adjusted): median %.3f, quartiles %.3f / %.3f, 90th percentile %.3f" % (np.median(sd), *np.percentile(sd, [25, 75]), np.percentile(sd, 90)))
        L.append("  Spearman rho between old severity (1 - NBR ratio at +1) and independent dNBR: %.2f (n=%d); with RdNBR: %.2f" % (rho, n, rho2))
        rowsd = [dict(r, sev=r["sevd"]) for r in Jd]
        dt = V.dose_table(rowsd)
        tabs["F_dose_table_dNBR"] = dt
        L.append("  dose-response by independent severity (8 equal-count bins; severity = control-adjusted dNBR):")
        for r in dt:
            L.append("    bin %d dNBR %.2f-%.2f (%d patches): NDVI +3 %.3f, +5 %.3f | NBR +3 %.3f, +5 %.3f, <0.90 at +3: %.0f%%, KM3 %.0f%%"
                     % (r["bin"], r["sev_lo"], r["sev_hi"], r["patches"], r["NDVI_k3"], r["NDVI_k5"], r["NBR_k3"], r["NBR_k5"], r["NBR_below90_k3_pct"], r["NBR_KM3_pct"]))
        grid = [float(np.quantile(sd, q)) for q in (0.10, 0.30, 0.50, 0.70, 0.90, 0.97)]
        keep = V.SEV_GRID
        V.SEV_GRID = grid
        for sev_name, fld in (("dNBR", "sevd"), ("RdNBR", "sevr")):
            rr = [dict(r, sev=r[fld]) for r in Jd if not np.isnan(r[fld])]
            if fld == "sevr":
                sg = np.array([r["sev"] for r in rr])
                V.SEV_GRID = [float(np.quantile(sg, q)) for q in (0.10, 0.30, 0.50, 0.70, 0.90, 0.97)]
            for outcome, label in (("aN", "NDVI"), ("aB", "NBR")):
                for k in (3, 5):
                    res = V.fit_predict(rr, outcome, k, nboot=300)
                    if res is None:
                        continue
                    L.append("  regression of %s ratio at +%d on %s (n=%d): severity %+.3f (%+.3f to %+.3f), severity^2 %+.3f (%+.3f to %+.3f)"
                             % (label, k, sev_name, res["n"], res["beta"][1], res["lo"][1], res["hi"][1], res["beta"][2], res["lo"][2], res["hi"][2]))
                    if k == 3:
                        L.append("      predicted at %s quantiles 10/30/50/70/90/97%% (%s): %s" % (sev_name, ", ".join("%.2f" % g for g in V.SEV_GRID),
                                 " / ".join("%.3f" % res["pred"][("other", s)] for s in V.SEV_GRID)))
                        L.append("      2021 term %+.3f (%+.3f to %+.3f), severity x 2021 %+.3f (%+.3f to %+.3f)" % (res["beta"][3], res["lo"][3], res["hi"][3], res["beta"][4], res["lo"][4], res["hi"][4]))
        V.SEV_GRID = keep
        fig_dose = dt
    else:
        L.append("  independent severity not available (run without --no-dnbr or too few patches)")
    L += ["", "LIMITS",
          "  - Sensitivity runs change one choice at a time on the same patches/fire inventory; they cannot cure omission of small fires (MCD64A1) or the 2020 land-cover mask itself.",
          "  - B3 (and 'ge2008') use fires from 2008 only: compare them with B2_ge2008, not with B2.",
          "  - Independent severity is MODIS 250 m with 16-day composites: the pre and post composites can be up to 32 days from the burn date, smoke/cloud can affect the post composite, and the MCD64A1 burn day has a few days of uncertainty.",
          "    It removes the shared-index and early-recovery problem, not the coarse resolution.  Landsat/Sentinel-2 dNBR on a sample would be the next step.",
          "  - Event-cluster bootstrap treats wilaya x fire-year as the cluster; it is conservative for separate fires in one wilaya-year and optimistic for one fire crossing wilayas.",
          "  - TOST: 'equivalent within delta' is a statement about the chosen delta, which is a judgement (ratio units: 0.02 = 2% of the pre-fire level).",
          "  - Fast-refire contrasts use the original baseline of script 23."]
    return L, tabs, J_by, fig_dose


def make_figures(J_by, tabs, fig_dose, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sens = tabs.get("A_sensitivity", [])
    if sens:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
        names = [t["config"] for t in sens]
        for ax, key, ttl in ((axs[0], "diff n2-n1 NBR+3", "NBR ratio +3: second vs first fire"), (axs[1], "pred NBR+3 at sev 0.60", "Predicted NBR ratio +3 at severity 0.60")):
            vals = [t.get(key, np.nan) if t.get(key, "") != "" else np.nan for t in sens]
            ax.barh(range(len(names)), vals, color="#2c6e49")
            ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
            ax.invert_yaxis(); ax.set_title(ttl, fontsize=10)
            ax.axvline(0 if "diff" in key else 1, color="k", lw=0.6)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_sensitivity.png"), dpi=200); plt.close(fig)
    if fig_dose:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        x = [(r["sev_lo"] + r["sev_hi"]) / 2 for r in fig_dose]
        ax.plot(x, [r["NBR_k3"] for r in fig_dose], "o-", color="#c0504d", label="NBR +3")
        ax.plot(x, [r["NDVI_k3"] for r in fig_dose], "s--", color="#2c6e49", label="NDVI +3")
        ax.axhline(0.9, color="k", lw=0.6, ls=":"); ax.axhline(1, color="k", lw=0.6)
        ax.set_xlabel("Independent severity (control-adjusted dNBR)"); ax.set_ylabel("Median ratio to baseline at +3")
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_dose_independent_severity.png"), dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(8)
    # 1. immediate dNBR on a synthetic stack
    starts = np.arange(1, 366, 16)
    h = w = 20
    stack = np.full((len(starts), h, w), 0.5, np.float32)
    d = np.full((h, w), 200.0)
    post_idx = np.where(starts > 200)[0][0]
    stack[post_idx:, :, :] = 0.2
    dn, rd = immediate_dnbr(stack, starts, d)
    assert np.allclose(dn, 0.3, atol=1e-5), dn[0, 0]
    assert np.allclose(rd, 0.3 / np.sqrt(0.5), atol=1e-4)
    d2 = d.copy(); d2[0, 0] = 5.0          # burned in January: no composite ending before day 5 -> NaN
    dn2, _ = immediate_dnbr(stack, starts, d2)
    assert np.isnan(dn2[0, 0]) and not np.isnan(dn2[1, 1])
    # 2. events_cfg with a first-year dip and a fire-year baseline contamination
    years = list(range(2003, 2026))
    hh = ww = 150
    base0 = rng.uniform(0.5, 0.8, (hh, ww))
    P = np.stack([base0 * (1 + rng.normal(0, 0.02, (hh, ww))) for _ in years]).astype("float32")
    burn = {y: np.zeros((hh, ww), bool) for y in FIRE_YEARS}
    natural = np.ones((hh, ww), bool)
    cls = (rng.random((hh, ww)) < 0.5).astype(int)
    elev = rng.uniform(0, 600, (hh, ww)).astype("float32")
    dnbr = {}
    for yr in (2010, 2014, 2018):
        arr = np.zeros((hh, ww), np.float32); arr[:] = np.nan
        for i in range(25):
            r = 5 + (i // 5) * 28; c = 5 + (i % 5) * 28 + (yr - 2010) // 4 * 3
            sev = rng.uniform(0.05, 0.7)
            burn[yr][r:r + 6, c:c + 6] = True
            for t, y in enumerate(years):
                if y >= yr:
                    P[t, r:r + 6, c:c + 6] *= 1 - sev * 0.8 * np.exp(-0.7 * (y - yr)) * (1 if y > yr else 0.3)
            arr[r:r + 6, c:c + 6] = sev
        # controls: small seasonal noise
        m = np.isnan(arr); arr[m] = rng.normal(0.0, 0.02, m.sum())
        dnbr[yr] = (arr, arr / 0.7)
    r1 = events_cfg(P, years, burn, natural, cls, elev, 3, 0, 2, 0, dn=dnbr)
    r2 = events_cfg(P, years, burn, natural, cls, elev, 3, -1, 2, 0, dn=dnbr)
    r3 = events_cfg(P, years, burn, natural, cls, elev, 5, -1, 2, 2008, dn=dnbr)
    r4 = events_cfg(P, years, burn, natural, cls, elev, 3, -1, 8, 2015, dn=dnbr)
    print("patches: B1 %d, B2 %d, B3 %d, B2 buffer8 ge2015 %d" % (len(r1), len(r2), len(r3), len(r4)))
    assert len(r1) >= 50 and len(r2) >= 50 and len(r3) >= 50 and 0 < len(r4) < len(r2)
    # B1 baseline contaminated by the fire-year dip (0.3 of the dip) -> recovery looks faster than with B2
    m1 = np.nanmedian([r["a"][IK[3]] for r in r1]); m2 = np.nanmedian([r["a"][IK[3]] for r in r2])
    print("median ratio +3: B1 %.4f, B2 %.4f" % (m1, m2))
    assert m1 > m2, "B2 should not be faster than B1"
    sd = np.array([r["sevd"] for r in r2]); assert np.sum(~np.isnan(sd)) > 40
    s_old = np.array([1 - r["a"][IK[1]] for r in r2])
    rho, n = spearman(s_old, sd)
    print("Spearman old vs independent severity: %.2f (n=%d)" % (rho, n))
    assert rho > 0.5
    # 3. joint statistics, cluster bootstrap, LOWO, TOST
    for r in r2:
        r["wilaya"] = "T%d" % (r["label"] % 3)
    J = join2(r2, r2)
    ks = key_stats(J)
    print("key stats:", dict(zip(KEY_NAMES, np.round(ks, 3))))
    lo, hi = boot_ci(J, nboot=60, cluster=True)
    assert np.all((lo <= hi) | np.isnan(lo))
    t = tost([r["aB"][IK[3]] for r in J if r["n"] == "n=1"], [r["aB"][IK[3]] + 0.001 for r in J if r["n"] == "n=1"], (0.02, 0.05), nboot=200)
    assert t["equiv"][0.02] and t["equiv"][0.05]
    t2 = tost(np.full(40, 1.0), np.full(40, 0.8), (0.02,), nboot=100)
    assert not t2["equiv"][0.02]
    print("SELFTEST OK")


# ----------------------------------------------------------------------------
def main():
    wil = ["Skikda", "Jijel", "Annaba", "El Tarf", "Guelma", "Souk Ahras", "Bejaia"]
    for i, a in enumerate(sys.argv):
        if a == "--wilayas" and i + 1 < len(sys.argv):
            wil = [s.strip() for s in sys.argv[i + 1].split(",") if s.strip()]
    do_placebo = "--no-placebo" not in sys.argv
    do_dnbr = "--no-dnbr" not in sys.argv
    from_cache = "--from-cache" in sys.argv
    os.makedirs(OUT_ROOT, exist_ok=True)
    E.LOGF = open(os.path.join(OUT_ROOT, "run_log_%s.txt" % datetime.datetime.now().strftime("%H%M%S")), "w", encoding="utf-8")
    log("started", datetime.datetime.now().isoformat(timespec="seconds"), "wilayas:", wil, "placebo:", do_placebo, "dNBR:", do_dnbr)
    if E.gdal is None:
        raise SystemExit("GDAL not found in this Python.")
    R.alias_loader()
    import pickle
    cache_path = os.path.join(OUT_ROOT, "POOLED", "cache_rows.pkl")
    os.makedirs(os.path.join(OUT_ROOT, "POOLED"), exist_ok=True)
    if from_cache:
        with open(cache_path, "rb") as fh:
            cfg_rows, placebo, fast, done = pickle.load(fh)
        log("loaded cache", cache_path)
    else:
        LAST = {}
        orig_warp = E.warp_window

        def rec_warp(src, gt, proj, x0, y0, w, h, alg, dtype, dst_nodata=None):
            LAST["win"] = (x0, y0, w, h)
            return orig_warp(src, gt, proj, x0, y0, w, h, alg, dtype, dst_nodata)
        E.warp_window = rec_warp
        ref = None
        for y in NDVI_YEARS:
            fs = sorted(glob.glob(os.path.join(E.MODIS_ROOT, str(y), "MYD13Q1_A%d*_aligned_12bands.vrt" % y)))
            if fs:
                ref = fs[0]
                break
        ds = E.gdal.Open(ref)
        gt, proj, W, H = ds.GetGeoTransform(), ds.GetProjection(), ds.RasterXSize, ds.RasterYSize
        ds = None
        cfg_rows = {name: {"NDVI": [], "NBR": []} for name, _ in CONFIGS}
        placebo = {"NDVI": {"real": [], "pseudo": []}, "NBR": {"real": [], "pseudo": []}}
        fast = {"NDVI": [], "NBR": []}
        done = []
        for name in wil:
            try:
                reg = E.prepare_wilaya(name, gt, proj, W, H)
            except Exception as ex:
                log("[%s] FAILED: %s" % (name, ex))
                continue
            done.append(name)
            win = LAST.get("win")
            dn = None
            if do_dnbr:
                try:
                    log("[%s] building immediate dNBR (window %s)" % (name, win))
                    dn = build_dn(reg, gt, proj, win)
                except Exception as ex:
                    import traceback
                    log("[%s] dNBR failed: %s\n%s" % (name, ex, traceback.format_exc()))
                    dn = None
            for cname, cfg in CONFIGS:
                for idx, P in (("NDVI", reg["Pn"]), ("NBR", reg["Pb"])):
                    rows = events_cfg(P, NDVI_YEARS, reg["burn"], reg["natural"], reg["cls"], reg["elev"], dn=dn if (cname == MAIN and idx == "NBR") else None, **cfg)
                    for r in rows:
                        r["wilaya"] = name
                    cfg_rows[cname][idx].extend(rows)
                log("[%s] %s: NDVI patches %d, NBR patches %d" % (name, cname, sum(1 for r in cfg_rows[cname]["NDVI"] if r["wilaya"] == name), sum(1 for r in cfg_rows[cname]["NBR"] if r["wilaya"] == name)))
            for idx, P in (("NDVI", reg["Pn"]), ("NBR", reg["Pb"])):
                rows = N.fast_pairs(P, NDVI_YEARS, reg["burn"], reg["natural"], reg["cls"], reg["elev"])
                for r in rows:
                    r["wilaya"] = name
                fast[idx].extend(rows)
                if do_placebo:
                    rows = E.analyse_region(P, NDVI_YEARS, reg["burn"], reg["natural"], reg["cls"], reg["elev"])
                    placebo[idx]["real"].extend([r["a"] for r in rows if r["kind"] == "real"])
                    placebo[idx]["pseudo"].extend([r["a"] for r in rows if r["kind"] == "pseudo"])
            del reg, dn
        for idx in placebo:
            for kk in ("real", "pseudo"):
                placebo[idx][kk] = np.array(placebo[idx][kk]) if placebo[idx][kk] else np.zeros((0, len(KS)))

        with open(cache_path, "wb") as fh:
            pickle.dump((cfg_rows, placebo, fast, done), fh)
        log("saved cache", cache_path)
    pdir = os.path.join(OUT_ROOT, "POOLED")
    os.makedirs(pdir, exist_ok=True)
    if len(cfg_rows[MAIN]["NBR"]) < 20:
        log("Too few patches; no report.")
        return
    L, tabs, J_by, fig_dose = build_report(done, cfg_rows, placebo, fast, None)
    with open(os.path.join(pdir, "ROBUSTNESS_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log("\n" + "\n".join(L))
    for key, tab in tabs.items():
        try:
            if tab:
                wcsv(os.path.join(pdir, "table_%s.csv" % key), tab)
        except Exception as ex:
            log("table", key, "failed:", ex)
    # patch table of the main configuration (with independent severity) for later analyses
    Jm = J_by.get(MAIN, [])
    def _row(r):
        d = {"wilaya": r["wilaya"], "fire_year": r["year"], "order": r["n"], "patch": r["label"], "cells": r["ncells"], "elev_m": round(r["elev"], 1),
             "severity_old": round(r["sev"], 4), "dNBR": "" if np.isnan(r["sevd"]) else round(r["sevd"], 4), "RdNBR": "" if np.isnan(r["sevr"]) else round(r["sevr"], 4)}
        for pref, key in (("NDVI", "aN"), ("NBR", "aB")):
            for k in KS:
                v = r[key][IK[k]]
                d["%s_k%+d" % (pref, k)] = "" if np.isnan(v) else round(float(v), 4)
        return d
    wcsv(os.path.join(pdir, "patches_%s.csv" % MAIN), [_row(r) for r in Jm])
    try:
        make_figures(J_by, tabs, fig_dose, pdir)
    except Exception as ex:
        log("figures failed:", ex)
    log("Done.")
    E.LOGF.close()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
