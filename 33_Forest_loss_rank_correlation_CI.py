# -*- coding: utf-8 -*-
"""
33_Forest_loss_rank_correlation_CI.py (= script 27 + patch table + cluster-bootstrap CIs of the rank correlations)
Does the loss of forest class (ESRI, stable-forest start, fires 2019-2022) depend on severity when severity is measured
INDEPENDENTLY of the recovery series?  (Script 26 showed that immediate dNBR does not predict NDVI/NBR recovery at +3/+5.)

Severity here = control-adjusted immediate dNBR (and RdNBR) from the MODIS 16-day composites that bracket the MCD64A1 burn date
(script 26).  The outcome is the excess non-tree share vs matched controls (script 24 design, ESRI classes), which comes from a
different data source than the NBR series.  The same patches are also ranked by the old severity (1 - NBR ratio at +1) for comparison.

Outputs: quintile tables at +1..+5 for dNBR and for the old severity, weighted slopes per 0.1 (dNBR: per 0.1 dNBR), a joint model
(old severity and dNBR together), rank correlations, 2021 vs other years.
Added in this version: the patch-level table (patches_forest_loss.csv) and cluster-bootstrap 95% CIs (cluster = wilaya x fire year) of the Spearman
correlations between the excess non-tree share and dNBR / RdNBR / old severity, and of the difference old - dNBR (RANK_CORRELATION_CI_report.txt).
Needs 21_* ... 27_* in the same folder.   Usage: python 33_Forest_loss_rank_correlation_CI.py [--wilayas A,B,...] [--from-table] [--selftest]
"""
import os, sys, glob, datetime, warnings, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rob26", os.path.join(HERE, "26_Robustness_review.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
V, S, N, R, E = M.V, M.S, M.N, M.R, M.E

OUT_ROOT = r"C:\Users\User25\Desktop\VEGETATION est\Forest_loss_independent_severity"
KS, NDVI_YEARS, FIRE_YEARS = E.KS, E.NDVI_YEARS, E.FIRE_YEARS
NBOOT = 600


def log(*a):
    E.log(*a)


# ----------------------------------------------------------------------------
def independent_severity(burn, natural, cls, elev, ES, dn):
    """dict (year, patch label) -> (dNBR, RdNBR) control-adjusted patch means over the stable-forest burned cells."""
    from scipy import ndimage
    h, w = natural.shape
    elev_t = N.elev_terciles(elev, natural)
    strat = cls * 3 + elev_t
    s33 = np.ones((3, 3), bool)
    cum_all = np.zeros((h, w), bool)
    for y in FIRE_YEARS:
        cum_all |= burn[y]
    ctrl_never = natural & ~E._dilate(cum_all, 2)
    out = {}
    for Y in S.FY_RANGE:
        if Y not in dn or (Y - 1) not in ES or (Y - 2) not in ES:
            continue
        start = natural & (ES[Y - 1] == 1) & (ES[Y - 2] == 1)
        burned = burn[Y] & start
        if burned.sum() < E.MIN_CELLS_PER_PATCH:
            continue
        lab, _ = ndimage.label(burn[Y], structure=s33)
        ctrl = ctrl_never & start
        res = []
        for arr in dn[Y]:
            ok = ctrl & ~np.isnan(arr)
            s = np.bincount(strat[ok], weights=arr[ok].astype(float), minlength=6)
            c = np.bincount(strat[ok], minlength=6)
            res.append(np.where(c >= E.MIN_CTRL_PER_STRATUM, s / np.maximum(c, 1), np.nan))
        for l in np.unique(lab[burned]):
            sel = burned & (lab == l)
            vals = []
            for arr, mc in zip(dn[Y], res):
                v = arr[sel] - mc[strat[sel]]
                v = v[~np.isnan(v)]
                vals.append(float(v.mean()) if len(v) >= E.MIN_CELLS_PER_PATCH else np.nan)
            out[(Y, int(l))] = tuple(vals)
    return out


def attach(recs, sev_map, wilaya):
    out = []
    for r in recs:
        k = (r["year"], r["label"])
        if k in sev_map:
            d, rd = sev_map[k]
            if not np.isnan(d):
                x = dict(r)
                x["sev_old"] = r["sev"]
                x["sevd"], x["sevr"] = d, rd
                x["wilaya"] = wilaya
                out.append(x)
    return out


def wls(X, y, w, nboot=NBOOT, seed=9):
    ok = ~np.isnan(y) & ~np.any(np.isnan(X), axis=1) & (w > 0)
    X, y, w = X[ok], y[ok], w[ok]
    if len(y) < 30:
        return None
    sw = np.sqrt(w)
    b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(y), len(y))
        bs.append(np.linalg.lstsq(X[i] * sw[i][:, None], y[i] * sw[i], rcond=None)[0])
    bs = np.array(bs)
    return b, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0), len(y)


def patch_y(recs, h):
    n = np.array([r["n"][h] for r in recs], float)
    y = np.where(n > 0, np.array([(r["obs"][h] - r["expm"][h]) / max(r["n"][h], 1) for r in recs]), np.nan)
    return y, n


def spearman(x, y):
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    return (float(stats.spearmanr(x[ok], y[ok])[0]) if ok.sum() > 10 else np.nan), int(ok.sum())


def quintiles(recs, key, h):
    v = np.array([r[key] for r in recs])
    q = np.quantile(v, np.linspace(0, 1, 6))
    out = []
    for i in range(5):
        sel = [r for r in recs if r[key] >= q[i] and (r[key] <= q[i + 1] if i == 4 else r[key] < q[i + 1])]
        out.append((i + 1, q[i], q[i + 1], S.excess(sel, h, "expm")))
    return out


def _rho(x, y):
    from scipy import stats
    ok = ~np.isnan(x) & ~np.isnan(y)
    return float(stats.spearmanr(x[ok], y[ok])[0]) if ok.sum() > 10 else np.nan


def ci_from_arrays(cl, sev, ys, nboot=1000, seed=33):
    """sev: dict name -> array; ys: dict h -> excess array. Cluster bootstrap of Spearman rho and of rho(old) - rho(dNBR)."""
    rng = np.random.default_rng(seed)
    uc = np.unique(cl)
    mem = {c: np.nonzero(cl == c)[0] for c in uc}
    out, L = [], []
    draws = [np.concatenate([mem[c] for c in rng.choice(uc, len(uc), replace=True)]) for _ in range(nboot)]
    L.append("Spearman rank correlation of the patch-level excess non-tree share with severity; 95%% cluster-bootstrap CI (%d clusters = wilaya x fire year, %d resamples)" % (len(uc), nboot))
    for h in range(1, 6):
        y = ys[h]
        row = {"horizon": h}
        txt = []
        est, bs = {}, {}
        for nm in ("dNBR", "RdNBR", "old"):
            est[nm] = _rho(sev[nm], y)
            bs[nm] = np.array([_rho(sev[nm][ii], y[ii]) for ii in draws])
            lo, hi = np.nanpercentile(bs[nm], [2.5, 97.5])
            row[nm] = round(est[nm], 3); row[nm + "_lo"] = round(float(lo), 3); row[nm + "_hi"] = round(float(hi), 3)
            txt.append("%s %+.2f (%+.2f to %+.2f)" % (nm, est[nm], lo, hi))
        dd = bs["old"] - bs["dNBR"]
        lo, hi = np.nanpercentile(dd, [2.5, 97.5])
        row["diff_old_minus_dNBR"] = round(est["old"] - est["dNBR"], 3); row["diff_lo"] = round(float(lo), 3); row["diff_hi"] = round(float(hi), 3)
        txt.append("old - dNBR %+.2f (%+.2f to %+.2f)" % (est["old"] - est["dNBR"], lo, hi))
        ok = ~np.isnan(y)
        L.append("  +%d (n=%d): %s" % (h, ok.sum(), " | ".join(txt)))
        out.append(row)
    return L, out


def dump_and_ci(recs, pdir, nboot=1000):
    rows = []
    ys = {}
    for h in range(1, 6):
        ys[h], _ = patch_y(recs, h)
    for i, r in enumerate(recs):
        d = {"wilaya": r["wilaya"], "year": r["year"], "label": r["label"], "dNBR": r["sevd"], "RdNBR": r["sevr"], "sev_old": r["sev_old"]}
        for h in range(1, 6):
            d["excess_h%d" % h] = "" if np.isnan(ys[h][i]) else round(float(ys[h][i]), 4)
        rows.append(d)
    M.wcsv(os.path.join(pdir, "patches_forest_loss.csv"), rows)
    cl = np.array(["%s_%s" % (r["wilaya"], r["year"]) for r in recs])
    sev = {"dNBR": np.array([r["sevd"] for r in recs], float), "RdNBR": np.array([r["sevr"] for r in recs], float), "old": np.array([r["sev_old"] for r in recs], float)}
    L, out = ci_from_arrays(cl, sev, ys, nboot)
    M.wcsv(os.path.join(pdir, "table_A2_rank_correlation_CI.csv"), out)
    with open(os.path.join(pdir, "RANK_CORRELATION_CI_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log("\n" + "\n".join(L))


def from_table(pdir, nboot=1000):
    import csv
    rows = list(csv.DictReader(open(os.path.join(pdir, "patches_forest_loss.csv"), encoding="utf-8-sig")))
    f = lambda x: float(x) if x not in ("", None) else np.nan
    cl = np.array(["%s_%s" % (r["wilaya"], r["year"]) for r in rows])
    sev = {"dNBR": np.array([f(r["dNBR"]) for r in rows]), "RdNBR": np.array([f(r["RdNBR"]) for r in rows]), "old": np.array([f(r["sev_old"]) for r in rows])}
    ys = {h: np.array([f(r["excess_h%d" % h]) for r in rows]) for h in range(1, 6)}
    L, out = ci_from_arrays(cl, sev, ys, nboot)
    open(os.path.join(pdir, "RANK_CORRELATION_CI_report.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def build_report(recs, wil):
    L = ["FOREST-CLASS LOSS vs INDEPENDENT SEVERITY (%s)  wilayas: %s" % (datetime.date.today(), ", ".join(wil)), ""]
    tabs = {}
    L.append("Patches (stable-forest start, fires 2019-2022) with independent severity: %d" % len(recs))
    sd = np.array([r["sevd"] for r in recs]); so = np.array([r["sev_old"] for r in recs])
    L.append("dNBR (control-adjusted): median %.3f, quartiles %.3f / %.3f, 90th percentile %.3f | old severity median %.3f" % (np.median(sd), *np.percentile(sd, [25, 75]), np.percentile(sd, 90), np.nanmedian(so)))
    rho, n = spearman(so, sd)
    L.append("Spearman rho old severity vs dNBR: %.2f (n=%d)" % (rho, n))
    L.append("")
    L.append("A. Rank correlation of patch-level excess non-tree share with severity")
    arow = []
    for h in range(1, 6):
        y, nn = patch_y(recs, h)
        r1, n1 = spearman(sd, y); r2, n2 = spearman(so, y); r3, _ = spearman([r["sevr"] for r in recs], y)
        L.append("  +%d: dNBR %+.2f | RdNBR %+.2f | old severity %+.2f   (n=%d patches)" % (h, r1, r3, r2, n1))
        arow.append({"horizon": h, "rho_dNBR": round(r1, 3), "rho_RdNBR": round(r3, 3), "rho_old": round(r2, 3), "patches": n1})
    tabs["A_rank_correlation"] = arow
    L.append("")
    L.append("B. Excess non-tree share by severity quintile (matched controls)")
    brow = []
    for key, lab in (("sevd", "independent dNBR"), ("sev_old", "old severity (1 - NBR ratio at +1)")):
        for h in (1, 2, 3, 4, 5):
            L.append(" %s, horizon +%d:" % (lab, h))
            for i, lo, hi, rr in quintiles(recs, key, h):
                L.append("     quintile %d (%.2f to %.2f): %s" % (i, lo, hi, S.fmt(rr)))
                if rr:
                    brow.append({"severity": lab, "horizon": h, "quintile": i, "sev_lo": round(lo, 3), "sev_hi": round(hi, 3),
                                 **{k: round(v, 2) if isinstance(v, float) else v for k, v in rr.items()}})
    tabs["B_quintiles"] = brow
    L.append("")
    L.append("C. Weighted slope of the excess on severity (per +0.1 of the severity measure, pp) and joint model")
    crow = []
    for h in (1, 2, 3, 4, 5):
        y, nn = patch_y(recs, h)
        for key, lab in (("sevd", "dNBR"), ("sev_old", "old severity")):
            X = np.column_stack([np.ones(len(recs)), [r[key] for r in recs]])
            fit = wls(X, y, nn)
            if fit:
                b, lo, hi, m = fit
                L.append("  +%d, %-12s: %+.1f pp per 0.1 (95%% CI %+.1f to %+.1f), patches %d" % (h, lab, 1000 * b[1], 1000 * lo[1], 1000 * hi[1], m))
                crow.append({"horizon": h, "severity": lab, "pp_per_0.1": round(1000 * b[1], 2), "lo": round(1000 * lo[1], 2), "hi": round(1000 * hi[1], 2), "patches": m})
        X = np.column_stack([np.ones(len(recs)), [r["sev_old"] for r in recs], [r["sevd"] for r in recs]])
        fit = wls(X, y, nn)
        if fit:
            b, lo, hi, m = fit
            L.append("  +%d, joint model: old severity %+.1f pp per 0.1 (%+.1f to %+.1f) | dNBR %+.1f pp per 0.1 (%+.1f to %+.1f)"
                     % (h, 1000 * b[1], 1000 * lo[1], 1000 * hi[1], 1000 * b[2], 1000 * lo[2], 1000 * hi[2]))
            crow.append({"horizon": h, "severity": "joint: old", "pp_per_0.1": round(1000 * b[1], 2), "lo": round(1000 * lo[1], 2), "hi": round(1000 * hi[1], 2), "patches": m})
            crow.append({"horizon": h, "severity": "joint: dNBR", "pp_per_0.1": round(1000 * b[2], 2), "lo": round(1000 * lo[2], 2), "hi": round(1000 * hi[2], 2), "patches": m})
    tabs["C_slopes"] = crow
    L.append("")
    L.append("D. Fires of 2021 versus other years")
    for nm, test in (("2021", lambda r: r["year"] == 2021), ("other years", lambda r: r["year"] != 2021)):
        sub = [r for r in recs if test(r)]
        if sub:
            L.append("  %s: patches %d, dNBR median %.3f | horizon +3: %s" % (nm, len(sub), np.median([r["sevd"] for r in sub]), S.fmt(S.excess(sub, 3, "expm"))))
    L += ["", "LIMITS",
          "  - dNBR is MODIS 250 m with 16-day composites; measurement error attenuates slopes. The comparison with the old severity on the same patches is the informative contrast.",
          "  - The old severity includes the early recovery response (shared index with the NBR outcomes) and a persistence of site deficits; ESRI classes are a different source but modelled.",
          "  - Patch-bootstrap CIs ignore spatial clustering. Only fires 2019-2022 (ESRI design); +4/+5 exist for fewer patches.",
          "  - Severity is averaged over the stable-forest burned cells of each patch."]
    return L, tabs


# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(31)
    years = list(range(2003, 2026))
    h = w = 160
    base0 = rng.uniform(0.5, 0.8, (h, w))
    Pn = np.stack([base0 * (1 + rng.normal(0, 0.02, (h, w))) for _ in years]).astype("float32")
    Pb = Pn.copy()
    burn = {y: np.zeros((h, w), bool) for y in FIRE_YEARS}
    natural = np.ones((h, w), bool)
    cls = np.zeros((h, w), int)
    elev = rng.uniform(0, 600, (h, w)).astype("float32")
    ES = {}
    for y in range(2017, 2026):
        a = np.ones((h, w), np.uint8)
        a[rng.random((h, w)) < 0.03] = 2
        ES[y] = a
    dnb = np.full((h, w), np.nan, np.float32)
    dnb[:] = rng.normal(0, 0.02, (h, w))
    k = 0
    for i in range(5):
        for j in range(8):
            r0, c0 = 8 + i * 30, 8 + j * 19
            sev = 0.1 + 0.6 * (k % 5) / 4.0
            k += 1
            sl = (slice(r0, r0 + 12), slice(c0, c0 + 12))
            burn[2020][sl] = True
            dnb[sl] = sev
            blk = np.zeros((h, w), bool); blk[sl] = rng.random((12, 12)) < sev
            for y in range(2021, 2026):
                ES[y][blk] = 2
            for t, y in enumerate(years):
                if y >= 2020:
                    Pb[t][sl] *= 1 - 0.6 * sev * np.exp(-0.7 * (y - 2020))
    dn = {2020: (dnb, dnb / 0.7)}
    recs = S.analyse_region(burn, natural, cls, elev, ES, Pn, Pb, years, DW=None)
    sm = independent_severity(burn, natural, cls, elev, ES, dn)
    rr = attach(recs, sm, "T")
    print("patches %d with independent severity %d" % (len(recs), len(rr)))
    assert len(rr) >= 30
    q = quintiles(rr, "sevd", 3)
    print("excess at +3 by dNBR quintile:", [round(x[3]["excess_pp"], 1) if x[3] else None for x in q])
    assert q[-1][3]["excess_pp"] > q[0][3]["excess_pp"] + 10
    L, tabs = build_report(rr, ["test"])
    print("\n".join(L[:10]))
    import tempfile
    td = tempfile.mkdtemp()
    for i, r in enumerate(rr):
        r["year"] = 2019 + i % 4
    dump_and_ci(rr, td, nboot=200)
    from_table(td, nboot=100)
    print("SELFTEST OK")


def main():
    wil = ["Skikda", "Jijel", "Annaba", "El Tarf", "Guelma", "Souk Ahras", "Bejaia"]
    for i, a in enumerate(sys.argv):
        if a == "--wilayas" and i + 1 < len(sys.argv):
            wil = [s.strip() for s in sys.argv[i + 1].split(",") if s.strip()]
    os.makedirs(OUT_ROOT, exist_ok=True)
    E.LOGF = open(os.path.join(OUT_ROOT, "run_log_%s.txt" % datetime.datetime.now().strftime("%H%M%S")), "w", encoding="utf-8")
    log("started", datetime.datetime.now().isoformat(timespec="seconds"), "wilayas:", wil)
    if E.gdal is None:
        raise SystemExit("GDAL not found in this Python.")
    R.alias_loader()
    orig_warp = E.warp_window

    def rec_warp(src, gt, proj, x0, y0, w, h, alg, dtype, dst_nodata=None):
        N.LAST["win"] = (x0, y0, w, h)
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
    allrecs, done = [], []
    for name in wil:
        try:
            reg = E.prepare_wilaya(name, gt, proj, W, H)
        except Exception as ex:
            log("[%s] FAILED: %s" % (name, ex))
            continue
        win = N.LAST.get("win")
        try:
            dn = M.build_dn(reg, gt, proj, win)
            ES = N.read_esri(gt, proj, win)
            S.DWV = None
            recs = S.analyse_region(reg["burn"], reg["natural"], reg["cls"], reg["elev"], ES, reg["Pn"], reg["Pb"], NDVI_YEARS, DW=None)
            sm = independent_severity(reg["burn"], reg["natural"], reg["cls"], reg["elev"], ES, dn)
            rr = attach(recs, sm, name)
            allrecs.extend(rr)
            done.append(name)
            log("[%s] ESRI patches %d, with independent severity %d" % (name, len(recs), len(rr)))
        except Exception as ex:
            import traceback
            log("[%s] failed: %s\n%s" % (name, ex, traceback.format_exc()))
        del reg
    pdir = os.path.join(OUT_ROOT, "POOLED")
    os.makedirs(pdir, exist_ok=True)
    if len(allrecs) < 60:
        log("Too few patches (%d); no report." % len(allrecs))
        return
    L, tabs = build_report(allrecs, done)
    try:
        dump_and_ci(allrecs, pdir)
    except Exception as ex:
        import traceback
        log("CI step failed:", ex, traceback.format_exc())
    with open(os.path.join(pdir, "FOREST_LOSS_INDEPENDENT_SEVERITY_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log("\n" + "\n".join(L))
    for key, tab in tabs.items():
        try:
            if tab:
                M.wcsv(os.path.join(pdir, "table_%s.csv" % key), tab)
        except Exception as ex:
            log("table", key, "failed:", ex)
    log("Done.")
    E.LOGF.close()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--from-table" in sys.argv:
        from_table(os.path.join(OUT_ROOT, "POOLED"))
    else:
        main()
