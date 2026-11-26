# -*- coding: utf-8 -*-
"""
28_Climate_drought_drivers.py
What explains the recovery tail?  Adds post-fire climate (rainfall and drought of years +1..+3) to the patch table of script 26
(Robustness_review\\POOLED\\patches_B2.csv, main configuration B2) and asks:

  1  Does post-fire drought slow recovery (NBR/NDVI ratio at +2, +3, +5; share below 0.90)?
  2  Does drought interact with the independent severity (dNBR)?  (severity x drought)
  3  Relative importance of four groups of factors (Shapley decomposition of R2, cluster-bootstrap CI):
       Severity   = independent dNBR
       Climate    = rainfall z-score of years +1,+2 (CHIRPS) and climatic water deficit anomaly (mm) (TerraClimate)
       Recurrence = fire order (2, 3+)
       Site       = elevation, log patch size, mean annual rainfall
  4  Drought tercile x severity tercile table (median ratio and share below 0.90 at +3)

Climate sources (all in D:\\DATA ALG_CLIP): CHIRPS monthly (06_Climate_CHIRPS), TerraClimate annual files (14_Climate_TerraClimate: ppt, def,
vpd, PDSI).  Climatology 1991-2020 at the patch centroid.  Anomalies are z-scores of the calendar-year totals.

Phase 1 (needs GDAL, a few minutes): patch centroids (from the burned-area labels, as in script 26) and climate sampling -> patch_climate.csv.
Phase 2 (no GDAL): statistics and figure from patch_climate.csv and patches_B2.csv.   --from-table skips phase 1.
Needs 21_* ... 26_* in the same folder.   Usage: python 28_Climate_drought_drivers.py [--wilayas A,B,...] [--from-table] [--selftest]
"""
import os, sys, glob, csv, math, datetime, warnings, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = r"C:\Users\User25\Desktop\VEGETATION est\Climate_drought_drivers"
PATCH_CSV = r"C:\Users\User25\Desktop\VEGETATION est\Robustness_review\POOLED\patches_B2.csv"
CHIRPS_DIR = r"D:\DATA ALG_CLIP\06_Climate_CHIRPS"
TERRA_DIR = r"D:\DATA ALG_CLIP\14_Climate_TerraClimate"
CLIM0, CLIM1 = 1991, 2020
LAST_YEAR = 2025
NBOOT = 300
GROUPS = ["Severity (dNBR)", "Climate", "Recurrence", "Site"]
LOGF = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOGF:
        LOGF.write(s + "\n")
        LOGF.flush()


def load_pipeline():
    spec = importlib.util.spec_from_file_location("rob26", os.path.join(HERE, "26_Robustness_review.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    return M


def wcsv(path, rows):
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


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def fnum(x):
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return np.nan


# ----------------------------------------------------------------------------
# phase 1: centroids and climate sampling
# ----------------------------------------------------------------------------
def sample_arr(arr, gt, lon, lat, max_r=1):
    """arr (nb,h,w) with NaN; value at each point.  A NaN cell (e.g. coastal cell outside a land mask) is filled with the mean of the
    valid cells in a growing window (3x3, 5x5, ... up to radius max_r).  -> (nb, npts)"""
    nb, h, w = arr.shape
    col = np.clip(np.floor((lon - gt[0]) / gt[1]).astype(int), 0, w - 1)
    row = np.clip(np.floor((lat - gt[3]) / gt[5]).astype(int), 0, h - 1)
    out = arr[:, row, col].astype(float)
    for r in range(1, max_r + 1):
        bad = np.isnan(out)
        if not bad.any():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros_like(out)
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                rr = np.clip(row + dr, 0, h - 1)
                cc = np.clip(col + dc, 0, w - 1)
                v = arr[:, rr, cc]
                ok = ~np.isnan(v)
                acc += np.where(ok, v, 0.0)
                cnt += ok
        with np.errstate(invalid="ignore", divide="ignore"):
            nb_mean = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
        out = np.where(bad, nb_mean, out)
    return out


def read_stack(gdal, path, lo=None, hi=None, var=None):
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("cannot open " + path)
    if ds.RasterCount == 0:
        subs = ds.GetSubDatasets()
        if not subs:
            raise RuntimeError("no raster bands or subdatasets in " + path)
        pick = None
        if var:
            for nm, desc in subs:
                if nm.lower().endswith(":" + var.lower()) or nm.lower().endswith("/" + var.lower()):
                    pick = nm
                    break
        if pick is None:
            for nm, desc in subs:
                if not any(t in nm.lower() for t in ("bnds", "bounds", ":crs", ":lat", ":lon", ":time")):
                    pick = nm
                    break
        if pick is None:
            pick = subs[0][0]
        if not getattr(read_stack, "_shown", False):
            log("  netCDF subdatasets in %s: %s -> using %s" % (os.path.basename(path), [d for _, d in subs], pick))
            read_stack._shown = True
        ds = gdal.Open(pick)
    arr = ds.ReadAsArray()
    if arr is None:
        raise RuntimeError("cannot read array from " + path)
    arr = arr.astype(float)
    if arr.ndim == 2:
        arr = arr[None]
    for i in range(arr.shape[0]):
        b = ds.GetRasterBand(i + 1)
        nd = b.GetNoDataValue()
        sc, off = b.GetScale(), b.GetOffset()
        a = arr[i]
        if nd is not None:
            a[a == nd] = np.nan
        a[np.abs(a) > 1e20] = np.nan
        if sc not in (None, 1.0) or off not in (None, 0.0):
            a = a * (sc if sc is not None else 1.0) + (off if off is not None else 0.0)
        arr[i] = a
    if lo is not None:
        arr[arr < lo] = np.nan
    if hi is not None:
        arr[arr > hi] = np.nan
    return arr, ds.GetGeoTransform()


def chirps_annual(gdal, lon, lat, years):
    out = {}
    for y in years:
        tot = np.zeros(len(lon))
        okm = 0
        for m in range(1, 13):
            fs = glob.glob(os.path.join(CHIRPS_DIR, "chirps-v3.0.%d.%02d_NordALG.tif" % (y, m)))
            if not fs:
                continue
            arr, gt = read_stack(gdal, fs[0], lo=0.0)
            v = sample_arr(arr, gt, lon, lat)[0]
            tot += np.nan_to_num(v, nan=np.nan)
            okm += 1
        out[y] = tot if okm == 12 else np.full(len(lon), np.nan)
    return out


def terra_annual(gdal, var, how, lon, lat, years):
    out = {}
    for y in years:
        fs = glob.glob(os.path.join(TERRA_DIR, "TerraClimate_%s_%d_NordALG.nc" % (var, y)))
        if not fs:
            out[y] = np.full(len(lon), np.nan)
            continue
        arr, gt = read_stack(gdal, fs[0], var=var)
        if arr.shape[0] != 12:
            log("  warning: %s %d has %d bands (expected 12)" % (var, y, arr.shape[0]))
        v = sample_arr(arr, gt, lon, lat, max_r=3)
        out[y] = v.sum(axis=0) if how == "sum" else v.mean(axis=0)
    return out


def zscores(ann):
    """ann: year -> (npts,).  -> (z dict, clim mean, clim sd)"""
    ys = [y for y in range(CLIM0, CLIM1 + 1) if y in ann]
    M = np.stack([ann[y] for y in ys])
    mu = np.nanmean(M, axis=0)
    sd = np.nanstd(M, axis=0, ddof=1)
    sd = np.where(sd > 0, sd, np.nan)
    return {y: (ann[y] - mu) / sd for y in ann}, mu, sd


def collect_centroids(M, wil):
    """(wilaya, fire year, patch label) -> (lon, lat) from the burned-area labels, same labelling as script 26."""
    from scipy import ndimage
    E, R = M.E, M.R
    gdal = E.gdal
    osr = __import__("osgeo.osr", fromlist=["osr"])
    R.alias_loader()
    LAST = {}
    orig_warp = E.warp_window

    def rec_warp(src, gt, proj, x0, y0, w, h, alg, dtype, dst_nodata=None):
        LAST["win"] = (x0, y0, w, h)
        return orig_warp(src, gt, proj, x0, y0, w, h, alg, dtype, dst_nodata)
    E.warp_window = rec_warp
    ref = None
    for y in E.NDVI_YEARS:
        fs = sorted(glob.glob(os.path.join(E.MODIS_ROOT, str(y), "MYD13Q1_A%d*_aligned_12bands.vrt" % y)))
        if fs:
            ref = fs[0]
            break
    ds = gdal.Open(ref)
    gt, proj, W, H = ds.GetGeoTransform(), ds.GetProjection(), ds.RasterXSize, ds.RasterYSize
    ds = None
    src_sr = osr.SpatialReference()
    src_sr.ImportFromWkt(proj)
    dst_sr = osr.SpatialReference()
    dst_sr.ImportFromEPSG(4326)
    try:
        src_sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        dst_sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except Exception:
        pass
    tr = osr.CoordinateTransformation(src_sr, dst_sr)
    s33 = np.ones((3, 3), bool)
    cent = {}
    for name in wil:
        try:
            reg = E.prepare_wilaya(name, gt, proj, W, H)
        except Exception as ex:
            log("[%s] FAILED: %s" % (name, ex))
            continue
        x0, y0, w, h = LAST["win"]
        for Y in E.FIRE_YEARS:
            b = reg["burn"][Y]
            if not b.any():
                continue
            lab, n = ndimage.label(b, structure=s33)
            sel = b & reg["natural"]
            if not sel.any():
                continue
            ids = np.unique(lab[sel])
            for l in ids:
                rr, cc = np.nonzero((lab == l) & reg["natural"])
                r, c = rr.mean(), cc.mean()
                X = gt[0] + (x0 + c + 0.5) * gt[1] + (y0 + r + 0.5) * gt[2]
                Yc = gt[3] + (x0 + c + 0.5) * gt[4] + (y0 + r + 0.5) * gt[5]
                lon, lat = tr.TransformPoint(X, Yc)[:2]
                cent[(name, int(Y), int(l))] = (lon, lat)
        log("[%s] centroids so far: %d" % (name, len(cent)))
        del reg
    return cent


def build_climate_table(rows, cent, gdal):
    keys = []
    for r in rows:
        k = (r["wilaya"], int(float(r["fire_year"])), int(float(r["patch"])))
        if k in cent:
            keys.append(k)
    keys = sorted(set(keys))
    log("patches with centroid:", len(keys), "of", len(rows))
    lon = np.array([cent[k][0] for k in keys])
    lat = np.array([cent[k][1] for k in keys])
    years = list(range(CLIM0, LAST_YEAR + 1))
    log("sampling CHIRPS ...")
    P = chirps_annual(gdal, lon, lat, years)
    Pz, Pmu, _ = zscores(P)
    series = {"Pz": Pz}
    log("sampling TerraClimate def ...")
    A = terra_annual(gdal, "def", "sum", lon, lat, years)
    ys = [y for y in range(CLIM0, CLIM1 + 1) if y in A]
    mu_def = np.nanmean(np.stack([A[y] for y in ys]), axis=0)
    # climatic water deficit is 0 in every year at wet sites (SD = 0): use the anomaly in mm, not a z-score
    series["DEFa"] = {y: A[y] - mu_def for y in A}
    log("  patches with no deficit value at all:", int(np.sum(np.isnan(mu_def))), "| with zero SD of deficit:", int(np.sum(np.nanstd(np.stack([A[y] for y in ys]), axis=0) == 0)))
    log("sampling TerraClimate vpd ...")
    series["VPDz"] = zscores(terra_annual(gdal, "vpd", "mean", lon, lat, years))[0]
    log("sampling TerraClimate PDSI ...")
    series["PDSI"] = terra_annual(gdal, "PDSI", "mean", lon, lat, years)
    out = []
    for i, k in enumerate(keys):
        wname, Y, l = k
        d = {"wilaya": wname, "fire_year": Y, "patch": l, "lon": round(lon[i], 4), "lat": round(lat[i], 4), "P_clim_mm": round(float(Pmu[i]), 1)}
        for tag, ser in series.items():
            v = [ser.get(Y + j, np.full(len(lon), np.nan))[i] for j in (1, 2, 3)]
            for j in (0, 1, 2):
                d["%s_%d" % (tag, j + 1)] = "" if np.isnan(v[j]) else round(float(v[j]), 3)
            d["%s_12" % tag] = "" if np.isnan(v[0]) or np.isnan(v[1]) else round(float((v[0] + v[1]) / 2), 3)
            d["%s_123" % tag] = "" if np.any(np.isnan(v)) else round(float(np.mean(v)), 3)
        out.append(d)
    return out


# ----------------------------------------------------------------------------
# phase 2: statistics
# ----------------------------------------------------------------------------
def merge_tables(prow, crow):
    cm = {(c["wilaya"], int(float(c["fire_year"])), int(float(c["patch"]))): c for c in crow}
    J = []
    for r in prow:
        k = (r["wilaya"], int(float(r["fire_year"])), int(float(r["patch"])))
        c = cm.get(k)
        if c is None:
            continue
        d = dict(r)
        d.update({kk: vv for kk, vv in c.items() if kk not in ("wilaya", "fire_year", "patch")})
        d["cluster"] = "%s_%s" % (r["wilaya"], int(float(r["fire_year"])))
        J.append(d)
    return J


def col(J, name):
    return np.array([fnum(r.get(name)) for r in J], float)


def predictors(J):
    """dict group -> (names, matrix) standardised."""
    n = len(J)
    order = np.array([r["order"] for r in J])
    X = {
        "Severity (dNBR)": [("dNBR", col(J, "dNBR"))],
        "Climate": [("rain z (years +1,+2)", col(J, "Pz_12")), ("water-deficit anomaly (mm, years +1,+2)", col(J, "DEFa_12"))],
        "Recurrence": [("fire order 2", (order == "n=2").astype(float)), ("fire order 3+", (order == "n=3+").astype(float))],
        "Site": [("elevation (per SD)", col(J, "elev_m")), ("log patch size", np.log(np.maximum(col(J, "cells"), 1))), ("mean annual rain", col(J, "P_clim_mm"))],
    }
    return X


def r2_of(y, Xs):
    if not Xs:
        return 0.0
    A = np.column_stack([np.ones(len(y))] + Xs)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    tot = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum(res ** 2) / tot) if tot > 0 else 0.0


def standardise(v):
    s = np.std(v)
    return (v - v.mean()) / s if s > 0 else v - v.mean()


def shapley(y, groups):
    """groups: name -> list of std columns.  Shapley decomposition of R2 over groups; also unique and alone."""
    names = list(groups)
    m = len(names)
    cache = {}

    def R2(sub):
        key = tuple(sorted(sub))
        if key not in cache:
            cols = [c for g in key for c in groups[names[g]]]
            cache[key] = r2_of(y, cols)
        return cache[key]
    sh, uniq, alone = {}, {}, {}
    full = R2(range(m))
    for g in range(m):
        others = [x for x in range(m) if x != g]
        tot = 0.0
        for mask in range(1 << len(others)):
            S = [others[i] for i in range(len(others)) if mask >> i & 1]
            wgt = math.factorial(len(S)) * math.factorial(m - len(S) - 1) / math.factorial(m)
            tot += wgt * (R2(S + [g]) - R2(S))
        sh[names[g]] = tot
        uniq[names[g]] = full - R2(others)
        alone[names[g]] = R2([g])
    return full, sh, uniq, alone


def complete_cases(J, outcome):
    y = col(J, outcome)
    X = predictors(J)
    ok = ~np.isnan(y)
    for g, lst in X.items():
        for nm, v in lst:
            ok &= ~np.isnan(v)
    return ok, y, X


def partition(J, outcome, nboot=NBOOT, seed=3):
    ok, y, X = complete_cases(J, outcome)
    idx = np.nonzero(ok)[0]
    if len(idx) < 60:
        return None
    Jk = [J[i] for i in idx]
    yk = y[idx]
    groups = {g: [standardise(v[idx]) for _, v in lst] for g, lst in X.items()}
    full, sh, un, al = shapley(yk, groups)
    clusters = np.array([r["cluster"] for r in Jk])
    uc = np.unique(clusters)
    members = {c: np.nonzero(clusters == c)[0] for c in uc}
    rng = np.random.default_rng(seed)
    bs = {g: [] for g in groups}
    bfull = []
    for _ in range(nboot):
        pick = rng.choice(uc, len(uc), replace=True)
        ii = np.concatenate([members[c] for c in pick])
        gb = {g: [standardise(v[ii]) for v in cols] for g, cols in groups.items()}
        f, s, _, _ = shapley(yk[ii], gb)
        bfull.append(f)
        for g in groups:
            bs[g].append(s[g])
    ci = {g: tuple(np.percentile(bs[g], [2.5, 97.5])) for g in groups}
    return {"n": len(idx), "clusters": len(uc), "full": full, "shapley": sh, "unique": un, "alone": al, "ci": ci, "full_ci": tuple(np.percentile(bfull, [2.5, 97.5]))}


def coef_model(J, outcome, interaction=True, nboot=NBOOT, seed=5):
    ok, y, X = complete_cases(J, outcome)
    idx = np.nonzero(ok)[0]
    if len(idx) < 60:
        return None
    names, cols = [], []
    for g, lst in X.items():
        for nm, v in lst:
            names.append(nm)
            cols.append(standardise(v[idx]))
    if interaction:
        names.append("dNBR x rain z")
        cols.append(standardise(cols[names.index("dNBR")] * cols[names.index("rain z (years +1,+2)")]))
    A = np.column_stack([np.ones(len(idx))] + cols)
    yk = y[idx]
    beta, *_ = np.linalg.lstsq(A, yk, rcond=None)
    clusters = np.array([J[i]["cluster"] for i in idx])
    uc = np.unique(clusters)
    members = {c: np.nonzero(clusters == c)[0] for c in uc}
    rng = np.random.default_rng(seed)
    B = []
    for _ in range(nboot):
        pick = rng.choice(uc, len(uc), replace=True)
        ii = np.concatenate([members[c] for c in pick])
        b, *_ = np.linalg.lstsq(A[ii], yk[ii], rcond=None)
        B.append(b)
    B = np.array(B)
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    return {"names": ["intercept"] + names, "beta": beta, "lo": lo, "hi": hi, "n": len(idx), "sd_y": float(np.std(yk))}


def coef_2021(J, outcome, nboot=NBOOT, seed=11):
    """Coefficient of a fire-year-2021 indicator in the full model (severity, climate, recurrence, site); cluster-bootstrap 95% CI."""
    ok, y, X = complete_cases(J, outcome)
    idx = np.nonzero(ok)[0]
    if len(idx) < 60:
        return None
    cols = [standardise(v[idx]) for g, lst in X.items() for nm, v in lst]
    yr = np.array([int(float(J[i]["fire_year"])) for i in idx])
    cols.append((yr == 2021).astype(float))
    A = np.column_stack([np.ones(len(idx))] + cols)
    yk = y[idx]
    b, *_ = np.linalg.lstsq(A, yk, rcond=None)
    clusters = np.array([J[i]["cluster"] for i in idx])
    uc = np.unique(clusters)
    members = {c: np.nonzero(clusters == c)[0] for c in uc}
    rng = np.random.default_rng(seed)
    B = []
    for _ in range(nboot):
        ii = np.concatenate([members[c] for c in rng.choice(uc, len(uc), replace=True)])
        bb, *_ = np.linalg.lstsq(A[ii], yk[ii], rcond=None)
        B.append(bb[-1])
    lo, hi = np.percentile(B, [2.5, 97.5])
    return float(b[-1]), float(lo), float(hi), len(idx), int((yr == 2021).sum())


def terciles(v):
    q = np.nanquantile(v, [1 / 3, 2 / 3])
    return np.digitize(v, q)


def tercile_table(J, outcome="NBR_k+3", thr=0.90):
    y = col(J, outcome)
    z = col(J, "Pz_12")
    s = col(J, "dNBR")
    ok = ~np.isnan(y) & ~np.isnan(z) & ~np.isnan(s)
    y, z, s = y[ok], z[ok], s[ok]
    tz, ts = terciles(z), terciles(s)
    lab_z = ["driest", "middle", "wettest"]
    lab_s = ["low severity", "mid severity", "high severity"]
    rows = []
    for a in range(3):
        for b in range(3):
            m = (tz == a) & (ts == b)
            if m.sum() >= 5:
                rows.append({"rain": lab_z[a], "severity": lab_s[b], "n": int(m.sum()), "median_ratio": float(np.median(y[m])), "share_below_%.2f" % thr: float(np.mean(y[m] < thr))})
    return rows, int(ok.sum())


def spearman(x, y):
    from scipy.stats import spearmanr
    ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < 10:
        return np.nan, int(ok.sum())
    return float(spearmanr(x[ok], y[ok])[0]), int(ok.sum())


OUTCOMES = [("NBR_k+2", "NBR ratio +2"), ("NBR_k+3", "NBR ratio +3"), ("NBR_k+5", "NBR ratio +5"), ("NDVI_k+3", "NDVI ratio +3")]


def build_report(J, wil):
    L = []
    L.append("CLIMATE AND DROUGHT DRIVERS OF RECOVERY (%s)  wilayas: %s" % (datetime.date.today().isoformat(), ", ".join(wil)))
    L.append("")
    L.append("Patches in the merged table: %d (patches of script 26 with a centroid and climate values)" % len(J))
    for nm in ("Pz_12", "DEFa_12", "VPDz_12", "PDSI_12"):
        v = col(J, nm)
        if np.any(~np.isnan(v)):
            L.append("  %-8s mean %+.2f, SD %.2f, 10th/90th percentile %+.2f / %+.2f" % (nm, np.nanmean(v), np.nanstd(v), np.nanpercentile(v, 10), np.nanpercentile(v, 90)))
    L.append("")
    L.append("A. Rank correlation (Spearman) of the recovery ratio with climate of years +1,+2 and with independent severity")
    for oc, lab in OUTCOMES:
        y = col(J, oc)
        parts = []
        for nm, lbl in (("Pz_12", "rain z"), ("DEFa_12", "deficit anomaly"), ("PDSI_12", "PDSI"), ("dNBR", "dNBR")):
            r, n = spearman(col(J, nm), y)
            parts.append("%s %+.2f" % (lbl, r) if not np.isnan(r) else "%s n/a" % lbl)
        L.append("  %-14s %s  (n up to %d)" % (lab, " | ".join(parts), int(np.sum(~np.isnan(y)))))
    L.append("")
    L.append("B. Standardised coefficients (change in ratio per +1 SD of the predictor; cluster-bootstrap 95% CI, clusters = wilaya x fire year)")
    for oc, lab in OUTCOMES:
        cm = coef_model(J, oc)
        if cm is None:
            L.append("  %s: too few complete cases" % lab)
            continue
        L.append("  %s (n=%d, SD of outcome %.3f)" % (lab, cm["n"], cm["sd_y"]))
        for i, nm in enumerate(cm["names"][1:], 1):
            flag = "  <-- CI excludes 0" if cm["lo"][i] > 0 or cm["hi"][i] < 0 else ""
            L.append("     %-32s %+.4f (%+.4f to %+.4f)%s" % (nm, cm["beta"][i], cm["lo"][i], cm["hi"][i], flag))
    L.append("")
    L.append("C. Relative importance of the four groups (Shapley share of R2; unique = R2 lost when the group is removed; alone = R2 of the group by itself)")
    parts = {}
    for oc, lab in OUTCOMES:
        p = partition(J, oc)
        parts[oc] = p
        if p is None:
            L.append("  %s: too few complete cases" % lab)
            continue
        L.append("  %s: n=%d, clusters=%d, total R2 %.3f (95%% CI %.3f to %.3f)" % (lab, p["n"], p["clusters"], p["full"], p["full_ci"][0], p["full_ci"][1]))
        for g in GROUPS:
            L.append("     %-16s Shapley %.3f (%.3f to %.3f) | unique %.3f | alone %.3f" % (g, p["shapley"][g], p["ci"][g][0], p["ci"][g][1], p["unique"][g], p["alone"][g]))
    L.append("")
    L.append("D. Rain tercile (years +1,+2) x independent-severity tercile: median NBR ratio at +3 and share below 0.90")
    rows, n = tercile_table(J)
    L.append("  complete patches: %d" % n)
    for r in rows:
        L.append("     rain %-8s | %-13s | n=%3d | median %.3f | below 0.90: %.1f%%" % (r["rain"], r["severity"], r["n"], r["median_ratio"], 100 * r["share_below_0.90"]))
    L.append("")
    L.append("E. Dry versus wet post-fire years (NBR ratio at +3)")
    y3, z = col(J, "NBR_k+3"), col(J, "Pz_12")
    for lab, m in (("driest third", z <= np.nanquantile(z, 1 / 3)), ("wettest third", z >= np.nanquantile(z, 2 / 3))):
        v = y3[m & ~np.isnan(y3)]
        if len(v):
            L.append("  %-14s n=%d | median %.3f | share below 0.90: %.1f%% | below 0.95: %.1f%%" % (lab, len(v), np.median(v), 100 * np.mean(v < 0.90), 100 * np.mean(v < 0.95)))
    L.append("")
    L.append("")
    L.append("F. Fires of 2021 versus other years: coefficient of a 2021 indicator in the full model (change in the ratio, cluster-bootstrap 95% CI)")
    for oc, lab in OUTCOMES:
        r = coef_2021(J, oc)
        if r is None:
            continue
        L.append("  %-14s %+.4f (%+.4f to %+.4f)%s | patches %d, of which 2021: %d" % (lab, r[0], r[1], r[2], "  <-- CI excludes 0" if r[1] > 0 or r[2] < 0 else "", r[3], r[4]))
    yr = np.array([int(float(r["fire_year"])) for r in J])
    m21 = yr == 2021
    for nm, lbl in (("Pz_12", "rain z, years +1,+2"), ("PDSI_12", "PDSI, years +1,+2"), ("Pz_1", "rain z, year +1"), ("dNBR", "dNBR")):
        v = col(J, nm)
        L.append("  mean %-22s 2021: %+.2f | other years: %+.2f" % (lbl, np.nanmean(v[m21]), np.nanmean(v[~m21])))
    y3 = col(J, "NBR_k+3")
    sv = col(J, "dNBR")
    q = np.nanquantile(sv, [1 / 3, 2 / 3])
    tt = np.digitize(sv, q)
    for a, lab in enumerate(["low dNBR tercile", "middle dNBR tercile", "high dNBR tercile"]):
        s1, s2 = (tt == a) & m21 & ~np.isnan(y3), (tt == a) & ~m21 & ~np.isnan(y3)
        if s1.sum() >= 5 and s2.sum() >= 5:
            L.append("  NBR ratio at +3, %-20s 2021: median %.3f (n=%d) | other years: median %.3f (n=%d)" % (lab, np.median(y3[s1]), s1.sum(), np.median(y3[s2]), s2.sum()))
    L.append("  NBR ratio at +3, all patches: 2021 median %.3f, share below 0.90 %.1f%% | other years median %.3f, share below 0.90 %.1f%%" % (
        np.nanmedian(y3[m21]), 100 * np.nanmean(y3[m21] < 0.9), np.nanmedian(y3[~m21]), 100 * np.nanmean(y3[~m21] < 0.9)))
    L.append("")
    L.append("LIMITS")
    L.append("  - CHIRPS (0.05 deg) and TerraClimate (about 4 km) are coarse next to a 250 m patch; neighbouring patches share the same climate value, which the cluster bootstrap accounts for.")
    L.append("  - Calendar-year anomalies of years +1,+2 overlap with the recovery window; they describe water availability, not a causal experiment.")
    L.append("  - Shapley shares divide shared variance equally between correlated groups; severity and fire year/mega-fire year are partly confounded.")
    L.append("  - Only patches of script 26 (configuration B2) with dNBR and climate values enter the models.")
    return L, parts


def make_figure(parts, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"Severity (dNBR)": "#0072B2", "Climate": "#E69F00", "Recurrence": "#009E73", "Site": "#999999"}
    labs = [(oc, lab) for oc, lab in OUTCOMES if parts.get(oc)]
    if not labs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.9 * len(labs) + 1.8))
    h = 0.17
    for i, (oc, lab) in enumerate(labs):
        p = parts[oc]
        for j, g in enumerate(GROUPS):
            y = i + (j - 1.5) * h
            v = p["shapley"][g]
            lo, hi = p["ci"][g]
            ax.barh(y, v, h * 0.9, color=cols[g], label=g if i == 0 else None)
            ax.plot([lo, hi], [y, y], color="k", lw=0.8)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels([l for _, l in labs])
    ax.invert_yaxis()
    ax.set_xlabel("Shapley share of R$^2$ (95% cluster-bootstrap CI)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig5_relative_importance.png"), dpi=300)
    plt.close(fig)


def run_stats(wil, outdir):
    prow = read_csv(PATCH_CSV)
    crow = read_csv(os.path.join(outdir, "patch_climate.csv"))
    J = merge_tables(prow, crow)
    log("merged patches:", len(J))
    L, parts = build_report(J, wil)
    with open(os.path.join(outdir, "CLIMATE_DROUGHT_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log("\n".join(L))
    try:
        rows, _ = tercile_table(J)
        wcsv(os.path.join(outdir, "table_rain_x_severity.csv"), rows)
        make_figure(parts, outdir)
    except Exception as ex:
        log("figure/table failed:", ex)


# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(1)
    # sampler test on a small grid (north-up)
    arr = np.arange(2 * 4 * 5, dtype=float).reshape(2, 4, 5)
    arr[:, 1, 1] = np.nan
    gt = (0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
    v = sample_arr(arr, gt, np.array([1.5, 0.5]), np.array([2.5, 3.5]))
    assert np.isnan(arr[0, 1, 1]) and not np.isnan(v[0, 0]) and abs(v[0, 1] - arr[0, 0, 0]) < 1e-9, v
    # synthetic patches: ratio depends on drought and severity
    prow, crow = [], []
    for i in range(400):
        w = ["A", "B", "C", "D"][i % 4]
        Y = 2003 + i % 15
        pz = rng.normal()
        sev = rng.normal(0.3, 0.1)
        order = rng.choice(["n=1", "n=2", "n=3+"], p=[0.6, 0.3, 0.1])
        ratio3 = 0.97 + 0.02 * pz - 0.05 * (sev - 0.3) * (pz < 0) + rng.normal(0, 0.03)
        prow.append({"wilaya": w, "fire_year": Y, "order": order, "patch": i, "cells": int(rng.integers(5, 500)), "elev_m": rng.normal(300, 100), "dNBR": sev,
                     "NBR_k+2": ratio3 - 0.03, "NBR_k+3": ratio3, "NBR_k+5": ratio3 + 0.02, "NDVI_k+3": ratio3 + 0.01})
        crow.append({"wilaya": w, "fire_year": Y, "patch": i, "P_clim_mm": 700 + rng.normal(0, 100), "Pz_12": pz, "DEFa_12": -pz * 0.5 + rng.normal(0, 0.5), "VPDz_12": rng.normal(), "PDSI_12": pz})
    J = merge_tables(prow, crow)
    assert len(J) == 400
    L, parts = build_report(J, ["A", "B", "C", "D"])
    p = parts["NBR_k+3"]
    assert p is not None and p["shapley"]["Climate"] > p["shapley"]["Recurrence"], p
    assert abs(sum(p["shapley"].values()) - p["full"]) < 1e-9
    rows, n = tercile_table(J)
    assert len(rows) >= 6
    import tempfile
    make_figure(parts, tempfile.gettempdir())
    print("\n".join(L[:30]))
    print("SELFTEST OK")


def main():
    wil = ["Skikda", "Jijel", "Annaba", "El Tarf", "Guelma", "Souk Ahras", "Bejaia"]
    for i, a in enumerate(sys.argv):
        if a == "--wilayas" and i + 1 < len(sys.argv):
            wil = [s.strip() for s in sys.argv[i + 1].split(",") if s.strip()]
    outdir = os.path.join(OUT_ROOT, "POOLED")
    os.makedirs(outdir, exist_ok=True)
    global LOGF
    LOGF = open(os.path.join(OUT_ROOT, "run_log_%s.txt" % datetime.datetime.now().strftime("%H%M%S")), "w", encoding="utf-8")
    log("started", datetime.datetime.now().isoformat(timespec="seconds"))
    if "--from-table" not in sys.argv:
        M = load_pipeline()
        if M.E.gdal is None:
            raise SystemExit("GDAL not found in this Python.")
        prow = read_csv(PATCH_CSV)
        log("patches in patches_B2.csv:", len(prow))
        cent = collect_centroids(M, wil)
        crow = build_climate_table(prow, cent, M.E.gdal)
        wcsv(os.path.join(outdir, "patch_climate.csv"), crow)
        log("saved patch_climate.csv:", len(crow))
    run_stats(wil, outdir)
    log("Done.")
    LOGF.close()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
