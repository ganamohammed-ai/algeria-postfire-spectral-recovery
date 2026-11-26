# -*- coding: utf-8 -*-
"""
20_Constantine_feasibility.py
Feasibility check for the study "trajectories of degradation and recovery of
forests and maquis in eastern Algeria" -- pilot on the wilaya of Constantine.

Question answered here (nothing more):
  1. How many natural-vegetation cells burned once / repeatedly (MCD64A1, Jun-Oct, 2001-2025)?
  2. After a single fire, does MODIS NDVI show a dip relative to unburned control cells,
     and how fast does it recover?  (control-adjusted, so rain and phenology cancel)
  3. Is the sample large enough to continue to the whole east?

Inputs are read directly from files (no in-memory source datasets: see the earlier
mem_dataset problem on this machine).  Results go to OUT.

Run with Run_20_CONSTANTINE.bat, or:  python 20_Constantine_feasibility.py [--selftest]
"""
import os, sys, glob, csv, math, shutil, datetime, warnings
import numpy as np

try:
    from osgeo import gdal, ogr, osr
    gdal.UseExceptions()
except ImportError:           # allows --selftest without GDAL
    gdal = ogr = osr = None

# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------
OUT = r"C:\Users\User25\Desktop\VEGETATION est\Constantine_feasibility"
MODIS_ROOT = r"E:\MYD13Q1_NordALG_2002_2025\aligned_UTM32_250m"
FIRE_DIR = r"D:\DATA ALG_CLIP\Fire_Complete\MCD64A1_NordALG"
CHIRPS_DIR = r"D:\DATA ALG_CLIP\06_Climate_CHIRPS"
WC_PATH = r"D:\DATA ALG_CLIP\15_WorldCover_2020\WorldCover_2020_NordALG.tif"
ESRI_2025 = r"D:\DATA ALG_CLIP\LC\ESRI_LULC_10M_NORD_ALGERIE\Esri_LULC_10m_2025_Nord_Algerie.tif"
ESRI_2017 = r"D:\DATA ALG_CLIP\LC\ESRI_LULC_10M_NORD_ALGERIE\Esri_LULC_10m_2017_Nord_Algerie.tif"
WC_FALLBACKS = [r"D:\DATA ALG_CLIP\LC\WorldCover_2020\WorldCover_2020_NordALG_tiles.vrt",
                r"D:\DATA ALG_CLIP\LC\WorldCover_2020\ESA_WorldCover_10m_2020_v100_N36E006_Map.tif"]
ESRI_NATURAL = (2, 11)                   # ESRI: trees, rangeland
WILAYA_SHP = r"C:\Users\User25\Desktop\Articles\big\Disertification\limites wilaya\nord.shp"
WILAYA_KEY = "constantine"

NDVI_YEARS = list(range(2003, 2026))     # 2002 is partial (starts in July)
FIRE_YEARS = list(range(2001, 2026))
FIRE_MONTHS = [6, 7, 8, 9, 10]           # only these months exist on disk
MIN_VALID_COMPOSITES = 8                 # per pixel-year
PRE_YEARS = 3                            # baseline = mean of Y-3..Y (spring peak of year Y precedes a Jun-Oct fire)
KMAX = 5
RECOVERY_THR = 0.90
PERSIST_THR = 0.80
NBINS = 5
WC_NATURAL = (10, 20)                    # ESA WorldCover: tree cover, shrubland
ESRI_BUILT = 7

LOGF = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOGF:
        LOGF.write(s + "\n")
        LOGF.flush()


# ----------------------------------------------------------------------------
# pure numerical part (tested with --selftest)
# ----------------------------------------------------------------------------
def annual_p90(stack, min_valid=MIN_VALID_COMPOSITES):
    """stack (n, h, w) with NaN -> 90th percentile of valid composites, NaN if too few."""
    cnt = np.sum(~np.isnan(stack), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = np.nanpercentile(stack, 90, axis=0)
    p = p.astype("float32")
    p[cnt < min_valid] = np.nan
    return p


def mean_of_years(P, years, y_from, y_to, min_n):
    sel = [P[years.index(y)] for y in range(y_from, y_to + 1) if y in years]
    arr = np.stack(sel)
    n = np.sum(~np.isnan(arr), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = np.nanmean(arr, axis=0)
    m[n < min_n] = np.nan
    return m


def recovery_analysis(P, years, fire_year, ctrl, natural,
                      kmax=KMAX, nbins=NBINS, pre=PRE_YEARS):
    """
    P         list/array (T,h,w) of annual NDVI (p90), years = list of T calendar years
    fire_year int (h,w): the year of the single fire (0 elsewhere, also 0 where >1 fires)
    ctrl      bool (h,w): natural, never burned, not adjacent to a burn
    Returns dict with A (n,kmax) control-adjusted ratios and cohort year per row.
    a_k = (NDVI[Y+k] / baseline_pixel) / (mean control ratio in the same baseline bin)
    """
    P = np.asarray(P, dtype="float32")
    years = list(years)
    rows, cohorts, bins_used = [], [], []
    ctrl_curves = {}
    for Y in sorted(set(int(v) for v in np.unique(fire_year) if v > 0)):
        if Y - pre < years[0] or Y + 1 > years[-1]:
            continue
        idx = (fire_year == Y) & natural
        if idx.sum() == 0:
            continue
        base = mean_of_years(P, years, Y - pre, Y, pre)          # needs >= pre valid of pre+1
        bb = base[idx]
        ok = ~np.isnan(bb) & (bb > 0.05)
        if ok.sum() == 0:
            continue
        cb = base[ctrl]
        cok = ~np.isnan(cb) & (cb > 0.05)
        if cok.sum() < 50:
            continue
        edges = np.quantile(cb[cok], np.linspace(0, 1, nbins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        cbin = np.digitize(base, edges[1:-1])                    # 0..nbins-1
        pix = np.argwhere(idx)
        pix = pix[ok]
        # control mean ratio per bin and k
        rc = np.full((nbins, kmax), np.nan)
        for k in range(1, kmax + 1):
            t = Y + k
            if t > years[-1]:
                continue
            Pt = P[years.index(t)]
            ratio = Pt / base
            for q in range(nbins):
                m = ctrl & (cbin == q) & ~np.isnan(ratio) & ~np.isnan(base) & (base > 0.05)
                if m.sum() >= 20:
                    rc[q, k - 1] = np.mean(ratio[m])
        ctrl_curves[Y] = rc
        for (r, c) in pix:
            q = cbin[r, c]
            row = np.full(kmax, np.nan)
            for k in range(1, kmax + 1):
                t = Y + k
                if t > years[-1]:
                    break
                v = P[years.index(t), r, c]
                if np.isnan(v) or np.isnan(rc[q, k - 1]):
                    continue
                row[k - 1] = (v / base[r, c]) / rc[q, k - 1]
            rows.append(row)
            cohorts.append(Y)
    A = np.array(rows) if rows else np.zeros((0, kmax))
    return {"A": A, "cohort": np.array(cohorts, dtype=int), "ctrl_curves": ctrl_curves}


def km_recovery(A, thr=RECOVERY_THR):
    """Kaplan-Meier-type cumulative recovery among pixels with a dip at k=1 (a1 < thr).
    Event at k>=2 when a_k >= thr; a pixel leaves the risk set when a_k is NaN."""
    n, kmax = A.shape
    out = []
    if n == 0:
        return out
    a1 = A[:, 0]
    dip = (~np.isnan(a1)) & (a1 < thr)
    D = A[dip]
    S = 1.0
    recovered = np.zeros(len(D), bool)
    out.append({"k": 1, "at_risk": int(len(D)), "events": 0, "cum_recovered": 0.0})
    for k in range(2, kmax + 1):
        col = D[:, k - 1]
        at = (~recovered) & (~np.isnan(col))
        ev = at & (col >= thr)
        nr = int(at.sum())
        ne = int(ev.sum())
        if nr > 0:
            S *= (1 - ne / nr)
        recovered |= ev
        out.append({"k": k, "at_risk": nr, "events": ne, "cum_recovered": 1 - S})
    return out


def summarize_A(A):
    rows = []
    for k in range(1, A.shape[1] + 1):
        col = A[:, k - 1]
        v = col[~np.isnan(col)]
        if len(v) == 0:
            rows.append({"k": k, "n": 0})
            continue
        rows.append({"k": k, "n": int(len(v)), "mean": float(np.mean(v)), "median": float(np.median(v)),
                     "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
                     "share_below_thr": float(np.mean(v < RECOVERY_THR)),
                     "share_below_persist": float(np.mean(v < PERSIST_THR))})
    return rows


def _label(mask):
    try:
        from scipy import ndimage
        return ndimage.label(mask)
    except Exception:
        return None, None


# ----------------------------------------------------------------------------
# self test
# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(1)
    years = list(range(2003, 2026))
    h = w = 80
    base0 = rng.uniform(0.4, 0.8, (h, w))
    f = {y: 1 + rng.normal(0, 0.10) for y in years}                # common rain/phenology factor
    P = np.stack([base0 * f[y] * (1 + rng.normal(0, 0.03, (h, w))) for y in years]).astype("float32")
    fire_year = np.zeros((h, w), int)
    burned = np.zeros((h, w), bool)
    burned[10:30, 10:30] = True                                    # 400 pixels burned in 2010
    fire_year[burned] = 2010
    rec = rng.random((h, w)) < 0.7                                 # 70 % recover, 30 % stay low
    mult_rec = {1: 0.5, 2: 0.65, 3: 0.8, 4: 0.95, 5: 1.0}
    mult_per = {1: 0.5, 2: 0.55, 3: 0.58, 4: 0.6, 5: 0.6}
    for k in range(1, 6):
        t = years.index(2010 + k)
        m = np.where(rec, mult_rec[k], mult_per[k])
        P[t][burned] = (P[t] * m)[burned]
    natural = np.ones((h, w), bool)
    ctrl = ~burned
    ctrl[5:35, 5:35] = False
    res = recovery_analysis(P, years, fire_year, ctrl, natural)
    A = res["A"]
    assert A.shape == (400, 5), A.shape
    s = summarize_A(A)
    km = km_recovery(A)
    print("selftest mean a_k:", [round(x["mean"], 2) for x in s])
    print("selftest KM:", [(x["k"], round(x["cum_recovered"], 2)) for x in km])
    assert abs(s[0]["mean"] - 0.5) < 0.05
    assert abs(s[3]["mean"] - (0.7 * 0.95 + 0.3 * 0.6)) < 0.05
    assert km[-1]["cum_recovered"] > 0.55 and km[-1]["cum_recovered"] < 0.80
    # no-fire placebo: ratios for a fake cohort must be ~1
    fy2 = np.zeros((h, w), int)
    fy2[40:60, 40:60] = 2012
    res2 = recovery_analysis(np.stack([base0 * f[y] * (1 + rng.normal(0, 0.03, (h, w))) for y in years]),
                             years, fy2, ctrl, natural)
    assert abs(np.nanmean(res2["A"]) - 1.0) < 0.03, np.nanmean(res2["A"])
    print("SELFTEST OK")


# ----------------------------------------------------------------------------
# GDAL input/output
# ----------------------------------------------------------------------------
def open_no_ovr(path):
    """Open a raster ignoring external/internal overviews (a bad .ovr can return zeros)."""
    try:
        return gdal.OpenEx(path, gdal.OF_RASTER, open_options=["OVERVIEW_LEVEL=NONE"])
    except Exception:
        return gdal.Open(path)


def describe_raster(path):
    try:
        d = gdal.Open(path)
        b = d.GetRasterBand(1)
        log("  raster %s: %dx%d, bands %d, dtype %s, nodata %s, gt %s, overviews %d"
            % (os.path.basename(path), d.RasterXSize, d.RasterYSize, d.RasterCount,
               gdal.GetDataTypeName(b.DataType), b.GetNoDataValue(), tuple(round(v, 6) for v in d.GetGeoTransform()),
               b.GetOverviewCount()))
    except Exception as e:
        log("  cannot describe", path, e)


def warp_window(src, gt, proj, x0, y0, w, h, alg, dtype, src_nodata=None, dst_nodata=None):
    bounds = (gt[0] + x0 * gt[1], gt[3] + (y0 + h) * gt[5], gt[0] + (x0 + w) * gt[1], gt[3] + y0 * gt[5])
    kw = dict(format="MEM", dstSRS=proj, outputBounds=bounds, width=w, height=h,
              resampleAlg=alg, outputType=dtype)
    if src_nodata is not None:
        kw["srcNodata"] = src_nodata
    if dst_nodata is not None:
        kw["dstNodata"] = dst_nodata
    ds = gdal.Warp("", src, **kw)
    arr = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    return arr


def load_polygon(ref_proj):
    ds = ogr.Open(WILAYA_SHP)
    lyr = ds.GetLayer(0)
    defn = lyr.GetLayerDefn()
    fields = [defn.GetFieldDefn(i).GetName() for i in range(defn.GetFieldCount())]
    src = lyr.GetSpatialRef()
    if src is None:
        src = osr.SpatialReference()
        src.ImportFromEPSG(4326)
    dst = osr.SpatialReference()
    dst.ImportFromWkt(ref_proj)
    for s in (src, dst):
        if hasattr(s, "SetAxisMappingStrategy"):
            s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct = osr.CoordinateTransformation(src, dst)
    exact, partial = [], []
    for f in lyr:
        vals = [str(f.GetField(i)).strip().lower() for i in range(len(fields))]
        if any(v == WILAYA_KEY for v in vals):
            exact.append(f.Clone())
        elif any(WILAYA_KEY in v for v in vals):
            partial.append(f.Clone())
    sel = exact if exact else partial
    log("shapefile fields:", fields)
    if not sel:
        raise SystemExit("No feature matching '%s' in %s" % (WILAYA_KEY, WILAYA_SHP))
    f = sel[0]
    log("polygon chosen:", [str(f.GetField(i)) for i in range(len(fields))], "| matches:", len(sel))
    g = f.GetGeometryRef().Clone()
    g.Transform(ct)
    return g


def polygon_mask(geom, gt, x0, y0, w, h):
    mask = np.zeros((h, w), bool)
    minx, maxx, miny, maxy = geom.GetEnvelope()
    for r in range(h):
        y = gt[3] + (y0 + r + 0.5) * gt[5]
        if y < miny or y > maxy:
            continue
        for c in range(w):
            x = gt[0] + (x0 + c + 0.5) * gt[1]
            if x < minx or x > maxx:
                continue
            pt = ogr.Geometry(ogr.wkbPoint)
            pt.AddPoint_2D(x, y)
            if geom.Contains(pt):
                mask[r, c] = True
    return mask


def read_ndvi_year(year, x0, y0, w, h):
    files = sorted(glob.glob(os.path.join(MODIS_ROOT, str(year), "MYD13Q1_A%d*_aligned_NDVI_EVI_physical.vrt" % year)))
    layers = []
    for fpath in files:
        try:
            ds = gdal.Open(fpath)
            a = ds.GetRasterBand(1).ReadAsArray(x0, y0, w, h).astype("float32")
            ds = None
        except Exception as e:
            log("  read failed", os.path.basename(fpath), e)
            continue
        a[(a == -9999) | (a < -0.2) | (a > 1.0)] = np.nan
        layers.append(a)
    if not layers:
        return None, 0
    return np.stack(layers), len(layers)


def main():
    global LOGF
    os.makedirs(OUT, exist_ok=True)
    LOGF = open(os.path.join(OUT, "run_log.txt"), "w", encoding="utf-8")
    try:
        shutil.copy(os.path.abspath(__file__), os.path.join(os.path.dirname(OUT), "20_Constantine_feasibility.py"))
    except Exception:
        pass
    log("started", datetime.datetime.now().isoformat(timespec="seconds"))
    if gdal is None:
        raise SystemExit("GDAL not found in this Python.")

    # reference grid -----------------------------------------------------------
    ref_file = None
    for y in NDVI_YEARS:
        fs = sorted(glob.glob(os.path.join(MODIS_ROOT, str(y), "MYD13Q1_A%d*_aligned_NDVI_EVI_physical.vrt" % y)))
        if fs:
            ref_file = fs[0]
            break
    if ref_file is None:
        raise SystemExit("No aligned NDVI file found under " + MODIS_ROOT)
    ds = gdal.Open(ref_file)
    gt, proj, W, H = ds.GetGeoTransform(), ds.GetProjection(), ds.RasterXSize, ds.RasterYSize
    ds = None
    log("reference:", os.path.basename(ref_file), "grid", W, "x", H, "gt", gt)
    pix_km2 = abs(gt[1] * gt[5]) / 1e6

    geom = load_polygon(proj)
    minx, maxx, miny, maxy = geom.GetEnvelope()
    x0 = max(0, int(math.floor((minx - gt[0]) / gt[1])) - 1)
    x1 = min(W, int(math.ceil((maxx - gt[0]) / gt[1])) + 1)
    y0 = max(0, int(math.floor((maxy - gt[3]) / gt[5])) - 1)
    y1 = min(H, int(math.ceil((miny - gt[3]) / gt[5])) + 1)
    w, h = x1 - x0, y1 - y0
    inside = polygon_mask(geom, gt, x0, y0, w, h)
    log("window", x0, y0, w, h, "| cells inside wilaya:", int(inside.sum()),
        "| area km2: %.0f" % (inside.sum() * pix_km2))
    if inside.sum() < 1000:
        raise SystemExit("Too few cells inside the polygon: check the CRS or the polygon choice.")

    # land cover -----------------------------------------------------------------
    def classes_in(a):
        return {int(v): int(((a == v) & inside).sum()) for v in np.unique(a[inside])}

    wc = None
    for cand in [WC_PATH] + WC_FALLBACKS:
        if not os.path.exists(cand):
            log("WorldCover candidate missing:", cand)
            continue
        describe_raster(cand)
        try:
            src = open_no_ovr(cand)
            a = warp_window(src, gt, proj, x0, y0, w, h, "mode", gdal.GDT_Byte, dst_nodata=0)
            src = None
        except Exception as e:
            log("WorldCover read failed", cand, e)
            continue
        share = float(np.mean(a[inside] > 0))
        log("WorldCover candidate", os.path.basename(cand), "non-zero share inside wilaya: %.2f" % share, classes_in(a))
        if share >= 0.5:
            wc = a
            log("WorldCover used:", cand)
            break
    es17 = es25 = None
    for tag, path in (("2017", ESRI_2017), ("2025", ESRI_2025)):
        try:
            src = open_no_ovr(path)
            a = warp_window(src, gt, proj, x0, y0, w, h, "mode", gdal.GDT_Byte, dst_nodata=0)
            src = None
            log("ESRI %s classes in wilaya:" % tag, classes_in(a))
            if tag == "2017":
                es17 = a
            else:
                es25 = a
        except Exception as e:
            log("ESRI %s not used:" % tag, e)
    built25 = (es25 == ESRI_BUILT) if es25 is not None else np.zeros((h, w), bool)
    if wc is not None:
        natural_mask = np.isin(wc, WC_NATURAL) & inside
        lc_name = "WorldCover 2020 (tree, shrub)"
    elif es17 is not None:
        natural_mask = np.isin(es17, ESRI_NATURAL) & inside
        lc_name = "ESRI 2017 (trees, rangeland)"
    else:
        raise SystemExit("No usable land-cover source: send the run_log.txt to Claude.")
    natural = natural_mask & ~built25
    log("natural mask from %s, not built in ESRI 2025: cells %d, km2 %.0f" % (lc_name, natural.sum(), natural.sum() * pix_km2))
    lc_rows = []
    for tag, arr in (("worldcover", wc), ("esri2017", es17), ("esri2025", es25)):
        if arr is None:
            continue
        for cls, n in sorted(classes_in(arr).items()):
            lc_rows.append({"source": tag, "class": cls, "cells": n, "km2": round(n * pix_km2, 1)})

    # fire -----------------------------------------------------------------------
    burn = {}
    first = True
    months_missing = []
    for y in FIRE_YEARS:
        b = np.zeros((h, w), bool)
        for m in FIRE_MONTHS:
            fp = os.path.join(FIRE_DIR, "MCD64A1_%d%02d_NordALG.tif" % (y, m))
            if not os.path.exists(fp):
                months_missing.append("%d-%02d" % (y, m))
                continue
            try:
                a = warp_window(fp, gt, proj, x0, y0, w, h, "near", gdal.GDT_Float32, dst_nodata=-9999)
            except Exception as e:
                log("  fire read failed", fp, e)
                months_missing.append("%d-%02d" % (y, m))
                continue
            if first:
                vals, cnts = np.unique(a[inside], return_counts=True)
                log("first fire file values (value:count):", dict(zip([float(v) for v in vals[:12]], [int(c) for c in cnts[:12]])))
                first = False
            b |= (a >= 1) & (a <= 366)
        burn[y] = b & inside
    log("fire months missing:", months_missing if months_missing else "none")
    fire_count = np.zeros((h, w), int)
    fire_year = np.zeros((h, w), int)
    for y in FIRE_YEARS:
        fire_count += burn[y].astype(int)
    for y in FIRE_YEARS:
        fire_year[(fire_count == 1) & burn[y]] = y
    burn_any = fire_count > 0
    fire_lc_rows = []
    for tag, arr in (("worldcover", wc), ("esri2017", es17), ("esri2025", es25)):
        if arr is None:
            continue
        for cls in sorted(classes_in(arr)):
            sel = (arr == cls) & inside
            fire_lc_rows.append({"source": tag, "class": cls, "cells": int(sel.sum()),
                                 "burned_at_least_once": int((sel & burn_any).sum()),
                                 "share_burned": round(float((sel & burn_any).sum()) / max(1, sel.sum()), 3),
                                 "burned_2plus": int((sel & (fire_count >= 2)).sum())})
    for r in fire_lc_rows:
        log("  fire by land cover:", r)
    try:
        from scipy import ndimage
        near_burn = ndimage.binary_dilation(burn_any, iterations=2)
    except Exception:
        near_burn = burn_any
    ctrl = natural & ~near_burn

    fire_rows = []
    for y in FIRE_YEARS:
        b = burn[y]
        lab, n = _label(b)
        fire_rows.append({"year": y, "burned_cells_all": int(b.sum()), "burned_km2_all": round(b.sum() * pix_km2, 2),
                          "burned_cells_natural": int((b & natural).sum()),
                          "burned_km2_natural": round((b & natural).sum() * pix_km2, 2),
                          "patches": int(n) if n is not None else ""})
    freq_rows = []
    for k in range(0, 6):
        sel = (fire_count == k) if k < 5 else (fire_count >= 5)
        freq_rows.append({"fires_2001_2025": (str(k) if k < 5 else "5+"), "cells_all": int((sel & inside).sum()),
                          "cells_natural": int((sel & natural).sum())})
    n_single = int(((fire_count == 1) & natural).sum())
    n_repeat = int(((fire_count >= 2) & natural).sum())
    n_ctrl = int(ctrl.sum())
    log("natural cells burned once: %d | burned 2+ times: %d | control cells: %d" % (n_single, n_repeat, n_ctrl))

    # NDVI -----------------------------------------------------------------------
    P = []
    ndvi_rows = []
    for y in NDVI_YEARS:
        st, n = read_ndvi_year(y, x0, y0, w, h)
        if st is None:
            log("  no NDVI composites for", y)
            P.append(np.full((h, w), np.nan, "float32"))
            continue
        if np.nanmax(st) > 2:
            st = st * 1e-4
            log("  NDVI rescaled by 1e-4 in", y)
        p = annual_p90(st)
        P.append(p)
        log("  NDVI %d: %d composites, valid share of natural cells %.2f" % (y, n, np.mean(~np.isnan(p[natural])) if natural.any() else float("nan")))
    P = np.stack(P)

    # rain -----------------------------------------------------------------------
    rain_rows = []
    for y in NDVI_YEARS:
        tot = np.zeros((h, w), "float32")
        ok = True
        for (yy, mm) in [(y - 1, 10), (y - 1, 11), (y - 1, 12), (y, 1), (y, 2), (y, 3), (y, 4), (y, 5)]:
            fp = os.path.join(CHIRPS_DIR, "chirps-v3.0.%d.%02d_NordALG.tif" % (yy, mm))
            if not os.path.exists(fp):
                ok = False
                break
            a = warp_window(fp, gt, proj, x0, y0, w, h, "bilinear", gdal.GDT_Float32, dst_nodata=-9999)
            a[a < 0] = np.nan
            tot += a
        rain_rows.append(float(np.nanmean(tot[inside])) if ok else float("nan"))
    rain = np.array(rain_rows)

    # series: control vs burned --------------------------------------------------
    ctrl_mean = np.array([np.nanmean(P[i][ctrl]) if ctrl.any() else np.nan for i in range(len(NDVI_YEARS))])
    burned_mean = np.array([np.nanmean(P[i][burn_any & natural]) if (burn_any & natural).any() else np.nan for i in range(len(NDVI_YEARS))])
    ok = ~np.isnan(rain) & ~np.isnan(ctrl_mean)
    r_ctrl_rain = float(np.corrcoef(rain[ok], ctrl_mean[ok])[0, 1]) if ok.sum() > 5 else float("nan")
    log("correlation, control NDVI vs Oct-May rain over years: %.2f (n=%d)" % (r_ctrl_rain, ok.sum()))

    # recovery -------------------------------------------------------------------
    res = recovery_analysis(P, NDVI_YEARS, fire_year, ctrl, natural)
    A = res["A"]
    sumA = summarize_A(A)
    km = km_recovery(A)
    coh = {}
    for Y in res["cohort"]:
        coh[int(Y)] = coh.get(int(Y), 0) + 1
    log("pixels entering the recovery analysis:", len(A), "| cohorts:", coh)

    # tables ---------------------------------------------------------------------
    def wcsv(name, rows):
        if not rows:
            return
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    wcsv("fire_by_year.csv", fire_rows)
    wcsv("fire_frequency.csv", freq_rows)
    wcsv("landcover_classes.csv", lc_rows)
    wcsv("fire_by_landcover.csv", fire_lc_rows)
    wcsv("ndvi_series.csv", [{"year": y, "ndvi_p90_control": round(float(ctrl_mean[i]), 4),
                              "ndvi_p90_burned_any": round(float(burned_mean[i]), 4) if not np.isnan(burned_mean[i]) else "",
                              "rain_oct_may_mm": round(float(rain[i]), 1) if not np.isnan(rain[i]) else ""}
                             for i, y in enumerate(NDVI_YEARS)])
    wcsv("recovery_adjusted_ratio_by_k.csv", sumA)
    wcsv("recovery_km_by_k.csv", km)
    wcsv("cohort_sizes.csv", [{"fire_year": k, "cells": v} for k, v in sorted(coh.items())])
    np.savez_compressed(os.path.join(OUT, "arrays.npz"), P=P, years=np.array(NDVI_YEARS), fire_count=fire_count,
                        fire_year=fire_year, natural=natural, ctrl=ctrl, inside=inside, A=A, cohort=res["cohort"])

    # figures --------------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.bar([r["year"] for r in fire_rows], [r["burned_km2_all"] for r in fire_rows], color="#c0504d", width=0.7)
        ax.set_ylabel("Burned area (km$^2$), Jun-Oct")
        ax.set_title("MCD64A1 burned area, Constantine wilaya")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_burned_area_by_year.png"), dpi=200); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 6))
        im = np.where(inside, np.minimum(fire_count, 4), np.nan)
        c = ax.imshow(im, cmap="YlOrRd", vmin=0, vmax=4)
        ax.contour(natural.astype(float), levels=[0.5], colors="k", linewidths=0.3)
        plt.colorbar(c, ax=ax, label="Number of fire years 2001-2025 (capped at 4)", shrink=0.7)
        ax.set_title("Fire frequency (black line: natural cells)"); ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_fire_frequency_map.png"), dpi=200); plt.close(fig)

        fig, axs = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
        axs[0].plot(NDVI_YEARS, ctrl_mean, color="#2c6e49", label="Unburned control")
        axs[0].plot(NDVI_YEARS, burned_mean, color="#c0504d", label="Burned at least once")
        axs[0].set_ylabel("Annual NDVI (p90)"); axs[0].legend(frameon=False)
        axs[1].bar(NDVI_YEARS, rain, color="#4a7ebb", width=0.7)
        axs[1].set_ylabel("Oct-May rain (mm)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_ndvi_series_and_rain.png"), dpi=200); plt.close(fig)

        if len(A):
            ks = [r["k"] for r in sumA if r.get("n", 0) > 0]
            fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
            axs[0].plot(ks, [r["median"] for r in sumA if r.get("n", 0) > 0], "o-", color="#c0504d")
            axs[0].fill_between(ks, [r["p25"] for r in sumA if r.get("n", 0) > 0],
                                [r["p75"] for r in sumA if r.get("n", 0) > 0], alpha=0.25, color="#c0504d")
            axs[0].axhline(1, color="grey", lw=0.8); axs[0].axhline(RECOVERY_THR, color="grey", lw=0.8, ls="--")
            axs[0].set_xlabel("Years after fire"); axs[0].set_ylabel("Control-adjusted NDVI ratio")
            axs[0].set_title("Median and interquartile range")
            axs[1].plot([r["k"] for r in km], [r["cum_recovered"] for r in km], "o-", color="#2c6e49")
            axs[1].set_ylim(0, 1); axs[1].set_xlabel("Years after fire")
            axs[1].set_ylabel("Cumulative share recovered"); axs[1].set_title("Cells with a dip in year 1")
            fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_recovery.png"), dpi=200); plt.close(fig)
    except Exception as e:
        log("figures failed:", e)

    # report ----------------------------------------------------------------------
    n_dip = km[0]["at_risk"] if km else 0
    a1 = sumA[0] if sumA and sumA[0].get("n", 0) else None
    lines = []
    lines.append("CONSTANTINE FEASIBILITY REPORT  (%s)" % datetime.date.today())
    lines.append("")
    lines.append("DATA")
    lines.append("  wilaya cells (250 m grid): %d (%.0f km2); natural cells (%s, not built in ESRI 2025): %d (%.0f km2)"
                 % (inside.sum(), inside.sum() * pix_km2, lc_name, natural.sum(), natural.sum() * pix_km2))
    lines.append("  fire months missing on disk: %s" % (months_missing if months_missing else "none"))
    lines.append("")
    lines.append("FIRE INVENTORY (MCD64A1, Jun-Oct, 2001-2025; 500 m resampled to 250 m)")
    lines.append("  natural cells burned exactly once: %d (about %d independent 500 m cells)" % (n_single, n_single // 4))
    lines.append("  natural cells burned 2+ times:     %d" % n_repeat)
    lines.append("  control cells (natural, never burned, not adjacent to a burn): %d" % n_ctrl)
    lines.append("  years with burned area: %s" % [r["year"] for r in fire_rows if r["burned_cells_all"] > 0])
    lines.append("")
    lines.append("RECOVERY (single-fire cells, control-adjusted)")
    lines.append("  cells entering the analysis: %d; cohorts (fire year: cells): %s" % (len(A), coh))
    if a1:
        lines.append("  year 1 after fire: median adjusted ratio %.2f (IQR %.2f-%.2f); share below %.2f: %.0f%%"
                     % (a1["median"], a1["p25"], a1["p75"], RECOVERY_THR, 100 * a1["share_below_thr"]))
    for r in sumA[1:]:
        if r.get("n", 0):
            lines.append("  year %d: n=%d median %.2f; share below %.2f: %.0f%%; below %.2f: %.0f%%"
                         % (r["k"], r["n"], r["median"], RECOVERY_THR, 100 * r["share_below_thr"], PERSIST_THR, 100 * r["share_below_persist"]))
    for r in km[1:]:
        lines.append("  KM cumulative recovery by year %d: %.0f%% (at risk %d, events %d)" % (r["k"], 100 * r["cum_recovered"], r["at_risk"], r["events"]))
    lines.append("  correlation control NDVI vs Oct-May rain: %.2f" % r_ctrl_rain)
    lines.append("")
    lines.append("READING (rules of thumb, not standards)")
    lines.append("  - Dip cells with 3+ observable post-fire years should be in the hundreds for a stable curve; here: %d dip cells." % n_dip)
    lines.append("  - Fire patches matter more than cells for independence: see fire_by_year.csv, column patches.")
    lines.append("  - If the dip is small or the median ratio is near 1 already in year 1, NDVI at 250 m may not resolve the burn at this site.")
    lines.append("")
    lines.append("LIMITS")
    lines.append("  - Fire only Jun-Oct (months on disk); burns outside these months are missed. MCD64A1 is 500 m and can miss small fires.")
    lines.append("  - NDVI is not QA-filtered; the annual 90th percentile reduces but does not remove cloud/aerosol artefacts.")
    lines.append("  - Natural-cover mask is a 2017-2020 map (not the 2000 baseline): cells converted before 2020 are missed.")
    lines.append("  - A fire in year Y happens after the spring peak, so the annual metric of year Y is pre-fire; the first affected year is Y+1.")
    lines.append("  - Controls are matched only on baseline NDVI (5 bins), not on slope, aspect, elevation or soil.")
    rep = "\n".join(lines)
    with open(os.path.join(OUT, "FEASIBILITY_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")
    log("\n" + rep)
    log("\nDone. Send me FEASIBILITY_report.txt, the CSV files and the four figures.")
    LOGF.close()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
