# -*- coding: utf-8 -*-
"""
21_East_feasibility.py
Event-study feasibility for "trajectories of degradation and recovery of forests and maquis
in eastern Algeria" (fire -> recovery of MODIS NDVI and NBR), run wilaya by wilaya and pooled.

Differences from 20_Constantine_feasibility.py
  * unit of analysis = fire PATCH (8-neighbour connected burned cells of one year), not the cell;
  * two indices: NDVI and NBR (NIR and MIR, band 7 of MYD13Q1), both QA-filtered
    (pixel reliability 0 or 1);
  * controls: natural cells with no fire up to Y+5 (later-burning cells are allowed), not within
    2 cells (500 m) of any burn in that window, matched on cover class x elevation tercile x baseline tercile;
  * leads (k = -3..0) to test pre-trends, and PLACEBO pseudo-patches drawn from the controls;
  * patch-level bootstrap confidence intervals, recovery = two consecutive years at ratio >= 0.90.

Usage:  python 21_East_feasibility.py [--wilayas Skikda,Jijel] [--selftest]
"""
import os, sys, glob, csv, math, datetime, warnings
import numpy as np

try:
    from osgeo import gdal, ogr, osr
    gdal.UseExceptions()
except ImportError:
    gdal = ogr = osr = None

# ----------------------------------------------------------------------------
OUT_ROOT = r"C:\Users\User25\Desktop\VEGETATION est\East_feasibility"
MODIS_ROOT = r"E:\MYD13Q1_NordALG_2002_2025\aligned_UTM32_250m"
FIRE_DIR = r"D:\DATA ALG_CLIP\Fire_Complete\MCD64A1_NordALG"
WC_CANDIDATES = [r"D:\DATA ALG_CLIP\LC\WorldCover_2020\WorldCover_2020_NordALG_tiles.vrt",
                 r"D:\DATA ALG_CLIP\15_WorldCover_2020\WorldCover_2020_NordALG.tif"]
ESRI_2025 = r"D:\DATA ALG_CLIP\LC\ESRI_LULC_10M_NORD_ALGERIE\Esri_LULC_10m_2025_Nord_Algerie.tif"
DEM_PATH = r"D:\DATA ALG_CLIP\04_Relief_DEM\DEM_Mosaic_NordALG.tif"
WILAYA_SHP = r"C:\Users\User25\Desktop\Articles\big\Disertification\limites wilaya\nord.shp"
DEFAULT_WILAYAS = ["Skikda", "Jijel"]

NDVI_YEARS = list(range(2003, 2026))
FIRE_YEARS = list(range(2001, 2026))
FIRE_MONTHS = [6, 7, 8, 9, 10]
MIN_VALID_COMPOSITES = 8
PRE = 3
KMAX = 5
KS = list(range(-PRE, KMAX + 1))            # -3 .. 5  (9 columns)
THR = 0.90
PERSIST = 0.80
MIN_CELLS_PER_PATCH = 4                     # cohort cells with valid ratios needed to keep a patch
MIN_CTRL_PER_STRATUM = 20
WC_NATURAL = (10, 20)
ESRI_BUILT = 7
FILL = -2147483648.0
NBOOT = 1000
NREP_PLACEBO = 10
RNG_SEED = 20261125

LOGF = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOGF:
        LOGF.write(s + "\n")
        LOGF.flush()


# ----------------------------------------------------------------------------
# numerical core
# ----------------------------------------------------------------------------
def annual_p90(stack, min_valid=MIN_VALID_COMPOSITES):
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


def adj_ratios(P, years, Y, cells, ctrl, base, cls, elev_t):
    """
    Control-adjusted ratio a_k for every cell in `cells`, k = -3..5.
    a_k = (P[Y+k] / base) / mean ratio of controls in the same stratum
    stratum = cover class (0/1) x elevation tercile (0..2) x baseline-NDVI tercile of the controls (0..2)
    Returns (coords (n,2), a (n,9)) or (None, None).
    """
    okc = ctrl & ~np.isnan(base) & (base > 0.05)
    if okc.sum() < 100:
        return None, None
    q = np.quantile(base[okc], [1 / 3, 2 / 3])
    bin_t = np.digitize(np.nan_to_num(base, nan=0.0), q)
    strata = cls * 9 + elev_t * 3 + bin_t
    okt = cells & ~np.isnan(base) & (base > 0.05)
    coords = np.argwhere(okt)
    if len(coords) == 0:
        return None, None
    a = np.full((len(coords), len(KS)), np.nan)
    for j, k in enumerate(KS):
        t = Y + k
        if t not in years:
            continue
        ratio = P[years.index(t)] / base
        m = okc & ~np.isnan(ratio)
        sums = np.bincount(strata[m], weights=ratio[m], minlength=18)
        cnts = np.bincount(strata[m], minlength=18)
        rc = np.where(cnts >= MIN_CTRL_PER_STRATUM, sums / np.maximum(cnts, 1), np.nan)
        a[:, j] = ratio[coords[:, 0], coords[:, 1]] / rc[strata[coords[:, 0], coords[:, 1]]]
    return coords, a


def _dilate(m, it):
    from scipy import ndimage
    return ndimage.binary_dilation(m, iterations=it)


def patch_means(labels, a):
    """labels (n,), a (n,K) -> list of (label, ncells, mean row) keeping patches with enough valid cells."""
    out = []
    for lab in np.unique(labels):
        sel = labels == lab
        n = int(sel.sum())
        sub = a[sel]
        valid = np.sum(~np.isnan(sub), axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = np.nanmean(sub, axis=0)
        m[valid < MIN_CELLS_PER_PATCH] = np.nan
        if np.sum(~np.isnan(m)) >= 3 and not np.isnan(m[KS.index(1)]):
            out.append((int(lab), n, m))
    return out


def analyse_region(P, years, burn, natural, cls, elev, nrep=NREP_PLACEBO, seed=RNG_SEED):
    """
    P (T,h,w) annual index (p90); burn: dict year -> bool (h,w); natural bool; cls int (0/1); elev float.
    Returns rows for real patches and pseudo patches: dict(kind, year, patch, ncells, a=[9])
    """
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    h, w = natural.shape
    fire_count = np.zeros((h, w), int)
    fire_year = np.zeros((h, w), int)
    for y, b in burn.items():
        fire_count += b.astype(int)
    for y, b in burn.items():
        fire_year[(fire_count == 1) & b] = y
    e = elev[natural & ~np.isnan(elev)]
    if e.size < 50:
        elev_t = np.zeros((h, w), int)
    else:
        eq = np.quantile(e, [1 / 3, 2 / 3])
        elev_t = np.digitize(np.nan_to_num(elev, nan=float(np.median(e))), eq)
    rows = []
    s33 = np.ones((3, 3), bool)
    for Y in sorted(set(int(v) for v in np.unique(fire_year) if v > 0)):
        if Y - PRE < years[0] or Y + 1 > years[-1]:
            continue
        cohort = natural & (fire_count == 1) & (fire_year == Y)
        if cohort.sum() < MIN_CELLS_PER_PATCH:
            continue
        win_any = np.zeros((h, w), bool)
        for y, b in burn.items():
            if y <= Y + KMAX:
                win_any |= b
        near = _dilate(win_any, 2)
        ctrl = natural & ~near
        base = mean_of_years(P, years, Y - PRE, Y, PRE)
        lab, nlab = ndimage.label(burn[Y], structure=s33)
        coords, a = adj_ratios(P, years, Y, cohort, ctrl, base, cls, elev_t)
        if coords is None:
            continue
        labs = lab[coords[:, 0], coords[:, 1]]
        pm = patch_means(labs, a)
        for (l, n, m) in pm:
            rows.append({"kind": "real", "year": Y, "patch": l, "ncells": n, "a": m})
        npatch = max(3, len(pm))
        # placebo pseudo-patches: random 3x3 blocks fully inside the controls
        centres = np.argwhere(ndimage.binary_erosion(ctrl, structure=s33))
        if len(centres) < 50:
            continue
        for rep in range(nrep):
            picked = []
            order = rng.permutation(len(centres))
            for i in order:
                c = centres[i]
                if all(max(abs(c[0] - p[0]), abs(c[1] - p[1])) > 6 for p in picked):
                    picked.append(c)
                if len(picked) >= npatch:
                    break
            pseudo = np.zeros((h, w), bool)
            plab = np.zeros((h, w), int)
            for idx, c in enumerate(picked):
                pseudo[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2] = True
                plab[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2] = idx + 1
            ctrl_p = ctrl & ~_dilate(pseudo, 2)
            pc, pa = adj_ratios(P, years, Y, pseudo, ctrl_p, base, cls, elev_t)
            if pc is None:
                continue
            for (l, n, m) in patch_means(plab[pc[:, 0], pc[:, 1]], pa):
                rows.append({"kind": "pseudo", "year": Y, "patch": 1000 * (rep + 1) + l, "ncells": n, "a": m})
    return rows


def km_patches(M, thr=THR):
    """M (n, 9): patch-level ratios. Dip patches: a_1 < thr. Event = first year of two consecutive years >= thr (k >= 2)."""
    i1 = KS.index(1)
    A = M[:, i1:i1 + 5]                       # k = 1..5
    dip = (~np.isnan(A[:, 0])) & (A[:, 0] < thr)
    D = A[dip]
    times, ev = [], []
    for row in D:
        t, e = None, False
        for ki in range(1, 4):                # k = 2..4 as first year of the pair
            if (not np.isnan(row[ki])) and row[ki] >= thr and (not np.isnan(row[ki + 1])) and row[ki + 1] >= thr:
                t, e = ki + 1, True
                break
        if not e:
            obs = np.where(~np.isnan(row))[0]
            if len(obs) == 0:
                continue
            t = int(obs.max()) + 1
        times.append(t)
        ev.append(e)
    times, ev = np.array(times, dtype=int), np.array(ev, dtype=bool)
    S = 1.0
    out = {1: 0.0}
    for k in range(2, 6):
        at = int(np.sum(times >= k))
        ne = int(np.sum((times == k) & ev))
        if at > 0:
            S *= (1 - ne / at)
        out[k] = 1 - S
    return out, int(dip.sum())


def stats_from_M(M):
    st = {}
    for j, k in enumerate(KS):
        v = M[:, j]
        v = v[~np.isnan(v)]
        st["med_%d" % k] = float(np.median(v)) if len(v) else np.nan
        st["n_%d" % k] = int(len(v))
    i3 = KS.index(3)
    v3 = M[:, i3]
    v3 = v3[~np.isnan(v3)]
    st["below90_k3"] = float(np.mean(v3 < THR)) if len(v3) else np.nan
    st["below80_k3"] = float(np.mean(v3 < PERSIST)) if len(v3) else np.nan
    st["n_below90_k3"] = int(np.sum(v3 < THR))
    st["n_below80_k3"] = int(np.sum(v3 < PERSIST))
    i1 = KS.index(1)
    v1 = M[:, i1]
    v1 = v1[~np.isnan(v1)]
    st["below90_k1"] = float(np.mean(v1 < THR)) if len(v1) else np.nan
    km, ndip = km_patches(M)
    for k in range(2, 6):
        st["km_%d" % k] = km[k]
    st["n_dip"] = ndip
    return st


def bootstrap(M, nboot=NBOOT, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    n = len(M)
    keys = None
    vals = []
    for _ in range(nboot):
        idx = rng.integers(0, n, n)
        s = stats_from_M(M[idx])
        if keys is None:
            keys = [k for k in s if not k.startswith("n_")]
        vals.append([s[k] for k in keys])
    vals = np.array(vals, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo = np.nanpercentile(vals, 2.5, axis=0)
        hi = np.nanpercentile(vals, 97.5, axis=0)
    return {k: (float(lo[i]), float(hi[i])) for i, k in enumerate(keys)}


# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(3)
    years = list(range(2003, 2026))
    h = w = 140
    base0 = rng.uniform(0.4, 0.8, (h, w))
    f = {y: 1 + rng.normal(0, 0.10) for y in years}
    P = np.stack([base0 * f[y] * (1 + rng.normal(0, 0.03, (h, w))) for y in years]).astype("float32")
    burn = {y: np.zeros((h, w), bool) for y in FIRE_YEARS}
    cls = (rng.random((h, w)) < 0.4).astype(int)
    elev = np.add.outer(np.arange(h), np.arange(w)).astype(float)
    mult_rec = {1: 0.5, 2: 0.65, 3: 0.8, 4: 0.95, 5: 1.0}
    mult_per = {1: 0.5, 2: 0.55, 3: 0.58, 4: 0.6, 5: 0.6}
    centres = [(15, 15, 2009), (15, 50, 2010), (15, 85, 2011), (50, 15, 2012), (50, 50, 2013),
               (50, 85, 2014), (85, 15, 2015), (85, 50, 2016), (85, 85, 2017), (120, 15, 2009)]
    truth_rec = []
    for i, (r, c, Y) in enumerate(centres):
        rec = (i % 10) < 7                                       # 7 of 10 recover
        truth_rec.append(rec)
        burn[Y][r:r + 5, c:c + 5] = True
        for k in range(1, 6):
            t = years.index(Y + k)
            m = mult_rec[k] if rec else mult_per[k]
            P[t][r:r + 5, c:c + 5] *= m
    natural = np.ones((h, w), bool)
    rows = analyse_region(P, years, burn, natural, cls, elev, nrep=5)
    real = np.array([r["a"] for r in rows if r["kind"] == "real"])
    pseudo = np.array([r["a"] for r in rows if r["kind"] == "pseudo"])
    print("patches real/pseudo:", len(real), len(pseudo))
    sr, sp = stats_from_M(real), stats_from_M(pseudo)
    print("real   med k=-3..5:", [round(sr["med_%d" % k], 2) for k in KS])
    print("pseudo med k=-3..5:", [round(sp["med_%d" % k], 2) for k in KS])
    print("real KM:", [round(sr["km_%d" % k], 2) for k in range(2, 6)], "dip patches", sr["n_dip"])
    print("pseudo share below 0.90 at k=1: %.2f" % sp["below90_k1"])
    assert len(real) == 10, len(real)
    assert abs(sr["med_1"] - 0.5) < 0.06
    assert abs(sp["med_1"] - 1.0) < 0.05 and abs(sp["med_-2"] - 1.0) < 0.05
    assert sp["below90_k1"] < 0.15
    assert 0.55 < sr["km_5"] < 0.85, sr["km_5"]
    ci = bootstrap(real, nboot=200)
    assert ci["km_5"][0] < sr["km_5"] < ci["km_5"][1] + 1e-9
    print("SELFTEST OK")


# ----------------------------------------------------------------------------
# GDAL input
# ----------------------------------------------------------------------------
def open_no_ovr(path):
    try:
        return gdal.OpenEx(path, gdal.OF_RASTER, open_options=["OVERVIEW_LEVEL=NONE"])
    except Exception:
        return gdal.Open(path)


def warp_window(src, gt, proj, x0, y0, w, h, alg, dtype, dst_nodata=None):
    bounds = (gt[0] + x0 * gt[1], gt[3] + (y0 + h) * gt[5], gt[0] + (x0 + w) * gt[1], gt[3] + y0 * gt[5])
    kw = dict(format="MEM", dstSRS=proj, outputBounds=bounds, width=w, height=h, resampleAlg=alg, outputType=dtype)
    if dst_nodata is not None:
        kw["dstNodata"] = dst_nodata
    ds = gdal.Warp("", src, **kw)
    arr = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    return arr


def load_polygon(name, ref_proj):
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
    names = []
    chosen = None
    for f in lyr:
        vals = [str(f.GetField(i)).strip() for i in range(len(fields))]
        names.append(vals[fields.index("name_en")] if "name_en" in fields else vals)
        if any(v.lower() == name.lower() for v in vals):
            chosen = f.Clone()
    if chosen is None:
        raise RuntimeError("Wilaya '%s' not found. Names in the shapefile: %s" % (name, names))
    g = chosen.GetGeometryRef().Clone()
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


def read_year(year, x0, y0, w, h, inside):
    files = sorted(glob.glob(os.path.join(MODIS_ROOT, str(year), "MYD13Q1_A%d*_aligned_12bands.vrt" % year)))
    nd_l, nb_l, kept = [], [], []
    for fpath in files:
        try:
            ds = gdal.Open(fpath)
            rd = lambda i: ds.GetRasterBand(i).ReadAsArray(x0, y0, w, h).astype("float64")
            ndvi, nir, mir, rel = rd(1), rd(5), rd(7), rd(12)
            ds = None
        except Exception as e:
            log("  read failed", os.path.basename(fpath), e)
            continue
        valid = (ndvi != FILL) & (nir != FILL) & (mir != FILL) & (rel >= 0) & (rel <= 1)
        ndvi, nir, mir = ndvi * 1e-4, nir * 1e-4, mir * 1e-4
        okn = valid & (ndvi >= -0.2) & (ndvi <= 1.0)
        den = nir + mir
        okb = valid & (nir > 0) & (mir > 0) & (den > 0)
        nd = np.where(okn, ndvi, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            nb = np.where(okb, (nir - mir) / den, np.nan)
        nd_l.append(nd)
        nb_l.append(nb)
        kept.append(float(np.mean(okn[inside])) if inside.any() else np.nan)
    if not nd_l:
        return None, None, 0, np.nan
    return np.stack(nd_l).astype("float32"), np.stack(nb_l).astype("float32"), len(nd_l), float(np.mean(kept))


def prepare_wilaya(name, gt, proj, W, H):
    geom = load_polygon(name, proj)
    minx, maxx, miny, maxy = geom.GetEnvelope()
    x0 = max(0, int(math.floor((minx - gt[0]) / gt[1])) - 1)
    x1 = min(W, int(math.ceil((maxx - gt[0]) / gt[1])) + 1)
    y0 = max(0, int(math.floor((maxy - gt[3]) / gt[5])) - 1)
    y1 = min(H, int(math.ceil((miny - gt[3]) / gt[5])) + 1)
    w, h = x1 - x0, y1 - y0
    inside = polygon_mask(geom, gt, x0, y0, w, h)
    log("[%s] window %d %d %d %d | cells inside %d (%.0f km2)" % (name, x0, y0, w, h, inside.sum(), inside.sum() * abs(gt[1] * gt[5]) / 1e6))
    # land cover
    wc = None
    for cand in WC_CANDIDATES:
        if not os.path.exists(cand):
            continue
        try:
            src = open_no_ovr(cand)
            a = warp_window(src, gt, proj, x0, y0, w, h, "mode", gdal.GDT_Byte, dst_nodata=0)
            src = None
        except Exception as e:
            log("  WorldCover failed", cand, e)
            continue
        share = float(np.mean(a[inside] > 0))
        log("  WorldCover %s: non-zero share %.2f" % (os.path.basename(cand), share))
        if share >= 0.5:
            wc = a
            break
    if wc is None:
        raise RuntimeError("No valid WorldCover for " + name)
    built = np.zeros((h, w), bool)
    try:
        src = open_no_ovr(ESRI_2025)
        es = warp_window(src, gt, proj, x0, y0, w, h, "mode", gdal.GDT_Byte, dst_nodata=0)
        built = (es == ESRI_BUILT)
    except Exception as e:
        log("  ESRI 2025 not used:", e)
    natural = np.isin(wc, WC_NATURAL) & inside & ~built
    cls = (wc == 20).astype(int)
    # elevation
    try:
        src = open_no_ovr(DEM_PATH)
        elev = warp_window(src, gt, proj, x0, y0, w, h, "average", gdal.GDT_Float32, dst_nodata=-9999).astype("float32")
        elev[elev < -500] = np.nan
        log("  elevation: median %.0f m on natural cells" % np.nanmedian(elev[natural]) if natural.any() else "  elevation read")
    except Exception as e:
        log("  DEM not used:", e)
        elev = np.zeros((h, w), "float32")
    # fire
    burn = {}
    miss = []
    for y in FIRE_YEARS:
        b = np.zeros((h, w), bool)
        for m in FIRE_MONTHS:
            fp = os.path.join(FIRE_DIR, "MCD64A1_%d%02d_NordALG.tif" % (y, m))
            if not os.path.exists(fp):
                miss.append("%d-%02d" % (y, m))
                continue
            try:
                a = warp_window(fp, gt, proj, x0, y0, w, h, "near", gdal.GDT_Float32, dst_nodata=-9999)
            except Exception as e:
                miss.append("%d-%02d" % (y, m))
                continue
            b |= (a >= 1) & (a <= 366)
        burn[y] = b & inside
    log("  fire files missing:", miss if miss else "none")
    # indices
    Pn, Pb = [], []
    for y in NDVI_YEARS:
        nd, nb, n, kept = read_year(y, x0, y0, w, h, natural if natural.any() else inside)
        if nd is None:
            Pn.append(np.full((h, w), np.nan, "float32"))
            Pb.append(np.full((h, w), np.nan, "float32"))
            log("  no composites", y)
            continue
        Pn.append(annual_p90(nd))
        Pb.append(annual_p90(nb))
        log("  %d: %d composites, QA-kept share of natural cells %.2f" % (y, n, kept))
    return dict(name=name, inside=inside, natural=natural, cls=cls, elev=elev, burn=burn,
                Pn=np.stack(Pn), Pb=np.stack(Pb), pix_km2=abs(gt[1] * gt[5]) / 1e6)


def wcsv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def fire_regime(reg):
    nat, burn = reg["natural"], reg["burn"]
    fc = np.zeros(nat.shape, int)
    for b in burn.values():
        fc += b.astype(int)
    rows = []
    for k in range(0, 6):
        sel = (fc == k) if k < 5 else (fc >= 5)
        rows.append({"wilaya": reg["name"], "fires_2001_2025": str(k) if k < 5 else "5+", "natural_cells": int((sel & nat).sum())})
    # interval between first and second fire for cells burned exactly twice
    ys = np.array(FIRE_YEARS)
    stack = np.stack([burn[y] for y in FIRE_YEARS])
    two = (stack.sum(0) == 2) & nat
    gaps = []
    for r, c in np.argwhere(two):
        yy = ys[stack[:, r, c]]
        gaps.append(int(yy[1] - yy[0]))
    hist = {g: gaps.count(g) for g in sorted(set(gaps))}
    return rows, hist, fc


def main():
    global LOGF
    wil = DEFAULT_WILAYAS
    for i, a in enumerate(sys.argv):
        if a == "--wilayas" and i + 1 < len(sys.argv):
            wil = [s.strip() for s in sys.argv[i + 1].split(",") if s.strip()]
    os.makedirs(OUT_ROOT, exist_ok=True)
    LOGF = open(os.path.join(OUT_ROOT, "run_log_%s.txt" % datetime.datetime.now().strftime("%H%M%S")), "w", encoding="utf-8")
    log("started", datetime.datetime.now().isoformat(timespec="seconds"), "wilayas:", wil)
    if gdal is None:
        raise SystemExit("GDAL not found in this Python.")
    ref = None
    for y in NDVI_YEARS:
        fs = sorted(glob.glob(os.path.join(MODIS_ROOT, str(y), "MYD13Q1_A%d*_aligned_12bands.vrt" % y)))
        if fs:
            ref = fs[0]
            break
    ds = gdal.Open(ref)
    gt, proj, W, H = ds.GetGeoTransform(), ds.GetProjection(), ds.RasterXSize, ds.RasterYSize
    ds = None
    log("reference grid", W, "x", H)

    pooled = {"NDVI": [], "NBR": []}
    summary_rows = []
    for name in wil:
        odir = os.path.join(OUT_ROOT, name)
        os.makedirs(odir, exist_ok=True)
        try:
            reg = prepare_wilaya(name, gt, proj, W, H)
        except Exception as e:
            log("[%s] FAILED: %s" % (name, e))
            continue
        fr, hist, fc = fire_regime(reg)
        wcsv(os.path.join(odir, "fire_frequency_natural.csv"), fr)
        log("[%s] natural cells %d (%.0f km2); fire frequency (cells): %s; gaps between 2 fires (years:cells): %s"
            % (name, reg["natural"].sum(), reg["natural"].sum() * reg["pix_km2"], {r["fires_2001_2025"]: r["natural_cells"] for r in fr}, hist))
        wcsv(os.path.join(odir, "natural_fire_by_year.csv"),
             [{"year": y, "natural_burned_cells": int((reg["burn"][y] & reg["natural"]).sum())} for y in FIRE_YEARS])
        for idx_name, P in (("NDVI", reg["Pn"]), ("NBR", reg["Pb"])):
            rows = analyse_region(P, NDVI_YEARS, reg["burn"], reg["natural"], reg["cls"], reg["elev"])
            real = [r for r in rows if r["kind"] == "real"]
            pseudo = [r for r in rows if r["kind"] == "pseudo"]
            log("[%s] %s: real patches %d, pseudo patches %d" % (name, idx_name, len(real), len(pseudo)))
            for r in rows:
                r["wilaya"] = name
                r["index"] = idx_name
            pooled[idx_name].extend(rows)
            out = []
            for r in rows:
                d = {"wilaya": name, "index": idx_name, "kind": r["kind"], "fire_year": r["year"], "patch": r["patch"], "cohort_cells": r["ncells"]}
                for j, k in enumerate(KS):
                    d["a_k%+d" % k] = round(float(r["a"][j]), 4) if not np.isnan(r["a"][j]) else ""
                out.append(d)
            wcsv(os.path.join(odir, "patches_%s.csv" % idx_name), out)

    # pooled analysis ------------------------------------------------------
    pdir = os.path.join(OUT_ROOT, "POOLED")
    os.makedirs(pdir, exist_ok=True)
    lines = ["EAST FEASIBILITY REPORT  (%s)  wilayas: %s" % (datetime.date.today(), ", ".join(wil)), ""]
    figs = {}
    for idx_name in ("NDVI", "NBR"):
        rows = pooled[idx_name]
        real = np.array([r["a"] for r in rows if r["kind"] == "real"])
        pseudo = np.array([r["a"] for r in rows if r["kind"] == "pseudo"])
        if len(real) < 3:
            lines.append("%s: fewer than 3 usable patches (%d)" % (idx_name, len(real)))
            continue
        sr, sp = stats_from_M(real), stats_from_M(pseudo) if len(pseudo) else {}
        ci = bootstrap(real)
        by_w = {}
        for r in rows:
            if r["kind"] == "real":
                by_w[r["wilaya"]] = by_w.get(r["wilaya"], 0) + 1
        lines.append("%s  (QA-filtered p90 of 16-day composites)" % idx_name)
        lines.append("  usable fire patches: %d  (%s)" % (len(real), by_w))
        lines.append("  leads k=-3..0, median ratio: %s" % [round(sr["med_%d" % k], 3) for k in range(-3, 1)])
        if sp:
            lines.append("  placebo leads:             %s" % [round(sp["med_%d" % k], 3) for k in range(-3, 1)])
        for k in range(1, 6):
            lo, hi = ci.get("med_%d" % k, (np.nan, np.nan))
            ps = (" | placebo %.3f" % sp["med_%d" % k]) if sp else ""
            lines.append("  year +%d: median %.3f (95%% CI %.3f-%.3f), n=%d%s" % (k, sr["med_%d" % k], lo, hi, sr["n_%d" % k], ps))
        lines.append("  share of patches below 0.90 at year +1: %.0f%% (placebo %.0f%%)" % (100 * sr["below90_k1"], 100 * sp.get("below90_k1", np.nan)))
        lines.append("  year +3: below 0.90: %d patches (%.0f%%, CI %.0f-%.0f%%); below 0.80: %d patches (%.0f%%)"
                     % (sr["n_below90_k3"], 100 * sr["below90_k3"], 100 * ci["below90_k3"][0], 100 * ci["below90_k3"][1],
                        sr["n_below80_k3"], 100 * sr["below80_k3"]))
        lines.append("  dip patches (year +1 < 0.90): %d; Kaplan-Meier cumulative recovery (two consecutive years >= 0.90): %s"
                     % (sr["n_dip"], {k: "%.0f%% (CI %.0f-%.0f%%)" % (100 * sr["km_%d" % k], 100 * ci["km_%d" % k][0], 100 * ci["km_%d" % k][1]) for k in range(2, 6)}))
        ok1 = len(real) >= 50
        ok2 = sr["n_below90_k3"] >= 15
        lines.append("  heuristic criteria set beforehand: >=50 patches: %s; >=15 patches not recovered at +3: %s" % ("YES" if ok1 else "NO", "YES" if ok2 else "NO"))
        lines.append("")
        figs[idx_name] = (real, pseudo, sr, sp, ci)
        # tables
        tab = []
        for j, k in enumerate(KS):
            v = real[:, j]
            v = v[~np.isnan(v)]
            tab.append({"index": idx_name, "k": k, "n_patches": len(v), "median": round(float(np.median(v)), 4) if len(v) else "",
                        "ci_lo": round(ci["med_%d" % k][0], 4) if "med_%d" % k in ci else "",
                        "ci_hi": round(ci["med_%d" % k][1], 4) if "med_%d" % k in ci else "",
                        "placebo_median": round(sp["med_%d" % k], 4) if sp else ""})
        wcsv(os.path.join(pdir, "event_study_%s.csv" % idx_name), tab)
    lines += ["LIMITS",
              "  - Natural-cover mask: WorldCover 2020 tree/shrub minus ESRI 2025 built (not a 2000 baseline).",
              "  - Fire: MCD64A1 (Jun-Oct only, 500 m), single-fire cells only; repeated fires are analysed separately later.",
              "  - Placebo patches are random 3x3 blocks from the controls: they test the matching, not unobserved confounding.",
              "  - Burned cells are not randomly assigned; matching removes shared climate and observed site differences only."]
    rep = "\n".join(lines)
    with open(os.path.join(pdir, "EAST_FEASIBILITY_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")
    log("\n" + rep)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if figs:
            fig, axs = plt.subplots(1, len(figs), figsize=(5.5 * len(figs), 4), squeeze=False)
            for ax, (nm, (real, pseudo, sr, sp, ci)) in zip(axs[0], figs.items()):
                med = [sr["med_%d" % k] for k in KS]
                ax.plot(KS, med, "o-", color="#c0504d", label="Burned patches")
                lo = [ci["med_%d" % k][0] if "med_%d" % k in ci else np.nan for k in KS]
                hi = [ci["med_%d" % k][1] if "med_%d" % k in ci else np.nan for k in KS]
                ax.fill_between(KS, lo, hi, color="#c0504d", alpha=0.2)
                if sp:
                    ax.plot(KS, [sp["med_%d" % k] for k in KS], "s--", color="grey", label="Placebo patches")
                ax.axhline(1, color="k", lw=0.6); ax.axhline(THR, color="k", lw=0.6, ls=":")
                ax.axvline(0.5, color="k", lw=0.6, ls=":")
                ax.set_title("%s, control-adjusted ratio" % nm); ax.set_xlabel("Years from fire year"); ax.set_ylabel("Ratio to pre-fire baseline")
                ax.legend(frameon=False)
            fig.tight_layout(); fig.savefig(os.path.join(pdir, "fig_event_study.png"), dpi=200); plt.close(fig)
            fig, axs = plt.subplots(1, len(figs), figsize=(5.5 * len(figs), 3.8), squeeze=False)
            for ax, (nm, (real, pseudo, sr, sp, ci)) in zip(axs[0], figs.items()):
                ks = [1, 2, 3, 4, 5]
                ax.plot(ks, [0.0] + [sr["km_%d" % k] for k in range(2, 6)], "o-", color="#2c6e49")
                ax.fill_between(ks, [0.0] + [ci["km_%d" % k][0] for k in range(2, 6)], [0.0] + [ci["km_%d" % k][1] for k in range(2, 6)], color="#2c6e49", alpha=0.2)
                ax.set_ylim(0, 1); ax.set_title("%s: cumulative recovery of dip patches" % nm); ax.set_xlabel("Years after fire")
            fig.tight_layout(); fig.savefig(os.path.join(pdir, "fig_recovery_km.png"), dpi=200); plt.close(fig)
    except Exception as e:
        log("figures failed:", e)
    log("Done.")
    LOGF.close()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
