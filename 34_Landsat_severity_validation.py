# -*- coding: utf-8 -*-
"""
34_Landsat_severity_validation.py - validation of the MODIS-based immediate dNBR (script 26) against Landsat Collection 2 Level-2 dNBR
on a stratified sample of fire patches.

For each sampled patch (stratified by MODIS-dNBR tercile and spread over fire years):
  1  burn day of year = median MCD64A1 burn date in a 5 x 5 window around the patch centroid (monthly files June-October);
  2  Landsat scenes (Planetary Computer STAC API, collection landsat-c2-l2, public, anonymous SAS token) before and after the burn date:
     the nearest clear scene on each side within 75 days (>= 60% valid pixels in the patch disk; QA_PIXEL fill/cloud/shadow masked);
  3  NBR = (NIR - SWIR2)/(NIR + SWIR2) from assets nir08 and swir22 (scale 0.0000275, offset -0.2), all warped to a common 30 m UTM 32N grid;
  4  Landsat dNBR = mean over the patch disk (equal-area radius, >= 300 m) of NBR(pre) - NBR(post), minus the median change in a surrounding
     ring (0.6-2 km outside the disk, pixels with dNBR < 0.15 only) as a local control (background phenology, like the control adjustment of MODIS).
Outputs (Landsat_validation folder): landsat_sample.csv (resumable), LANDSAT_VALIDATION_report.txt, fig_landsat_vs_modis.png
  - Spearman correlation Landsat vs MODIS dNBR (cluster-bootstrap CI), tercile agreement and weighted kappa, and whether Landsat dNBR
    relates to recovery (NBR ratio at +2, +3, +5) in the same way as MODIS dNBR.
Needs internet on this computer and the MCD64A1 monthly files.   Usage: python 34_Landsat_severity_validation.py [--n 200] [--analyse-only] [--selftest]
"""
import os, sys, csv, json, math, time, datetime, urllib.request
import numpy as np

ROOT = r"C:\Users\User25\Desktop\VEGETATION est"
P_CSV = os.path.join(ROOT, "Robustness_review", "POOLED", "patches_B2.csv")
CLIM = os.path.join(ROOT, "Climate_drought_drivers", "POOLED", "patch_climate.csv")
FIRE_DIR = r"D:\DATA ALG_CLIP\Fire_Complete\MCD64A1_NordALG"
OUT = os.path.join(ROOT, "Landsat_validation")
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"
GAP_DAYS = 75
PX = 30.0
FIELDS = ["wilaya", "fire_year", "patch", "lon", "lat", "cells", "burn_doy", "pre_date", "post_date", "pre_platform", "post_platform", "valid_pre", "valid_post",
          "L_dNBR_raw", "L_dNBR_adj", "ring_bg", "M_dNBR", "M_RdNBR", "NBR_k+2", "NBR_k+3", "NBR_k+5", "status"]


def log(*a):
    print(" ".join(str(x) for x in a), flush=True)


def f(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------ pure array logic (tested in the self-test)
def nbr_from_dn(nir_dn, swir_dn, qa):
    """Landsat C2 L2 DN -> NBR and validity. QA_PIXEL bits 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 shadow."""
    bad = (qa & 0b11111) != 0
    nir = nir_dn.astype("float64") * 0.0000275 - 0.2
    sw = swir_dn.astype("float64") * 0.0000275 - 0.2
    ok = (~bad) & (nir_dn > 0) & (swir_dn > 0) & (nir + sw > 0.01)
    nbr = np.where(ok, (nir - sw) / np.where(ok, nir + sw, 1), np.nan)
    return nbr


def patch_dnbr(nbr_pre, nbr_post, xs, ys, r_m, ring_in=600.0, ring_out=2000.0, min_valid=0.6):
    """xs, ys: pixel-centre coordinates (m) relative to the centroid. Returns dict or None."""
    rr = np.hypot(xs, ys)
    disk = rr <= r_m
    ring = (rr >= r_m + ring_in) & (rr <= r_m + ring_out)
    d = nbr_pre - nbr_post
    vp = float(np.mean(~np.isnan(nbr_pre[disk]))) if disk.any() else 0.0
    vq = float(np.mean(~np.isnan(nbr_post[disk]))) if disk.any() else 0.0
    ok = disk & ~np.isnan(d)
    if vp < min_valid or vq < min_valid or ok.sum() < 3:
        return {"status": "too few valid pixels", "valid_pre": vp, "valid_post": vq}
    raw = float(np.mean(d[ok]))
    rg = ring & ~np.isnan(d) & (d < 0.15)
    bg = float(np.median(d[rg])) if rg.sum() >= 20 else np.nan
    return {"status": "ok", "raw": raw, "bg": bg, "adj": raw - bg if not np.isnan(bg) else np.nan, "valid_pre": vp, "valid_post": vq}


def wkappa(a, b, k=3):
    a, b = np.asarray(a, int), np.asarray(b, int)
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    n = O.sum()
    W = np.array([[abs(i - j) / (k - 1) for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / n
    return 1 - (W * O).sum() / (W * E).sum(), O


def spearman(x, y):
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    return (float(stats.spearmanr(x[ok], y[ok])[0]) if ok.sum() > 10 else np.nan), int(ok.sum())


def boot_rho(x, y, cl, nboot=1000, seed=34):
    rng = np.random.default_rng(seed)
    uc = np.unique(cl)
    mem = {c: np.nonzero(cl == c)[0] for c in uc}
    out = []
    for _ in range(nboot):
        ii = np.concatenate([mem[c] for c in rng.choice(uc, len(uc), replace=True)])
        out.append(spearman(x[ii], y[ii])[0])
    return np.nanpercentile(out, [2.5, 97.5])


# ------------------------------------------------------------------ analysis
def analyse(csvp, outdir):
    rows = [r for r in read_csv(csvp) if r.get("status") == "ok"]
    L = ["LANDSAT VALIDATION OF MODIS dNBR (%s)" % datetime.date.today().isoformat(), "", "patches with a valid Landsat dNBR: %d" % len(rows)]
    if len(rows) < 20:
        L.append("too few patches for statistics")
    else:
        Ld = np.array([f(r["L_dNBR_adj"]) for r in rows]); Lr = np.array([f(r["L_dNBR_raw"]) for r in rows])
        Md = np.array([f(r["M_dNBR"]) for r in rows]); Mr = np.array([f(r["M_RdNBR"]) for r in rows])
        cl = np.array(["%s_%s" % (r["wilaya"], r["fire_year"]) for r in rows])
        pg = np.array([abs((datetime.date.fromisoformat(r["pre_date"]) - datetime.date.fromisoformat(r["post_date"])).days) for r in rows])
        L.append("median gap between the two Landsat scenes: %d days (IQR %d-%d)" % (np.median(pg), *np.percentile(pg, [25, 75])))
        L.append("")
        L.append("A. Agreement of severity")
        for nm, x in (("Landsat dNBR (ring-adjusted)", Ld), ("Landsat dNBR (raw)", Lr)):
            r, n = spearman(x, Md)
            lo, hi = boot_rho(x, Md, cl)
            r2, _ = spearman(x, Mr)
            L.append("  %s vs MODIS dNBR: Spearman %+.2f (95%% cluster-bootstrap CI %+.2f to %+.2f, n=%d); vs MODIS RdNBR %+.2f" % (nm, r, lo, hi, n, r2))
        ok = ~np.isnan(Ld) & ~np.isnan(Md)
        tq = lambda v: np.digitize(v, np.nanquantile(v[ok], [1 / 3, 2 / 3]))
        k, O = wkappa(tq(Md[ok]), tq(Ld[ok]))
        L.append("  tercile agreement (rows MODIS low/mid/high, columns Landsat low/mid/high), linear weighted kappa %.2f:" % k)
        for i in range(3):
            L.append("     %s   %d  %d  %d" % (["low ", "mid ", "high"][i], *O[i].astype(int)))
        L.append("")
        L.append("B. Does Landsat dNBR relate to recovery like MODIS dNBR does? Spearman with the NBR ratio (same patches)")
        for kk in ("NBR_k+2", "NBR_k+3", "NBR_k+5"):
            y = np.array([f(r[kk]) for r in rows])
            a, na = spearman(Md, y); b, nb = spearman(Ld, y)
            L.append("  %s: MODIS dNBR %+.2f | Landsat dNBR %+.2f (n=%d)" % (kk, a, b, nb))
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(4.2, 4.0))
            ax.scatter(Md, Ld, s=10, alpha=0.6, color="#0072B2", linewidths=0)
            ax.set_xlabel("MODIS dNBR (control-adjusted)", fontsize=9); ax.set_ylabel("Landsat dNBR (ring-adjusted)", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=8)
            os.makedirs(outdir, exist_ok=True)
            fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_landsat_vs_modis.png"), dpi=300); plt.close(fig)
        except Exception as ex:
            L.append("figure failed: %s" % ex)
    L.append("")
    L.append("NOTES: Landsat and MODIS dNBR have different scales, so rank correlations and tercile agreement are the relevant measures. Scenes differ in date from the MODIS composites.")
    os.makedirs(outdir, exist_ok=True)
    open(os.path.join(outdir, "LANDSAT_VALIDATION_report.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    log("\n".join(L))


# ------------------------------------------------------------------ data access (needs GDAL + internet)
_tok = {"t": None, "at": 0}


def sas_token(force=False):
    if force or _tok["t"] is None or time.time() - _tok["at"] > 1500:
        with urllib.request.urlopen(SAS, timeout=60) as r:
            _tok["t"] = json.loads(r.read().decode())["token"]
        _tok["at"] = time.time()
    return _tok["t"]


def stac_search(lon, lat, d0, d1):
    body = {"collections": ["landsat-c2-l2"], "bbox": [lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01], "datetime": "%s/%s" % (d0, d1),
            "query": {"eo:cloud_cover": {"lt": 60}}, "limit": 100}
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode()).get("features", [])


def burn_doy(gdal, osr, lon, lat, year, cache={}):
    vals = []
    for m in range(5, 12):
        fp = os.path.join(FIRE_DIR, "MCD64A1_%d%02d_NordALG.tif" % (year, m))
        if not os.path.exists(fp):
            continue
        if fp not in cache:
            ds = gdal.Open(fp)
            srs = osr.SpatialReference(); srs.ImportFromWkt(ds.GetProjection())
            wgs = osr.SpatialReference(); wgs.ImportFromEPSG(4326)
            try:
                srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER); wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            except Exception:
                pass
            cache[fp] = (ds, osr.CoordinateTransformation(wgs, srs))
        ds, tr = cache[fp]
        gt = ds.GetGeoTransform()
        x, y = tr.TransformPoint(lon, lat)[:2]
        c, r = int((x - gt[0]) / gt[1]), int((y - gt[3]) / gt[5])
        if c < 2 or r < 2 or c > ds.RasterXSize - 3 or r > ds.RasterYSize - 3:
            continue
        a = ds.GetRasterBand(1).ReadAsArray(c - 2, r - 2, 5, 5)
        v = a[(a >= 1) & (a <= 366)]
        vals.extend(v.tolist())
    return float(np.median(vals)) if vals else np.nan


def warp_asset(gdal, href, bounds, n, dtype, alg):
    url = "/vsicurl/" + href + "?" + sas_token()
    ds = gdal.Warp("", url, format="MEM", outputBounds=bounds, width=n, height=n, dstSRS="EPSG:32632", resampleAlg=alg, outputType=dtype)
    return ds.GetRasterBand(1).ReadAsArray()


def scene_nbr(gdal, item, bounds, n):
    a = item["assets"]
    nir = warp_asset(gdal, a["nir08"]["href"], bounds, n, gdal.GDT_UInt16, "near")
    sw = warp_asset(gdal, a["swir22"]["href"], bounds, n, gdal.GDT_UInt16, "near")
    qa = warp_asset(gdal, a["qa_pixel"]["href"], bounds, n, gdal.GDT_UInt16, "near")
    return nbr_from_dn(nir, sw, qa)


def process(gdal, osr, r):
    lon, lat, year = float(r["lon"]), float(r["lat"]), int(float(r["fire_year"]))
    out = {k: "" for k in FIELDS}
    out.update({"wilaya": r["wilaya"], "fire_year": year, "patch": r["patch"], "lon": lon, "lat": lat, "cells": r["cells"], "M_dNBR": r["dNBR"], "M_RdNBR": r["RdNBR"],
                "NBR_k+2": r["NBR_k+2"], "NBR_k+3": r["NBR_k+3"], "NBR_k+5": r["NBR_k+5"]})
    doy = burn_doy(gdal, osr, lon, lat, year)
    if np.isnan(doy):
        out["status"] = "no burn date"
        return out
    bdate = datetime.date(year, 1, 1) + datetime.timedelta(days=int(doy) - 1)
    out["burn_doy"] = int(doy)
    feats = stac_search(lon, lat, (bdate - datetime.timedelta(days=GAP_DAYS)).isoformat(), (bdate + datetime.timedelta(days=GAP_DAYS)).isoformat())
    feats = [x for x in feats if all(k in x["assets"] for k in ("nir08", "swir22", "qa_pixel"))]
    dates = [datetime.date.fromisoformat(x["properties"]["datetime"][:10]) for x in feats]
    pre = sorted([(bdate - d).days, i] for i, d in enumerate(dates) if d < bdate)
    post = sorted([(d - bdate).days, i] for i, d in enumerate(dates) if d > bdate)
    if not pre or not post:
        out["status"] = "no scene before or after (pre %d, post %d)" % (len(pre), len(post))
        return out
    srs = osr.SpatialReference(); srs.ImportFromEPSG(32632)
    wgs = osr.SpatialReference(); wgs.ImportFromEPSG(4326)
    try:
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER); wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except Exception:
        pass
    cx, cy = osr.CoordinateTransformation(wgs, srs).TransformPoint(lon, lat)[:2]
    rad = max(300.0, math.sqrt(float(r["cells"]) * 62500.0 / math.pi))
    half = rad + 2200.0
    n = int(round(2 * half / PX))
    bounds = (cx - half, cy - half, cx + half, cy + half)
    xs = (np.arange(n) + 0.5) * PX - half
    XX, YY = np.meshgrid(xs, -xs)
    res = None
    for side_list in (pre[:4], post[:4]):
        pass
    got = {}
    for key, lst in (("pre", pre[:4]), ("post", post[:4])):
        for _, i in lst:
            try:
                nb = scene_nbr(gdal, feats[i], bounds, n)
            except Exception as ex:
                continue
            disk = np.hypot(XX, YY) <= rad
            if disk.any() and np.mean(~np.isnan(nb[disk])) >= 0.6:
                got[key] = (nb, dates[i], feats[i]["properties"].get("platform", ""))
                break
    if "pre" not in got or "post" not in got:
        out["status"] = "no clear scene on one side"
        return out
    res = patch_dnbr(got["pre"][0], got["post"][0], XX, YY, rad)
    out.update({"pre_date": got["pre"][1].isoformat(), "post_date": got["post"][1].isoformat(), "pre_platform": got["pre"][2], "post_platform": got["post"][2],
                "valid_pre": round(res["valid_pre"], 2), "valid_post": round(res["valid_post"], 2), "status": res["status"]})
    if res["status"] == "ok":
        out.update({"L_dNBR_raw": round(res["raw"], 4), "L_dNBR_adj": "" if np.isnan(res["adj"]) else round(res["adj"], 4), "ring_bg": "" if np.isnan(res["bg"]) else round(res["bg"], 4)})
    return out


def choose_sample(n, seed=34):
    P = read_csv(P_CSV)
    C = {(c["wilaya"], int(float(c["fire_year"])), int(float(c["patch"]))): c for c in read_csv(CLIM)}
    rows = []
    for r in P:
        c = C.get((r["wilaya"], int(float(r["fire_year"])), int(float(r["patch"]))))
        if c is None or np.isnan(f(r["dNBR"])):
            continue
        x = dict(r); x["lon"], x["lat"] = c["lon"], c["lat"]
        rows.append(x)
    d = np.array([f(r["dNBR"]) for r in rows])
    t = np.digitize(d, np.quantile(d, [1 / 3, 2 / 3]))
    rng = np.random.default_rng(seed)
    pick = []
    for g in range(3):
        idx = np.nonzero(t == g)[0]
        pick.extend(rng.choice(idx, min(len(idx), int(round(n * 1.4 / 3))), replace=False).tolist())
    rng.shuffle(pick)
    return [rows[i] for i in pick]


def main():
    n = 200
    for i, a in enumerate(sys.argv):
        if a == "--n" and i + 1 < len(sys.argv):
            n = int(sys.argv[i + 1])
    os.makedirs(OUT, exist_ok=True)
    csvp = os.path.join(OUT, "landsat_sample.csv")
    if "--analyse-only" not in sys.argv:
        from osgeo import gdal, osr
        gdal.UseExceptions()
        gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
        gdal.SetConfigOption("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
        gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "3")
        done = {}
        if os.path.exists(csvp):
            for r in read_csv(csvp):
                done[(r["wilaya"], str(int(float(r["fire_year"]))), str(int(float(r["patch"]))))] = r
        sample = choose_sample(n)
        log("sample of %d patches (target: %d with a valid Landsat dNBR); %d already processed" % (len(sample), n, len(done)))
        new = not os.path.exists(csvp)
        with open(csvp, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            nok = sum(1 for r in done.values() if r.get("status") == "ok")
            for i, r in enumerate(sample):
                if nok >= n:
                    break
                key = (r["wilaya"], str(int(float(r["fire_year"]))), str(int(float(r["patch"]))))
                if key in done:
                    continue
                try:
                    out = process(gdal, osr, r)
                except Exception as ex:
                    out = {k: "" for k in FIELDS}
                    out.update({"wilaya": r["wilaya"], "fire_year": r["fire_year"], "patch": r["patch"], "status": "error: %s" % str(ex)[:80]})
                    try:
                        sas_token(True)
                    except Exception:
                        pass
                w.writerow(out); fh.flush()
                nok += out["status"] == "ok"
                log("[%d/%d] %s %s patch %s -> %s (valid so far %d)" % (i + 1, len(sample), r["wilaya"], r["fire_year"], r["patch"], out["status"], nok))
    analyse(csvp, OUT)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        rng = np.random.default_rng(3)
        n = 150
        xs = (np.arange(n) + 0.5) * PX - n * PX / 2
        XX, YY = np.meshgrid(xs, -xs)
        # synthetic scene: burned disk of radius 500 m with dNBR 0.5, background change 0.05, 5% cloud pixels
        pre = np.full((n, n), 0.6) + rng.normal(0, 0.01, (n, n))
        post = pre - 0.05 - 0.45 * (np.hypot(XX, YY) <= 500)
        post[rng.random((n, n)) < 0.05] = np.nan
        res = patch_dnbr(pre, post, XX, YY, 450)
        assert res["status"] == "ok" and abs(res["adj"] - 0.45) < 0.03, res
        # DN conversion: reflectance 0.3 / 0.15 -> NBR 0.333
        dn = lambda refl: int((refl + 0.2) / 0.0000275)
        nb = nbr_from_dn(np.array([[dn(0.3)]]), np.array([[dn(0.15)]]), np.array([[0]]))
        assert abs(nb[0, 0] - 0.3333) < 0.01
        assert np.isnan(nbr_from_dn(np.array([[dn(0.3)]]), np.array([[dn(0.15)]]), np.array([[8]]))[0, 0])   # cloud bit
        # analysis on synthetic table
        os.makedirs("/tmp/s34", exist_ok=True)
        rows = []
        for i in range(120):
            m = rng.uniform(0, 0.8)
            d0 = datetime.date(2015, 7, 1)
            rows.append({"wilaya": "W%d" % (i % 4), "fire_year": 2010 + i % 8, "patch": i, "lon": 7, "lat": 36, "cells": 20, "burn_doy": 200, "pre_date": d0.isoformat(),
                         "post_date": (d0 + datetime.timedelta(days=20)).isoformat(), "pre_platform": "landsat-8", "post_platform": "landsat-8", "valid_pre": 1, "valid_post": 1,
                         "L_dNBR_raw": m * 1.1 + rng.normal(0, 0.1), "L_dNBR_adj": m + rng.normal(0, 0.1), "ring_bg": 0.02, "M_dNBR": m, "M_RdNBR": m * 2,
                         "NBR_k+2": 0.95 - 0.1 * m + rng.normal(0, 0.03), "NBR_k+3": 0.98 + rng.normal(0, 0.03), "NBR_k+5": 1.0 + rng.normal(0, 0.03), "status": "ok"})
        with open("/tmp/s34/landsat_sample.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        analyse("/tmp/s34/landsat_sample.csv", "/tmp/s34")
        print("SELFTEST OK")
    else:
        main()
