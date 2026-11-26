# -*- coding: utf-8 -*-
"""
30_Study_area_and_fire_maps.py
Figure 1 (study area): (a) elevation with hillshade and the seven wilayas, (b) natural land cover (WorldCover 2020 tree / shrub, built-up of ESRI 2025 removed);
north arrow, scale bar, graticule, locator inset.
Figure 2 (fire regime): (a) number of fires 2001-2025 (MCD64A1, Jun-Oct) on natural cells, (b) annual burned area of natural cells.
Also writes fire_regime_by_wilaya.csv (natural cells by number of fires) and fire_area_by_year.csv.
Needs 21_East_feasibility.py in the same folder (loaders and paths).   Usage: python 30_Study_area_and_fire_maps.py [--selftest]
"""
import os, sys, glob, csv, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = r"C:\Users\User25\Desktop\VEGETATION est\Maps"
WIL = ["Skikda", "Jijel", "Annaba", "El Tarf", "Guelma", "Souk Ahras", "Bejaia"]
SCALE_KM = 50
FIRE_COL = ["#FDD49E", "#FC8D59", "#D7301F", "#7F0000"]      # 1, 2, 3, 4+ fires (sequential, one hue)
NATURE_BASE = "#E6EAE0"


def log(*a):
    print(" ".join(str(x) for x in a), flush=True)


# ----------------------------------------------------------------------------
# data (phase 1, GDAL)
# ----------------------------------------------------------------------------
def ring_lists(geom):
    """list of (n,2) arrays for every ring of a (multi)polygon in map coordinates"""
    out = []
    t = geom.GetGeometryName()
    if t == "POLYGON":
        for i in range(geom.GetGeometryCount()):
            pts = geom.GetGeometryRef(i).GetPoints()
            out.append(np.array([(p[0], p[1]) for p in pts]))
    else:
        for i in range(geom.GetGeometryCount()):
            out.extend(ring_lists(geom.GetGeometryRef(i)))
    return out


def load_data():
    spec = importlib.util.spec_from_file_location("east21", os.path.join(HERE, "21_East_feasibility.py"))
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    gdal, ogr, osr = E.gdal, E.ogr, E.osr
    ref = None
    for y in E.NDVI_YEARS:
        fs = sorted(glob.glob(os.path.join(E.MODIS_ROOT, str(y), "MYD13Q1_A%d*_aligned_12bands.vrt" % y)))
        if fs:
            ref = fs[0]
            break
    ds = gdal.Open(ref)
    gt, proj, W, H = ds.GetGeoTransform(), ds.GetProjection(), ds.RasterXSize, ds.RasterYSize
    ds = None
    geoms = {n: E.load_polygon(n, proj) for n in WIL}
    env = np.array([g.GetEnvelope() for g in geoms.values()])
    minx, maxx, miny, maxy = env[:, 0].min(), env[:, 1].max(), env[:, 2].min(), env[:, 3].max()
    x0 = max(0, int(np.floor((minx - gt[0]) / gt[1])) - 4)
    x1 = min(W, int(np.ceil((maxx - gt[0]) / gt[1])) + 4)
    y0 = max(0, int(np.floor((maxy - gt[3]) / gt[5])) - 4)
    y1 = min(H, int(np.ceil((miny - gt[3]) / gt[5])) + 4)
    w, h = x1 - x0, y1 - y0
    log("window", x0, y0, w, h)
    wgt = (gt[0] + x0 * gt[1], gt[1], 0.0, gt[3] + y0 * gt[5], 0.0, gt[5])
    # rasterise wilaya index (1..7)
    mem = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Byte)
    mem.SetGeoTransform(wgt)
    mem.SetProjection(proj)
    drv = ogr.GetDriverByName("Memory")
    dso = drv.CreateDataSource("w")
    srs = osr.SpatialReference()
    srs.ImportFromWkt(proj)
    for i, n in enumerate(WIL, 1):
        lyr = dso.CreateLayer("l%d" % i, srs, ogr.wkbMultiPolygon)
        feat = ogr.Feature(lyr.GetLayerDefn())
        feat.SetGeometry(geoms[n])
        lyr.CreateFeature(feat)
        gdal.RasterizeLayer(mem, [1], lyr, burn_values=[i])
    lab = mem.GetRasterBand(1).ReadAsArray()
    inside = lab > 0
    # land cover
    wc = None
    for cand in E.WC_CANDIDATES:
        if not os.path.exists(cand):
            continue
        try:
            a = E.warp_window(E.open_no_ovr(cand), gt, proj, x0, y0, w, h, "mode", gdal.GDT_Byte, dst_nodata=0)
        except Exception as ex:
            log("WorldCover failed", cand, ex)
            continue
        if float(np.mean(a[inside] > 0)) >= 0.5:
            wc = a
            break
    if wc is None:
        raise RuntimeError("No valid WorldCover")
    built = np.zeros((h, w), bool)
    try:
        es = E.warp_window(E.open_no_ovr(E.ESRI_2025), gt, proj, x0, y0, w, h, "mode", gdal.GDT_Byte, dst_nodata=0)
        built = es == E.ESRI_BUILT
    except Exception as ex:
        log("ESRI 2025 not used:", ex)
    natural = np.isin(wc, E.WC_NATURAL) & inside & ~built
    cover = np.zeros((h, w), np.uint8)               # 0 outside, 1 other, 2 shrub (20), 3 tree (10), 4 built
    cover[inside] = 1
    cover[inside & (wc == 20) & ~built] = 2
    cover[inside & (wc == 10) & ~built] = 3
    cover[inside & built] = 4
    elev = E.warp_window(E.open_no_ovr(E.DEM_PATH), gt, proj, x0, y0, w, h, "average", gdal.GDT_Float32, dst_nodata=-9999).astype("float32")
    elev[elev < -500] = np.nan
    # fire
    fc = np.zeros((h, w), np.uint8)
    area_year = {}
    cell_km2 = abs(gt[1] * gt[5]) / 1e6
    per_wil = {n: np.zeros(6, int) for n in WIL}
    for y in E.FIRE_YEARS:
        b = np.zeros((h, w), bool)
        for m in E.FIRE_MONTHS:
            fp = os.path.join(E.FIRE_DIR, "MCD64A1_%d%02d_NordALG.tif" % (y, m))
            if not os.path.exists(fp):
                continue
            a = E.warp_window(fp, gt, proj, x0, y0, w, h, "near", gdal.GDT_Float32, dst_nodata=-9999)
            b |= (a >= 1) & (a <= 366)
        b &= inside
        fc += b.astype(np.uint8)
        area_year[y] = float((b & natural).sum() * cell_km2)
        log("fire", y, "natural burned km2 %.1f" % area_year[y])
    for i, n in enumerate(WIL, 1):
        sel = natural & (lab == i)
        for k in range(6):
            per_wil[n][k] = int(((fc == k) if k < 5 else (fc >= 5))[sel].sum())
    # rings, graticule, locator
    rings = {n: ring_lists(geoms[n]) for n in WIL}
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    src = osr.SpatialReference()
    src.ImportFromWkt(proj)
    for s in (src, dst):
        if hasattr(s, "SetAxisMappingStrategy"):
            s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_ll = osr.CoordinateTransformation(src, dst)
    to_xy = osr.CoordinateTransformation(dst, src)
    xs_e = [wgt[0], wgt[0] + w * wgt[1]]
    ys_e = [wgt[3] + h * wgt[5], wgt[3]]
    corners = [to_ll.TransformPoint(x, y)[:2] for x in xs_e for y in ys_e]
    lons = [c[0] for c in corners]; lats = [c[1] for c in corners]
    grat = {"lon": {}, "lat": {}}
    for lo in range(int(np.floor(min(lons))), int(np.ceil(max(lons))) + 1):
        pts = [to_xy.TransformPoint(lo, la)[:2] for la in np.linspace(min(lats) - 0.5, max(lats) + 0.5, 60)]
        grat["lon"][lo] = np.array(pts)
    for la in np.arange(np.floor(min(lats) * 2) / 2, np.ceil(max(lats) * 2) / 2 + 0.5, 0.5):
        pts = [to_xy.TransformPoint(lo, la)[:2] for lo in np.linspace(min(lons) - 0.5, max(lons) + 0.5, 60)]
        grat["lat"][float(la)] = np.array(pts)
    # locator: all wilayas of the shapefile in lon/lat
    loc = []
    dsn = ogr.Open(E.WILAYA_SHP)
    lyr = dsn.GetLayer(0)
    s0 = lyr.GetSpatialRef()
    ct = None
    if s0 is not None and "4326" not in (s0.GetAuthorityCode(None) or ""):
        if hasattr(s0, "SetAxisMappingStrategy"):
            s0.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(s0, dst)
    for f in lyr:
        g = f.GetGeometryRef().Clone()
        if ct is not None:
            g.Transform(ct)
        loc.extend(ring_lists(g))
    return dict(wgt=wgt, w=w, h=h, lab=lab, cover=cover, elev=elev, fc=fc, natural=natural, area_year=area_year, per_wil=per_wil,
                rings=rings, grat=grat, locator=loc, cell_km2=cell_km2, bbox_ll=(min(lons), max(lons), min(lats), max(lats)))


# ----------------------------------------------------------------------------
# drawing (no GDAL)
# ----------------------------------------------------------------------------
def hillshade(elev, cell, az=315.0, alt=45.0):
    e = np.where(np.isnan(elev), np.nanmedian(elev), elev)
    gy, gx = np.gradient(e, cell)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr, altr = np.radians(az), np.radians(alt)
    hs = np.sin(altr) * np.cos(slope) + np.cos(altr) * np.sin(slope) * np.cos(azr - aspect)
    return np.clip(hs, 0, 1)


def extent(D):
    wg, w, h = D["wgt"], D["w"], D["h"]
    return [wg[0], wg[0] + w * wg[1], wg[3] + h * wg[5], wg[3]]


def deco(ax, D, outline=True, labels=True):
    import matplotlib.patheffects as pe
    ext = extent(D)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    for n, rs in D["rings"].items():
        for r in rs:
            ax.plot(r[:, 0], r[:, 1], color="#202020", lw=0.7, zorder=5)
    if labels:
        for i, n in enumerate(D["rings"], 1):
            rr, cc = np.nonzero(D["lab"] == i)
            if len(rr):
                x = D["wgt"][0] + (np.median(cc) + 0.5) * D["wgt"][1]
                y = D["wgt"][3] + (np.median(rr) + 0.5) * D["wgt"][5]
                ax.text(x, y, n, ha="center", va="center", fontsize=7.5, color="#111111", zorder=6,
                        path_effects=[pe.withStroke(linewidth=2.2, foreground="white", alpha=0.85)])
    # graticule with labels where lines cross the frame
    for lo, pts in D["grat"]["lon"].items():
        ax.plot(pts[:, 0], pts[:, 1], color="#555555", lw=0.3, ls=":", zorder=4)
        yb = ext[2]
        j = np.nonzero(np.diff(np.sign(pts[:, 1] - yb)))[0]
        if len(j):
            j = j[0]
            t = (yb - pts[j, 1]) / (pts[j + 1, 1] - pts[j, 1])
            xx = pts[j, 0] + t * (pts[j + 1, 0] - pts[j, 0])
            if ext[0] < xx < ext[1]:
                ax.text(xx, yb, "%d\u00b0E" % lo, ha="center", va="top", fontsize=7, clip_on=False)
    for la, pts in D["grat"]["lat"].items():
        ax.plot(pts[:, 0], pts[:, 1], color="#555555", lw=0.3, ls=":", zorder=4)
        xl = ext[0]
        j = np.nonzero(np.diff(np.sign(pts[:, 0] - xl)))[0]
        if len(j):
            j = j[0]
            t = (xl - pts[j, 0]) / (pts[j + 1, 0] - pts[j, 0])
            yy = pts[j, 1] + t * (pts[j + 1, 1] - pts[j, 1])
            if ext[2] < yy < ext[3]:
                ax.text(xl, yy, ("%g\u00b0N" % la), ha="right", va="center", fontsize=7, clip_on=False)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.6)


def scalebar(ax, D, km=SCALE_KM):
    ext = extent(D)
    x = ext[0] + 0.05 * (ext[1] - ext[0])
    y = ext[2] + 0.05 * (ext[3] - ext[2])
    L = km * 1000.0
    ax.plot([x, x + L], [y, y], color="k", lw=2.2, solid_capstyle="butt", zorder=8)
    ax.plot([x, x + L / 2], [y, y], color="white", lw=0.9, solid_capstyle="butt", zorder=9)
    ax.text(x + L / 2, y + 0.012 * (ext[3] - ext[2]), "%d km" % km, ha="center", va="bottom", fontsize=7.5, zorder=9)


def north_arrow(ax, D):
    ext = extent(D)
    x = ext[1] - 0.06 * (ext[1] - ext[0])
    y1 = ext[3] - 0.04 * (ext[3] - ext[2])
    y0 = y1 - 0.11 * (ext[3] - ext[2])
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.3), zorder=9)
    ax.text(x, y1 + 0.006 * (ext[3] - ext[2]), "N", ha="center", va="bottom", fontsize=9, fontweight="bold", zorder=9)


def locator(ax, D):
    ins = ax.inset_axes([0.0, 0.70, 0.30, 0.30])
    for r in D["locator"]:
        ins.plot(r[:, 0], r[:, 1], color="#999999", lw=0.3)
    # study region rectangle in lon/lat from the graticule extent
    from matplotlib.patches import Rectangle
    b = D["bbox_ll"]
    ins.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fill=False, ec="#D7301F", lw=1.0))
    ins.set_aspect("equal")
    ins.set_xticks([]); ins.set_yticks([])
    for s in ins.spines.values():
        s.set_linewidth(0.5)
    return ins


def draw_fig1(D, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.patches import Patch
    ext = extent(D)
    cell = D["wgt"][1]
    hs = hillshade(D["elev"], cell)
    fig, axs = plt.subplots(2, 1, figsize=(7.4, 7.6), gridspec_kw=dict(hspace=0.55))
    inside = D["lab"] > 0
    # (a) elevation
    ax = axs[0]
    ax.imshow(np.where(inside, hs, np.nan), extent=ext, cmap="gray", vmin=0.2, vmax=1.0, zorder=1)
    el = np.where(inside, D["elev"], np.nan)
    im = ax.imshow(el, extent=ext, cmap="YlGnBu_r" if False else "terrain", alpha=0.55, vmin=0, vmax=np.nanpercentile(el, 99), zorder=2)
    deco(ax, D); scalebar(ax, D); north_arrow(ax, D)
    cax = ax.inset_axes([0.30, -0.20, 0.40, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Elevation (m)", fontsize=8); cb.ax.tick_params(labelsize=7)
    ax.set_title("(a) Study area and relief", fontsize=10, loc="left")
    # (b) cover
    ax = axs[1]
    ax.imshow(np.where(inside, hs, np.nan), extent=ext, cmap="gray", vmin=0.3, vmax=1.0, zorder=1)
    cols = ["#00000000", "#EDEBE4", "#B7D58A", "#2E7D32", "#6E6E6E"]
    ax.imshow(D["cover"], extent=ext, cmap=ListedColormap(cols), vmin=0, vmax=4, interpolation="nearest", alpha=0.85, zorder=2)
    deco(ax, D, labels=False); scalebar(ax, D)
    ax.legend(handles=[Patch(color="#2E7D32", label="Tree cover"), Patch(color="#B7D58A", label="Shrubland (maquis)"), Patch(color="#EDEBE4", label="Other (crops, grass, bare)"), Patch(color="#6E6E6E", label="Built-up")],
              loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, fontsize=7.5, frameon=False)
    ax.set_title("(b) Natural vegetation analysed", fontsize=10, loc="left")
    locator(axs[0], D)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_fig2(D, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    ext = extent(D)
    hs = hillshade(D["elev"], D["wgt"][1])
    inside = D["lab"] > 0
    fig = plt.figure(figsize=(7.4, 7.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.42)
    ax = fig.add_subplot(gs[0])
    ax.imshow(np.where(inside, hs, np.nan), extent=ext, cmap="gray", vmin=0.35, vmax=1.0, zorder=1)
    cat = np.zeros(D["fc"].shape, np.uint8)
    nat = D["natural"]
    cat[nat & (D["fc"] == 0)] = 1
    for k in (1, 2, 3):
        cat[nat & (D["fc"] == k)] = k + 1
    cat[nat & (D["fc"] >= 4)] = 5
    cols = ["#00000000", "#D5DACB"] + FIRE_COL
    ax.imshow(cat, extent=ext, cmap=ListedColormap(cols), vmin=0, vmax=5, interpolation="nearest", alpha=0.95, zorder=2)
    deco(ax, D); scalebar(ax, D); north_arrow(ax, D)
    ax.legend(handles=[Patch(color="#D5DACB", label="Natural, never burned"), Patch(color=FIRE_COL[0], label="Burned once"), Patch(color=FIRE_COL[1], label="Twice"),
                       Patch(color=FIRE_COL[2], label="Three times"), Patch(color=FIRE_COL[3], label="Four or more")],
              loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=3, fontsize=7.5, frameon=False, title="Fires 2001\u20132025", title_fontsize=8)
    ax.set_title("(a) Fire recurrence on natural cover", fontsize=10, loc="left")
    ax2 = fig.add_subplot(gs[1])
    yrs = sorted(D["area_year"])
    vals = [D["area_year"][y] for y in yrs]
    ax2.bar(yrs, vals, color=["#7F0000" if y == 2021 else "#E08A4B" for y in yrs], width=0.8)
    ax2.set_ylabel("Burned natural area (km$^2$)", fontsize=9)
    ax2.set_xlabel("Year", fontsize=9)
    ax2.tick_params(labelsize=8)
    ax2.spines[["top", "right"]].set_visible(False)
    if 2021 in D["area_year"]:
        ax2.annotate("2021", xy=(2021, D["area_year"][2021]), xytext=(2021, D["area_year"][2021] * 1.04), ha="center", fontsize=8)
    ax2.set_title("(b) Annual burned area", fontsize=10, loc="left")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_tables(D, outdir):
    with open(os.path.join(outdir, "fire_regime_by_wilaya.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["wilaya"] + ["fires_%s" % (str(k) if k < 5 else "5+") for k in range(6)] + ["natural_km2"])
        for n, v in D["per_wil"].items():
            wr.writerow([n] + list(map(int, v)) + [round(float(v.sum()) * D["cell_km2"], 1)])
    with open(os.path.join(outdir, "fire_area_by_year.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["year", "burned_natural_km2"])
        for y, a in sorted(D["area_year"].items()):
            wr.writerow([y, round(a, 2)])


def synthetic():
    rng = np.random.default_rng(2)
    h, w = 360, 560
    wgt = (400000.0, 250.0, 0.0, 4100000.0, 0.0, -250.0)
    yy, xx = np.mgrid[0:h, 0:w]
    coast = 60 + 0.25 * xx
    inside = yy > coast
    lab = np.zeros((h, w), np.uint8)
    names = WIL
    for i in range(7):
        lab[inside & (xx >= i * w / 7) & (xx < (i + 1) * w / 7)] = i + 1
    from scipy import ndimage
    elev = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 12) * 900 + (yy - coast) * 3 + 100
    elev[~inside] = np.nan
    cover = np.where(inside, 1, 0).astype(np.uint8)
    r = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 8)
    cover[inside & (r > 0.02)] = 2
    cover[inside & (r > 0.1)] = 3
    cover[inside & (rng.random((h, w)) > 0.995)] = 4
    natural = np.isin(cover, (2, 3))
    fc = np.zeros((h, w), np.uint8)
    for k in range(6):
        c = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 4) > 0.9 - 0.1 * k
        fc += (c & natural).astype(np.uint8) * (rng.random() > 0.3)
    rings = {}
    for i, n in enumerate(names, 1):
        x0 = wgt[0] + i * 0 + (i - 1) * w / 7 * 250
        x1 = wgt[0] + i * w / 7 * 250
        rings[n] = [np.array([(x0, wgt[3] - 250 * (60 + 0.25 * ((x0 - wgt[0]) / 250))), (x1, wgt[3] - 250 * (60 + 0.25 * ((x1 - wgt[0]) / 250))), (x1, wgt[3] - h * 250), (x0, wgt[3] - h * 250), (x0, wgt[3] - 250 * (60 + 0.25 * ((x0 - wgt[0]) / 250)))])]
    grat = {"lon": {6: np.array([(450000, 4000000), (470000, 4100000)]), 7: np.array([(520000, 3990000), (540000, 4110000)])}, "lat": {36.0: np.array([(390000, 4010000), (540000, 4020000)])}}
    loc = [np.array([(0, 0), (8, 0), (8, 3), (0, 3), (0, 0)]), np.array([(8, 0), (12, 0), (12, 3), (8, 3)])]
    ay = {y: float(rng.gamma(1.5, 20)) for y in range(2001, 2026)}
    ay[2021] = 350.0
    pw = {n: rng.integers(0, 1000, 6) for n in names}
    return dict(wgt=wgt, w=w, h=h, lab=lab, cover=cover, elev=elev.astype("float32"), fc=fc, natural=natural, area_year=ay, per_wil=pw, rings=rings, grat=grat, locator=loc, cell_km2=0.0625, bbox_ll=(5.0, 7.5, 35.9, 37.0))


def main():
    os.makedirs(OUT, exist_ok=True)
    D = load_data()
    write_tables(D, OUT)
    draw_fig1(D, os.path.join(OUT, "fig1_study_area.png"))
    draw_fig2(D, os.path.join(OUT, "fig2_fire_recurrence.png"))
    log("Done. Figures are in", OUT)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        import tempfile
        D = synthetic()
        t = tempfile.gettempdir()
        draw_fig1(D, os.path.join(t, "t_fig1.png"))
        draw_fig2(D, os.path.join(t, "t_fig2.png"))
        write_tables(D, t)
        print("SELFTEST OK", t)
    else:
        main()
