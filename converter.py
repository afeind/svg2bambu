"""SVG -> Bambu AMS print files (per-color STLs + OpenSCAD).

Pipeline:
  1. Parse SVG (svgelements: transforms applied, all shapes -> paths)
  2. Sample paths to polylines, build even-odd polygons per path (shapely)
  3. K-means color quantization to N palette slots (area-weighted)
  4. Union geometry per slot, repair (make_valid/buffer0)
  5. Scale to mm (optional longest-side = 150 mm)
  6. Minimum-feature-width filter (morphological opening)
  7. Hole detection (interior ring count, preserved in meshes)
  8. Extrude: base plate (all geometry, base_mm) + raised color layers (color_mm)
  9. Emit binary STLs, a parametric .scad, palette.json, README -> zip
"""

import io
import json
import math
import re
import zipfile

import numpy as np
import trimesh
from PIL import Image, ImageFilter
from skimage import measure
from shapely import make_valid
from shapely.affinity import scale as shp_scale, translate as shp_translate
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union
from svgelements import SVG, Color, Group, Path, Shape

PX_TO_MM = 25.4 / 96.0
CURVE_SAMPLES_PER_UNIT = 0.2   # samples per svg-unit of segment length
MIN_RING_POINTS = 3
AREA_EPS = 1e-6


def slugify(name):
    name = re.sub(r"\.(svg|png|jpe?g|gif|bmp|webp|tiff?)$", "", name.strip(), flags=re.I)
    name = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    return name or "model"


# ---------------------------------------------------------------- SVG parsing

def _sample_segment(seg, per_unit=CURVE_SAMPLES_PER_UNIT):
    """Sample a svgelements path segment to a list of complex points (excl. start)."""
    kind = seg.__class__.__name__
    if kind in ("Line", "Close"):
        return [seg.end]
    try:
        length = seg.length(error=1e-2)
    except Exception:
        length = 10.0
    n = max(4, min(60, int(length * per_unit)))
    return [seg.point((i + 1) / n) for i in range(n)]


def _path_rings(path):
    """Split a Path into subpath rings as Nx2 float arrays."""
    rings = []
    for sub in path.as_subpaths():
        sp = Path(sub)
        if len(sp) == 0:
            continue
        pts = []
        for seg in sp:
            if seg.__class__.__name__ == "Move":
                # Move.start is the PREVIOUS subpath's endpoint — ring starts at Move.end
                pts = [(seg.end.real, seg.end.imag)] if seg.end is not None else []
                continue
            if not pts and seg.start is not None:
                pts.append((seg.start.real, seg.start.imag))
            for p in _sample_segment(seg):
                if p is not None:
                    pts.append((p.real, p.imag))
        if len(pts) >= MIN_RING_POINTS:
            rings.append(np.array(pts, dtype=float))
    return rings


def _rings_to_geom(rings):
    """Even-odd fill: XOR of the ring polygons (matches vector-trace output)."""
    polys = []
    for r in rings:
        try:
            p = Polygon(r)
            if not p.is_valid:
                p = make_valid(p)
            if not p.is_empty and p.area > AREA_EPS:
                polys.append(p)
        except Exception:
            continue
    if not polys:
        return None
    polys.sort(key=lambda p: p.area, reverse=True)
    geom = polys[0]
    for p in polys[1:]:
        try:
            geom = geom.symmetric_difference(p)
        except Exception:
            geom = make_valid(geom).union(make_valid(p))
    geom = make_valid(geom)
    return geom if not geom.is_empty else None


def parse_svg(svg_bytes):
    """Return list of (rgb_tuple, shapely geom) and svg document size."""
    svg = SVG.parse(io.BytesIO(svg_bytes), reify=True)
    items = []
    for element in svg.elements():
        if isinstance(element, Group) or not isinstance(element, Shape):
            continue
        fill = element.fill
        if fill is None or fill.value is None or (fill.alpha is not None and fill.alpha == 0):
            continue
        try:
            path = element if isinstance(element, Path) else Path(element)
        except Exception:
            continue
        rings = _path_rings(path)
        if not rings:
            continue
        geom = _rings_to_geom(rings)
        if geom is None:
            continue
        rgb = (fill.red or 0, fill.green or 0, fill.blue or 0)
        items.append((rgb, geom))
    return items


# ------------------------------------------------------------ raster parsing

RASTER_MAGIC = (b"\x89PNG", b"\xff\xd8", b"GIF8", b"BM", b"RIFF")
MAX_RASTER_PX = 1200
ELBOW_GAIN = 0.015       # extra cluster must cut SSE by >1.5% of variance (antialiasing sits well below this)
MIN_SHARE = 0.004        # clusters under 0.4% of pixels get absorbed


def is_raster(data, filename=""):
    if data[:4].startswith(RASTER_MAGIC) or data[:2] == b"\xff\xd8" or data[:2] == b"BM":
        return True
    return bool(re.search(r"\.(png|jpe?g|gif|bmp|webp|tiff?)$", filename, re.I))


def _adaptive_kmeans(pixels, max_k=4, seed=7):
    """K-means with elbow stop: use the smallest k (<= max_k) that explains the image."""
    rng = np.random.default_rng(seed)
    sample = pixels[rng.choice(len(pixels), min(60000, len(pixels)), replace=False)]
    uniq = np.unique(sample, axis=0)
    max_k = min(max_k, len(uniq))

    def run(k):
        centers = [uniq[rng.integers(len(uniq))]]
        for _ in range(k - 1):
            d2 = np.min(((uniq[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            centers.append(uniq[int(np.argmax(d2))])
        centers = np.array(centers, dtype=float)
        for _ in range(20):
            d2 = ((sample[:, None, :] - centers[None]) ** 2).sum(-1)
            lab = np.argmin(d2, axis=1)
            new = centers.copy()
            for i in range(k):
                m = lab == i
                if m.any():
                    new[i] = sample[m].mean(axis=0)
            if np.allclose(new, centers, atol=0.5):
                break
            centers = new
        sse = float(np.min(((sample[:, None, :] - centers[None]) ** 2).sum(-1), axis=1).sum())
        return centers, sse

    variance = float(((sample - sample.mean(0)) ** 2).sum())
    best_centers, prev_sse = run(1)
    for k in range(2, max_k + 1):
        centers, sse = run(k)
        if variance > 0 and (prev_sse - sse) / variance < ELBOW_GAIN:
            break
        best_centers, prev_sse = centers, sse
    return best_centers


def _mask_to_geom(mask, simplify_px=0.75):
    """Trace a binary mask to polygons (marching squares); nesting -> holes via XOR."""
    padded = np.pad(mask.astype(np.float32), 1)
    rings = []
    for c in measure.find_contours(padded, 0.5):
        if len(c) >= MIN_RING_POINTS:
            rings.append(np.column_stack([c[:, 1] - 1, c[:, 0] - 1]))  # (row,col)->(x,y)
    geom = _rings_to_geom(rings)
    if geom is None:
        return None
    geom = geom.simplify(simplify_px)  # remove pixel staircase
    return _clean(geom, min_area=4.0)  # drop specks under ~2x2 px


def parse_raster(data, max_colors=4):
    """Return list of (rgb_tuple, shapely geom) in pixel units, y-down."""
    img = Image.open(io.BytesIO(data))
    img = img.convert("RGBA")
    if max(img.size) > MAX_RASTER_PX:
        f = MAX_RASTER_PX / max(img.size)
        img = img.resize((max(1, int(img.width * f)), max(1, int(img.height * f))),
                         Image.LANCZOS)
    rgba = np.asarray(img, dtype=np.uint8)
    opaque = rgba[..., 3] >= 128

    rgb_img = Image.fromarray(rgba[..., :3]).filter(ImageFilter.MedianFilter(3))
    rgb = np.asarray(rgb_img, dtype=float)

    pixels = rgb[opaque].reshape(-1, 3)
    if len(pixels) == 0:
        raise ValueError("Image is fully transparent.")
    centers = _adaptive_kmeans(pixels, max_k=max_colors)

    # label every opaque pixel, absorb negligible clusters into nearest big one
    d2 = ((rgb[..., None, :] - centers[None, None]) ** 2).sum(-1)
    labels = np.argmin(d2, axis=-1)
    counts = np.array([(opaque & (labels == i)).sum() for i in range(len(centers))])
    total = counts.sum()
    keep = counts / max(total, 1) >= MIN_SHARE
    if not keep.all() and keep.any():
        kept_idx = np.where(keep)[0]
        d2k = ((rgb[..., None, :] - centers[kept_idx][None, None]) ** 2).sum(-1)
        labels = kept_idx[np.argmin(d2k, axis=-1)]
        centers_used = kept_idx
    else:
        centers_used = np.where(counts > 0)[0]

    items = []
    for i in centers_used:
        mask = opaque & (labels == i)
        if not mask.any():
            continue
        geom = _mask_to_geom(mask)
        if geom is None or geom.is_empty:
            continue
        # palette color = most common actual pixel color in this cluster
        px = rgba[..., :3][mask]
        vals, cnts = np.unique(px.reshape(-1, 3), axis=0, return_counts=True)
        c = vals[int(np.argmax(cnts))]
        items.append((tuple(int(v) for v in c), geom))
    return items


def parse_any(data, filename, max_colors=4):
    if is_raster(data, filename):
        return parse_raster(data, max_colors)
    return parse_svg(data)


# ------------------------------------------------------------- color reduce

def quantize_colors(items, n_colors=4, seed=7):
    """Area-weighted k-means in RGB. Returns (palette_hex_list, cluster_index_per_item)."""
    colors = np.array([c for c, _ in items], dtype=float)
    weights = np.array([max(g.area, AREA_EPS) for _, g in items], dtype=float)
    uniq = np.unique(colors, axis=0)
    k = min(n_colors, len(uniq))

    if len(uniq) <= n_colors:
        centers = uniq.astype(float)
    else:
        # k-means++ style init on unique colors, then weighted Lloyd iterations
        rng = np.random.default_rng(seed)
        centers = [uniq[rng.integers(len(uniq))]]
        for _ in range(k - 1):
            d2 = np.min(((uniq[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            centers.append(uniq[int(np.argmax(d2))])
        centers = np.array(centers, dtype=float)
        for _ in range(25):
            d2 = ((colors[:, None, :] - centers[None]) ** 2).sum(-1)
            labels = np.argmin(d2, axis=1)
            new = centers.copy()
            for i in range(k):
                m = labels == i
                if m.any():
                    new[i] = np.average(colors[m], axis=0, weights=weights[m])
            if np.allclose(new, centers):
                break
            centers = new

    d2 = ((colors[:, None, :] - centers[None] if len(uniq) > n_colors
           else colors[:, None, :] - centers[None]) ** 2).sum(-1)
    labels = np.argmin(d2, axis=1)

    # snap each center to the heaviest real source color in its cluster (crisper palette)
    palette = []
    for i in range(k):
        m = labels == i
        if m.any():
            cl_colors = colors[m]
            cl_w = weights[m]
            keys = {}
            for c, w in zip(cl_colors, cl_w):
                keys[tuple(c)] = keys.get(tuple(c), 0) + w
            best = max(keys, key=keys.get)
            palette.append(tuple(int(v) for v in best))
        else:
            palette.append(tuple(int(v) for v in centers[i]))
    hexes = ["#%02x%02x%02x" % p for p in palette]
    return hexes, labels


def analyze(svg_bytes, filename, n_colors=4):
    items = parse_any(svg_bytes, filename, n_colors)
    if not items:
        raise ValueError("No usable shapes found in this file.")
    hexes, labels = quantize_colors(items, n_colors)
    areas = [0.0] * len(hexes)
    for lab, (_, g) in zip(labels, items):
        areas[int(lab)] += g.area
    order = sorted(range(len(hexes)), key=lambda i: -areas[i])
    total = sum(areas) or 1.0
    minx, miny, maxx, maxy = unary_union([g for _, g in items]).bounds
    return {
        "name": slugify(filename),
        "shapes": len(items),
        "palette": [
            {"hex": hexes[i], "share": round(areas[i] / total, 4)} for i in order
        ],
        "svg_size": [round(maxx - minx, 2), round(maxy - miny, 2)],
    }


# ---------------------------------------------------------------- geometry

def _iter_polys(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon):
        yield from geom.geoms
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from _iter_polys(g)


def _clean(geom, min_area=0.01):
    geom = make_valid(geom)
    polys = [p for p in _iter_polys(geom) if p.area > min_area]
    return unary_union(polys) if polys else None


def open_filter(geom, width_mm):
    """Morphological opening: removes features narrower than width_mm."""
    if geom is None or width_mm <= 0:
        return geom
    r = width_mm / 2.0
    out = geom.buffer(-r).buffer(r * 1.02)  # slight re-dilate to avoid slivers
    out = out.intersection(geom.buffer(0.01))
    return _clean(out)


def count_holes(geom):
    return sum(len(p.interiors) for p in _iter_polys(geom or MultiPolygon()))


def build_layers(svg_bytes, filename, n_colors=4, scale_150=True, target_mm=150.0,
                 base_mm=2.0, color_mm=0.8, min_feature_mm=0.4, overrides=None,
                 progress=None):
    """Full pipeline. Returns dict with meshes, palette, stats, scad text."""
    def say(msg):
        if progress:
            progress(msg)

    say("Parsing file and building polygons")
    items = parse_any(svg_bytes, filename, n_colors)
    if not items:
        raise ValueError("No usable shapes found in this file.")
    say(f"{len(items)} filled shapes found")

    say(f"Reducing colors to up to {n_colors} AMS slots")
    hexes, labels = quantize_colors(items, n_colors)
    say(f"{len(hexes)} colors used")
    if overrides:
        hexes = [overrides.get(h, h) for h in hexes]
        say("Applied slot color overrides")

    groups = {}
    for lab, (_, g) in zip(labels, items):
        groups.setdefault(int(lab), []).append(g)

    say("Merging + repairing geometry per color")
    color_geoms = {}
    for lab, geoms in groups.items():
        merged = _clean(unary_union([make_valid(g) for g in geoms]))
        if merged is not None and not merged.is_empty:
            color_geoms[lab] = merged

    everything = unary_union(list(color_geoms.values()))
    minx, miny, maxx, maxy = everything.bounds
    w, h = maxx - minx, maxy - miny

    factor = (target_mm / max(w, h)) if scale_150 else PX_TO_MM
    say(f"Scaling: {factor:.4f} mm/unit -> {w*factor:.1f} x {h*factor:.1f} mm")

    def to_mm(g):
        # translate to origin, scale, flip Y (SVG y-down -> print y-up)
        g = shp_translate(g, xoff=-minx, yoff=-miny)
        g = shp_scale(g, xfact=factor, yfact=-factor, origin=(0, 0))
        return shp_translate(g, yoff=h * factor)

    layers = []  # ordered: largest area first = base color
    for lab, g in color_geoms.items():
        layers.append({"hex": hexes[lab], "geom": to_mm(g)})
    layers.sort(key=lambda L: -L["geom"].area)

    stats = {"holes": 0, "dropped_mm2": 0.0}
    if min_feature_mm > 0:
        say(f"Filtering features narrower than {min_feature_mm} mm")
    for L in layers:
        before = L["geom"].area
        if min_feature_mm > 0:
            filtered = open_filter(L["geom"], min_feature_mm)
            if filtered is not None and not filtered.is_empty:
                stats["dropped_mm2"] += max(0.0, before - filtered.area)
                L["geom"] = filtered
        L["holes"] = count_holes(L["geom"])
        stats["holes"] += L["holes"]
    say(f"Hole detection: {stats['holes']} interior holes preserved")

    base_geom = _clean(unary_union([L["geom"] for L in layers]))

    say("Extruding meshes")
    name = slugify(filename)
    meshes = []  # (filename, trimesh, hex, role)
    base_mesh = _extrude(base_geom, base_mm)
    meshes.append((f"{name}_1-base_{layers[0]['hex'][1:]}.stl", base_mesh,
                   layers[0]["hex"], "base"))
    slot = 2
    for L in layers[1:]:
        m = _extrude(L["geom"], color_mm)
        if m is None:
            continue
        m.apply_translation([0, 0, base_mm])
        meshes.append((f"{name}_{slot}_{L['hex'][1:]}.stl", m, L["hex"], "overlay"))
        slot += 1

    say("Generating OpenSCAD source")
    scad = generate_scad(name, layers, base_geom, base_mm, color_mm)

    return {
        "name": name,
        "meshes": meshes,
        "layers": layers,
        "scad": scad,
        "stats": {
            "shapes": len(items),
            "holes": stats["holes"],
            "dropped_mm2": round(stats["dropped_mm2"], 2),
            "size_mm": [round(w * factor, 2), round(h * factor, 2)],
            "base_mm": base_mm,
            "color_mm": color_mm,
        },
    }


def _extrude(geom, height):
    parts = []
    for p in _iter_polys(geom):
        mesh = None
        try:
            mesh = trimesh.creation.extrude_polygon(p, height)
        except Exception:
            pass
        if mesh is None or not mesh.is_watertight:
            # earcut chokes on polygons with many holes; Shewchuk triangle doesn't
            try:
                mesh = trimesh.creation.extrude_polygon(p, height, engine="triangle")
            except Exception:
                if mesh is None:
                    try:
                        mesh = trimesh.creation.extrude_polygon(p.buffer(0), height)
                    except Exception:
                        continue
        if mesh is not None:
            parts.append(mesh)
    if not parts:
        return None
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------- OpenSCAD

def _poly_to_scad(p, nd=3):
    pts, paths, idx = [], [], 0
    for ring in [p.exterior, *p.interiors]:
        coords = list(ring.coords)[:-1]
        pts.extend(coords)
        paths.append(list(range(idx, idx + len(coords))))
        idx += len(coords)
    pts_s = ",".join(f"[{x:.{nd}f},{y:.{nd}f}]" for x, y in pts)
    paths_s = ",".join("[" + ",".join(map(str, pa)) + "]" for pa in paths)
    return f"polygon(points=[{pts_s}], paths=[{paths_s}]);"


def generate_scad(name, layers, base_geom, base_mm, color_mm):
    out = [
        f"// {name} — generated by svg2bambu",
        "// Per-color plaque for Bambu AMS. Units: mm.",
        f"base_thickness = {base_mm};",
        f"color_thickness = {color_mm};",
        "",
    ]
    mods = []
    for i, L in enumerate(layers):
        mod = f"color_{i+1}"
        mods.append((mod, L["hex"]))
        out.append(f"module {mod}() {{ // {L['hex']}")
        for p in _iter_polys(L["geom"]):
            out.append("  " + _poly_to_scad(p))
        out.append("}")
    out.append("module base_plate() {")
    for p in _iter_polys(base_geom):
        out.append("  " + _poly_to_scad(p))
    out.append("}")
    out.append("")
    out.append(f'color("{layers[0]["hex"]}") linear_extrude(base_thickness) base_plate();')
    for i, (mod, hx) in enumerate(mods):
        if i == 0:
            continue
        out.append(
            f'color("{hx}") translate([0,0,base_thickness]) '
            f"linear_extrude(color_thickness) {mod}();"
        )
    return "\n".join(out)


# ---------------------------------------------------------------- packaging

README = """{name} — Bambu AMS print files
Generated by svg2bambu on agenttessie.

Files
-----
{filelist}
{name}.scad          parametric OpenSCAD source (edit thicknesses, re-render)
palette.json         detected palette + stats

Print size: {w} x {h} mm | base {base} mm + color layers {color} mm
Holes preserved: {holes} | area removed by min-feature filter: {dropped} mm^2

Bambu Studio import
-------------------
1. Drag ALL .stl files into Bambu Studio at once.
2. When asked "Load these files as a single object with multiple parts?" -> YES.
3. Parts land pre-aligned: base at Z0, color layers on top.
4. Click each part, assign the AMS filament matching the hex in its filename.
5. Slice and print.
"""


def package_zip(result):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        filelist = []
        for fname, mesh, hx, role in result["meshes"]:
            z.writestr(fname, mesh.export(file_type="stl"))
            filelist.append(f"{fname:<40s} {hx} ({role})")
        z.writestr(f"{result['name']}.scad", result["scad"])
        z.writestr("palette.json", json.dumps({
            "palette": [L["hex"] for L in result["layers"]],
            "stats": result["stats"],
        }, indent=2))
        s = result["stats"]
        z.writestr("README.txt", README.format(
            name=result["name"], filelist="\n".join(filelist),
            w=s["size_mm"][0], h=s["size_mm"][1], base=s["base_mm"],
            color=s["color_mm"], holes=s["holes"], dropped=s["dropped_mm2"],
        ))
    buf.seek(0)
    return buf
