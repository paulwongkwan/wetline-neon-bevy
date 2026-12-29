#!/usr/bin/env python3
"""Quantitative pixel error budget analyzer for Wetline Bevy vs Reference captures.

Uses pure Pillow + Python stdlib (zero numpy/scipy dependencies).
For every Game (16) and Film (6) shot, computes:
  1. Pixel Sim %, Global SSIM %, MAE (0..255), signed RGB bias (actual - ref)
  2. (dx, dy) integer shift sweep in [-3..+3] to detect camera/UI offsets
  3. Per-channel linear affine color fit (a * actual + b -> ref) ceiling
  4. Top 5 worst 128x128 tiles with % share of total shot error and RGB means
  5. Cross-suite summary ranking worst shots and lighting-vs-geometry split

Usage:
  python tools/error_budget.py [--json-out tools/error_budget.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parent.parent
C1 = (0.01 * 255.0) ** 2
C2 = (0.03 * 255.0) ** 2

GAME_SHOTS = [
    "pause", "racing_chase", "pass_clay", "racing_bonnet", "settings", "results",
    "title", "pass_droplets", "countdown", "controls", "pass_road", "pass_regular",
    "racing_onboard", "pass_orbit", "pass_normals", "pass_wireframe",
]

FILM_PAIRS = [
    ("f0085", ROOT / "reference/game/screens/film/f0085.jpg", ROOT / "bevy_film_captures/0085.png"),
    ("f0390", ROOT / "reference/game/screens/film/f0390.jpg", ROOT / "bevy_film_captures/0390.png"),
    ("f0442", ROOT / "reference/game/screens/film/f0442.jpg", ROOT / "bevy_film_captures/0442.png"),
    ("f1089", ROOT / "reference/game/screens/film/f1089.jpg", ROOT / "bevy_film_captures/1089.png"),
    ("f1260", ROOT / "reference/game/screens/film/f1260.jpg", ROOT / "bevy_film_captures/1260.png"),
    ("f1321", ROOT / "reference/film/stills/frame_1321.jpg", ROOT / "bevy_film_captures/1321.png"),
]


def _flat(img: Image.Image) -> List[int]:
    return list(img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata())


def _global_ssim_l(ref_rgb: Image.Image, act_rgb: Image.Image) -> float:
    rl = ref_rgb.convert("L")
    al = act_rgb.convert("L")
    sr = ImageStat.Stat(rl)
    sa = ImageStat.Stat(al)
    mr, ma = sr.mean[0], sa.mean[0]
    vr, va = max(0.0, sr.var[0]), max(0.0, sa.var[0])
    # Exact covariance via E[X*Y] = (E[(X+Y)^2] - E[(X-Y)^2]) / 4 using fast C stats?
    # Better: compute on 2x-downsampled BOX image (~230k floats, ~20ms) for exact cov.
    sz = (max(1, rl.width // 2), max(1, rl.height // 2))
    a = _flat(rl.resize(sz, Image.Resampling.BOX))
    b = _flat(al.resize(sz, Image.Resampling.BOX))
    n = len(a)
    mra, mba = sum(a) / n, sum(b) / n
    cov = (sum(x * y for x, y in zip(a, b)) / n) - mra * mba
    num = (2.0 * mr * ma + C1) * (2.0 * cov + C2)
    den = (mr * mr + ma * ma + C1) * (vr + va + C2)
    return max(0.0, min(1.0, (num / den) if den > 0 else 1.0)) * 100.0


def _mae_rgb(a: Image.Image, b: Image.Image) -> float:
    diff = ImageChops.difference(a, b)
    st = ImageStat.Stat(diff)
    return sum(st.mean) / 3.0


def _shift_sweep(ref_rgb: Image.Image, act_rgb: Image.Image, radius: int = 3) -> Tuple[int, int, float, float]:
    """Find integer (dx, dy) applied to actual image that maximizes pixel similarity."""
    w, h = ref_rgb.size
    # Compare on shared interior box shrunk by radius so every shift has exact same pixel count
    ref_in = ref_rgb.crop((radius, radius, w - radius, h - radius))
    base_mae = _mae_rgb(ref_in, act_rgb.crop((radius, radius, w - radius, h - radius)))
    base_sim = 100.0 * (1.0 - base_mae / 255.0)
    best_dx, best_dy, best_mae = 0, 0, base_mae
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            # Shift actual by (dx, dy) -> sample actual at (x - dx, y - dy)
            act_c = act_rgb.crop((radius - dx, radius - dy, w - radius - dx, h - radius - dy))
            mae = _mae_rgb(ref_in, act_c)
            if mae < best_mae:
                best_mae = mae
                best_dx, best_dy = dx, dy
    best_sim = 100.0 * (1.0 - best_mae / 255.0)
    return best_dx, best_dy, best_sim, best_sim - base_sim


def _affine_ceiling(ref_rgb: Image.Image, act_rgb: Image.Image) -> Tuple[float, float, List[Tuple[float, float]]]:
    """Fit global per-channel y ≈ a*x + b (x=actual, y=ref) on 4x-downsampled stats, apply at full res."""
    # Exact least-squares slope & intercept on full-res sampled grid (320x180 BOX for speed)
    sw, sh = max(1, ref_rgb.width // 4), max(1, ref_rgb.height // 4)
    rs = ref_rgb.resize((sw, sh), Image.Resampling.BOX).split()
    as_ = act_rgb.resize((sw, sh), Image.Resampling.BOX).split()
    params: List[Tuple[float, float]] = []
    mapped_channels: List[Image.Image] = []
    for rc, ac, ac_full in zip(rs, as_, act_rgb.split()):
        xs = _flat(ac)
        ys = _flat(rc)
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        var_x = sum((x - mx) ** 2 for x in xs) / n
        cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
        a = (cov_xy / var_x) if var_x > 1e-6 else 1.0
        a = max(0.25, min(4.0, a))
        b = my - a * mx
        params.append((round(a, 3), round(b, 2)))
        lut = [max(0, min(255, int(round(a * v + b)))) for v in range(256)]
        mapped_channels.append(ac_full.point(lut))
    fitted = Image.merge("RGB", mapped_channels)
    mae_fit = _mae_rgb(ref_rgb, fitted)
    sim_fit = 100.0 * (1.0 - mae_fit / 255.0)
    return sim_fit, mae_fit, params


def _top_tiles(ref_rgb: Image.Image, act_rgb: Image.Image, tile: int = 128, top_k: int = 5) -> List[Dict]:
    w, h = ref_rgb.size
    diff = ImageChops.difference(ref_rgb, act_rgb)
    total_abs = 0.0
    tiles: List[Dict] = []
    for y0 in range(0, h, tile):
        y1 = min(h, y0 + tile)
        for x0 in range(0, w, tile):
            x1 = min(w, x0 + tile)
            box = (x0, y0, x1, y1)
            area = (x1 - x0) * (y1 - y0)
            ds = ImageStat.Stat(diff.crop(box))
            t_mae = sum(ds.mean) / 3.0
            t_abs = t_mae * area
            total_abs += t_abs
            rm = ImageStat.Stat(ref_rgb.crop(box)).mean
            am = ImageStat.Stat(act_rgb.crop(box)).mean
            tiles.append({
                "x0": x0, "y0": y0, "w": x1 - x0, "h": y1 - y0,
                "mae": t_mae,
                "abs_err": t_abs,
                "ref_rgb": [round(v, 1) for v in rm],
                "act_rgb": [round(v, 1) for v in am],
                "bias_rgb": [round(am[c] - rm[c], 1) for c in range(3)],
            })
    for t in tiles:
        t["pct_of_error"] = round((t["abs_err"] / total_abs * 100.0) if total_abs > 0 else 0.0, 2)
        t["mae"] = round(t["mae"], 2)
        del t["abs_err"]
    tiles.sort(key=lambda t: t["pct_of_error"], reverse=True)
    return tiles[:top_k]


def _classify_tile(shot: str, x0: int, y0: int) -> str:
    """Rough semantic region bucket for 1280x720 Wetline captures."""
    if shot in ("title", "settings", "controls", "pause", "results"):
        if x0 < 512:
            return "ui_left_scrim"
        if shot == "results" and x0 >= 768 and y0 >= 128 and y0 < 576:
            return "ui_timing_card"
        if y0 < 256:
            return "sky_trees"
        return "car_road"
    if shot == "pass_orbit":
        if y0 >= 512:
            return "ui_replay_bar"
        return "studio_chassis_bg"
    if shot in ("f0442",):
        if x0 >= 256 and x0 < 1024 and y0 >= 128 and y0 < 640:
            return "film_card_studio"
        return "studio_bg"
    # Onboard / bonnet / chase / countdown / replay / film road
    if y0 < 128 and (x0 < 256 or x0 >= 1024) and shot in ("racing_onboard", "racing_bonnet", "racing_chase", "countdown"):
        return "ui_hud_top"
    if y0 >= 576 and shot.startswith("pass_"):
        return "ui_replay_bar"
    if shot == "racing_chase":
        if y0 >= 256 and x0 >= 384 and x0 < 896:
            return "car_exterior"
        return "road_forest_chase"
    if shot == "racing_bonnet":
        return "hood_lower" if y0 >= 512 else ("sky_forest" if y0 < 256 else "road_verge")
    # Onboard cockpit views
    if x0 < 256 and y0 < 512:
        return "driver_helmet_left"
    if y0 >= 384:
        return "cockpit_dash_wheel_arms"
    if y0 < 256:
        return "windscreen_forest_sky"
    return "windscreen_road_wiper"


def analyze_shot(name: str, suite: str, ref_path: Path, act_path: Path) -> Dict:
    ref_img = Image.open(ref_path).convert("RGB")
    act_img = Image.open(act_path).convert("RGB")
    orig_ref_sz = ref_img.size
    if ref_img.size != act_img.size:
        ref_img = ref_img.resize(act_img.size, Image.Resampling.LANCZOS)

    mae = _mae_rgb(ref_img, act_img)
    sim = 100.0 * (1.0 - mae / 255.0)
    ssim = _global_ssim_l(ref_img, act_img)
    rm = ImageStat.Stat(ref_img).mean
    am = ImageStat.Stat(act_img).mean
    bias = [round(am[c] - rm[c], 2) for c in range(3)]  # actual - ref

    dx, dy, shift_sim, shift_gain = _shift_sweep(ref_img, act_img, radius=3)
    aff_sim, aff_mae, aff_params = _affine_ceiling(ref_img, act_img)
    tiles = _top_tiles(ref_img, act_img, tile=128, top_k=5)
    for t in tiles:
        t["bucket"] = _classify_tile(name, t["x0"], t["y0"])

    return {
        "name": name,
        "suite": suite,
        "ref_orig_size": list(orig_ref_sz),
        "eval_size": list(act_img.size),
        "pixel_sim_pct": round(sim, 3),
        "global_ssim_pct": round(ssim, 3),
        "mae": round(mae, 3),
        "bias_rgb": bias,
        "best_shift": [dx, dy],
        "shift_sim_pct": round(shift_sim, 3),
        "shift_gain_pct": round(shift_gain, 3),
        "affine_ceiling_pct": round(aff_sim, 3),
        "affine_gain_pct": round(aff_sim - sim, 3),
        "affine_mae": round(aff_mae, 3),
        "affine_ab_rgb": aff_params,
        "geom_gap_pct": round(100.0 - aff_sim, 3),
        "top_tiles": tiles,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default="tools/error_budget.json")
    args = ap.parse_args()

    results: List[Dict] = []
    for name in GAME_SHOTS:
        rp = ROOT / "ref_captures" / f"{name}.png"
        ap_ = ROOT / "bevy_captures" / f"{name}.png"
        if rp.exists() and ap_.exists():
            results.append(analyze_shot(name, "game", rp, ap_))
    for name, rp, ap_ in FILM_PAIRS:
        if rp.exists() and ap_.exists():
            results.append(analyze_shot(name, "film", rp, ap_))

    out_path = ROOT / args.json_out
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Sort worst first within each suite
    for suite in ("game", "film"):
        sub = sorted([r for r in results if r["suite"] == suite], key=lambda r: r["pixel_sim_pct"])
        print(f"\n=== {suite.upper()} ERROR BUDGET (worst -> best) ===")
        print("| Shot | Sim % | SSIM % | MAE | Bias (dR,dG,dB) | Shift (dx,dy) | +Gain | Affine % | +Color | Geom Gap | Top Tile (x,y,mae,share%) |")
        print("|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|")
        for r in sub:
            b = r["bias_rgb"]
            t0 = r["top_tiles"][0]
            print(
                f"| {r['name']} | {r['pixel_sim_pct']:.2f}% | {r['global_ssim_pct']:.2f}% | {r['mae']:.2f} | "
                f"({b[0]:+.1f},{b[1]:+.1f},{b[2]:+.1f}) | ({r['best_shift'][0]:+d},{r['best_shift'][1]:+d}) | "
                f"+{r['shift_gain_pct']:.2f}% | {r['affine_ceiling_pct']:.2f}% | +{r['affine_gain_pct']:.2f}% | "
                f"{r['geom_gap_pct']:.2f}% | ({t0['x0']},{t0['y0']}) mae={t0['mae']:.1f} ({t0['pct_of_error']:.1f}% {t0['bucket']}) |"
            )

        mean_sim = sum(r["pixel_sim_pct"] for r in sub) / len(sub)
        mean_aff = sum(r["affine_ceiling_pct"] for r in sub) / len(sub)
        mean_color = sum(r["affine_gain_pct"] for r in sub) / len(sub)
        mean_geom = sum(r["geom_gap_pct"] for r in sub) / len(sub)
        print(f"Suite mean: Sim={mean_sim:.2f}% | Color/Tone recoverable=+{mean_color:.2f}% -> Affine ceiling={mean_aff:.2f}% | Pure geom/tex/pos gap={mean_geom:.2f}%")

    # Aggregate top-5-tile error weight by semantic bucket (Game suite)
    bucket_err: Dict[str, float] = {}
    for r in results:
        if r["suite"] != "game":
            continue
        shot_mae = r["mae"]
        for t in r["top_tiles"]:
            w = shot_mae * (t["pct_of_error"] / 100.0)
            bucket_err[t["bucket"]] = bucket_err.get(t["bucket"], 0.0) + w
    tot_b = sum(bucket_err.values()) or 1.0
    print("\n=== GAME ERROR CONTRIBUTORS (from Top-5 128x128 tiles per shot) ===")
    for k, v in sorted(bucket_err.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {k:26s}: {v/tot_b*100:5.1f}%  (weighted MAE {v:.2f})")

    # Print exact top 5 tiles for the 6 worst Game shots + 4 key Film shots
    print("\n=== DETAILED TOP-5 128x128 HOTSPOTS (worst shots) ===")
    focus = [
        "pass_wireframe", "pass_normals", "pass_orbit", "racing_onboard", "pass_regular", "controls", "title",
        "f0085", "f0442", "f1089", "f1260",
    ]
    by_name = {r["name"]: r for r in results}
    for name in focus:
        r = by_name.get(name)
        if not r:
            continue
        print(f"\n[{r['suite'].upper()}] {name}: sim={r['pixel_sim_pct']:.2f}% affine={r['affine_ceiling_pct']:.2f}% (a,b)={r['affine_ab_rgb']}")
        for t in r["top_tiles"]:
            print(f"  tile({t['x0']:4d},{t['y0']:3d}) mae={t['mae']:5.1f} ({t['pct_of_error']:5.1f}%) ref={t['ref_rgb']} act={t['act_rgb']} d={t['bias_rgb']} [{t['bucket']}]")

    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
