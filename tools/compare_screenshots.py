#!/usr/bin/env python3
"""Compare reference and actual screenshots using pure Pillow (no numpy/skimage).

Usage:
  Single pair:
    python tools/compare_screenshots.py ref.png actual.png [--diff-out diff.png] [--amp 6] [--threshold 99.0] [--json]
  Batch directory:
    python tools/compare_screenshots.py ref_dir actual_dir [--diff-dir diffs] [--amp 6] [--threshold 99.0] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import accumulate
from operator import add, mul, sub
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageStat

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# SSIM constants for [0, 255] dynamic range
C1 = (0.01 * 255.0) ** 2  # 6.5025
C2 = (0.03 * 255.0) ** 2  # 58.5225


def _box_mean_2d(vals: List[float], w: int, h: int, win: int = 11) -> List[float]:
    """Exact O(W*H) 2D box mean (valid region: (w-win+1) x (h-win+1)) using C-backed itertools.accumulate."""
    inv = 1.0 / (win * win)
    out_w = w - win + 1
    hsum: List[float] = [0.0] * (h * out_w)
    for y in range(h):
        s = y * w
        d = y * out_w
        acc = [0.0]
        acc.extend(accumulate(vals[s : s + w], add))
        hsum[d : d + out_w] = map(sub, acc[win:], acc[:-win])
    out_h = h - win + 1
    out: List[float] = [0.0] * (out_w * out_h)
    scale_fn = lambda v: v * inv
    for x in range(out_w):
        acc = [0.0]
        acc.extend(accumulate(hsum[x::out_w], add))
        out[x::out_w] = map(scale_fn, map(sub, acc[win:], acc[:-win]))
    return out


def _flat_pixels(img: Image.Image) -> List[int]:
    return list(img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata())


def _ssim_channel(a_img: Image.Image, b_img: Image.Image, win: int = 11) -> Tuple[float, float]:
    """Compute (global_ssim_pct, windowed_ssim_pct) for two single-channel L images in [0,255]."""
    w, h = a_img.size
    a = _flat_pixels(a_img)
    b = _flat_pixels(b_img)
    n = len(a)
    if n == 0:
        return 100.0, 100.0

    mu_a = sum(a) / n
    mu_b = sum(b) / n
    a2 = list(map(mul, a, a))
    b2 = list(map(mul, b, b))
    ab = list(map(mul, a, b))
    var_a = max(0.0, (sum(a2) / n) - mu_a * mu_a)
    var_b = max(0.0, (sum(b2) / n) - mu_b * mu_b)
    cov_ab = (sum(ab) / n) - mu_a * mu_b

    g_num = (2.0 * mu_a * mu_b + C1) * (2.0 * cov_ab + C2)
    g_den = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2)
    global_ssim = (g_num / g_den) if g_den > 0.0 else 1.0

    if w < win or h < win:
        g_pct = max(0.0, min(1.0, global_ssim)) * 100.0
        return g_pct, g_pct

    mu1 = _box_mean_2d(a, w, h, win)
    mu2 = _box_mean_2d(b, w, h, win)
    m_a2 = _box_mean_2d(a2, w, h, win)
    m_b2 = _box_mean_2d(b2, w, h, win)
    m_ab = _box_mean_2d(ab, w, h, win)

    total = 0.0
    m = len(mu1)
    for u1, u2, ma2, mb2, mab in zip(mu1, mu2, m_a2, m_b2, m_ab):
        u1s = u1 * u1
        u2s = u2 * u2
        u12 = u1 * u2
        s1s = ma2 - u1s
        if s1s < 0.0:
            s1s = 0.0
        s2s = mb2 - u2s
        if s2s < 0.0:
            s2s = 0.0
        den = (u1s + u2s + C1) * (s1s + s2s + C2)
        total += ((2.0 * u12 + C1) * (2.0 * (mab - u12) + C2)) / den if den > 0.0 else 1.0
    win_ssim = total / m

    return max(0.0, min(1.0, global_ssim)) * 100.0, max(0.0, min(1.0, win_ssim)) * 100.0


def _pct_within(diff_max_hist: List[int], total: int, tol: int) -> float:
    return (sum(diff_max_hist[: tol + 1]) / total) * 100.0 if total else 0.0


def make_diff_image(ref_rgb: Image.Image, act_rgb: Image.Image, amp: int = 6) -> Image.Image:
    """Create a horizontal [ref | actual | amplified diff] diagnostic image."""
    w, h = ref_rgb.size
    diff = ImageChops.difference(ref_rgb, act_rgb)
    # Amplify difference per channel and clamp to 255
    amp_diff = diff.point(lambda p: min(255, p * amp))

    pad = 24  # header strip height
    canvas = Image.new("RGB", (w * 3, h + pad), (18, 22, 26))
    canvas.paste(ref_rgb, (0, pad))
    canvas.paste(act_rgb, (w, pad))
    canvas.paste(amp_diff, (w * 2, pad))

    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), f"REFERENCE ({w}x{h})", fill=(210, 220, 225))
    draw.text((w + 8, 6), f"ACTUAL ({w}x{h})", fill=(210, 220, 225))
    draw.text((w * 2 + 8, 6), f"ABS DIFF x{amp}", fill=(255, 190, 120))
    return canvas


def compare_pair(
    ref_path: Path,
    act_path: Path,
    diff_out: Optional[Path] = None,
    amp: int = 6,
    threshold: float = 99.0,
    allow_resize: bool = False,
    fast_ssim: bool = False,
    rgb_ssim: bool = False,
) -> Dict:
    ref_img = Image.open(ref_path).convert("RGB")
    act_img = Image.open(act_path).convert("RGB")

    ref_size = ref_img.size
    act_size = act_img.size
    size_match = ref_size == act_size

    if not size_match:
        if not allow_resize:
            return {
                "name": ref_path.stem,
                "ref": str(ref_path),
                "actual": str(act_path),
                "ref_size": list(ref_size),
                "actual_size": list(act_size),
                "size_match": False,
                "pass": False,
                "error": f"Dimension mismatch: ref={ref_size[0]}x{ref_size[1]} vs actual={act_size[0]}x{act_size[1]}",
            }
        act_img = act_img.resize(ref_size, Image.Resampling.LANCZOS)

    # Per-pixel absolute difference (exact uint8)
    diff = ImageChops.difference(ref_img, act_img)
    diff_stat = ImageStat.Stat(diff)
    mean_abs_rgb = sum(diff_stat.mean) / 3.0
    pixel_sim_pct = 100.0 * (1.0 - mean_abs_rgb / 255.0)

    # MSE & PSNR across RGB
    mse_rgb = sum(diff_stat.rms[c] ** 2 for c in range(3)) / 3.0
    if mse_rgb <= 1e-12:
        psnr_db = float("inf")
    else:
        psnr_db = 10.0 * math.log10((255.0 * 255.0) / mse_rgb)

    # Max-channel diff per pixel -> exact tolerance percentages via histogram
    dr, dg, db = diff.split()
    dmax = ImageChops.lighter(ImageChops.lighter(dr, dg), db)
    hist = dmax.histogram()
    total_px = ref_size[0] * ref_size[1]
    within_0 = _pct_within(hist, total_px, 0)
    within_2 = _pct_within(hist, total_px, 2)
    within_5 = _pct_within(hist, total_px, 5)
    within_10 = _pct_within(hist, total_px, 10)
    max_err = max((i for i, count in enumerate(hist) if count > 0), default=0)

    # Global & windowed SSIM on Rec.601 luminance (L)
    ref_l = ref_img.convert("L")
    act_l = act_img.convert("L")
    if fast_ssim:
        sz = (max(1, ref_l.width // 2), max(1, ref_l.height // 2))
        global_ssim_pct, _ = _ssim_channel(ref_l, act_l, win=100000)  # full-res global SSIM in ~20ms? No, skip win
        _, win_ssim_pct = _ssim_channel(
            ref_l.resize(sz, Image.Resampling.BOX),
            act_l.resize(sz, Image.Resampling.BOX),
            win=7,
        )
    else:
        global_ssim_pct, win_ssim_pct = _ssim_channel(ref_l, act_l, win=11)

    rgb_win_ssim_pct: Optional[float] = None
    if rgb_ssim:
        rgb_win = []
        for rc, ac in zip(ref_img.split(), act_img.split()):
            _, ws = _ssim_channel(rc, ac, win=11)
            rgb_win.append(ws)
        rgb_win_ssim_pct = round(sum(rgb_win) / 3.0, 4)

    passed = size_match and (pixel_sim_pct >= threshold) and (win_ssim_pct >= threshold)

    if diff_out is not None:
        diff_out.parent.mkdir(parents=True, exist_ok=True)
        make_diff_image(ref_img, act_img, amp=amp).save(diff_out)

    return {
        "name": ref_path.stem,
        "ref": str(ref_path),
        "actual": str(act_path),
        "ref_size": list(ref_size),
        "actual_size": list(act_size),
        "size_match": size_match,
        "mean_abs_error": round(mean_abs_rgb, 4),
        "max_channel_error": max_err,
        "pixel_similarity_pct": round(pixel_sim_pct, 4),
        "global_ssim_pct": round(global_ssim_pct, 4),
        "windowed_ssim_pct": round(win_ssim_pct, 4),
        "rgb_windowed_ssim_pct": rgb_win_ssim_pct,
        "ssim_mode": "half-res-7x7" if fast_ssim else "full-res-11x11",
        "psnr_db": round(psnr_db, 3) if math.isfinite(psnr_db) else "inf",
        "within_0_pct": round(within_0, 4),
        "within_2_pct": round(within_2, 4),
        "within_5_pct": round(within_5, 4),
        "within_10_pct": round(within_10, 4),
        "threshold_pct": threshold,
        "diff_out": str(diff_out) if diff_out else None,
        "pass": passed,
    }


def collect_images(directory: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out.setdefault(p.stem, p)
    return out


def fmt_psnr(v) -> str:
    return "inf" if v == "inf" else f"{v:.2f} dB"


def print_single(res: Dict) -> None:
    if res.get("error"):
        print(f"FAIL [{res['name']}]: {res['error']}")
        return
    status = "PASS" if res["pass"] else "FAIL"
    print(f"=== {status}: {res['name']} (threshold >= {res['threshold_pct']:.2f}%) ===")
    print(f"  Dimensions:        {res['ref_size'][0]}x{res['ref_size'][1]} (match={res['size_match']})")
    print(f"  Pixel similarity:  {res['pixel_similarity_pct']:.4f}% (MAE={res['mean_abs_error']:.4f}, max={res['max_channel_error']})")
    print(f"  Global SSIM:       {res['global_ssim_pct']:.4f}%")
    print(f"  Windowed SSIM (L): {res['windowed_ssim_pct']:.4f}% ({res['ssim_mode']})")
    if res.get("rgb_windowed_ssim_pct") is not None:
        print(f"  Windowed SSIM RGB: {res['rgb_windowed_ssim_pct']:.4f}%")
    print(f"  PSNR:              {fmt_psnr(res['psnr_db'])}")
    print(f"  Within <=0/2/5/10: {res['within_0_pct']:.2f}% / {res['within_2_pct']:.2f}% / {res['within_5_pct']:.2f}% / {res['within_10_pct']:.2f}%")
    if res.get("diff_out"):
        print(f"  Diff saved:        {res['diff_out']}")


def print_batch(results: List[Dict], missing_actual: List[str], threshold: float) -> None:
    print(f"| Shot | Size | Pixel Sim % | Global SSIM % | Win SSIM % | PSNR | <=2 / <=5 / <=10 % | Status |")
    print(f"|---|---|---:|---:|---:|---:|---:|---|")
    for r in results:
        if r.get("error"):
            print(f"| {r['name']} | {r['ref_size'][0]}x{r['ref_size'][1]} vs {r['actual_size'][0]}x{r['actual_size'][1]} | — | — | — | — | — | FAIL (size) |")
        else:
            st = "PASS" if r["pass"] else "FAIL"
            sz = f"{r['ref_size'][0]}x{r['ref_size'][1]}"
            tol = f"{r['within_2_pct']:.1f}/{r['within_5_pct']:.1f}/{r['within_10_pct']:.1f}"
            print(
                f"| {r['name']} | {sz} | {r['pixel_similarity_pct']:.2f}% | {r['global_ssim_pct']:.2f}% | "
                f"{r['windowed_ssim_pct']:.2f}% | {fmt_psnr(r['psnr_db'])} | {tol} | {st} |"
            )
    for name in missing_actual:
        print(f"| {name} | — | — | — | — | — | — | MISSING |")
    passed = sum(1 for r in results if r["pass"])
    total = len(results) + len(missing_actual)
    print(f"\nSummary: {passed}/{total} passed (threshold >= {threshold:.2f}% pixel sim AND windowed SSIM)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare reference vs actual screenshots.")
    ap.add_argument("ref", help="Reference image file or directory")
    ap.add_argument("actual", help="Actual image file or directory")
    ap.add_argument("--diff-out", help="Output path for single-pair side-by-side diff PNG")
    ap.add_argument("--diff-dir", help="Output directory for batch diff PNGs")
    ap.add_argument("--amp", type=int, default=6, help="Diff amplification factor (default: 6)")
    ap.add_argument("--threshold", type=float, default=99.0, help="Pass threshold %% (default: 99.0)")
    ap.add_argument("--allow-resize", action="store_true", help="Resize actual to ref size if mismatched")
    ap.add_argument("--fast", action="store_true", help="Compute windowed SSIM at half resolution (7x7, ~4x faster)")
    ap.add_argument("--rgb-ssim", action="store_true", help="Also compute per-channel RGB windowed SSIM")
    ap.add_argument("--json", action="store_true", help="Output JSON instead of text/markdown")
    args = ap.parse_args()

    ref_p = Path(args.ref)
    act_p = Path(args.actual)

    if ref_p.is_dir() and act_p.is_dir():
        refs = collect_images(ref_p)
        acts = collect_images(act_p)
        results = []
        missing = []
        diff_dir = Path(args.diff_dir) if args.diff_dir else None
        for stem, rp in refs.items():
            if stem not in acts:
                missing.append(stem)
                continue
            dout = (diff_dir / f"{stem}_diff.png") if diff_dir else None
            results.append(compare_pair(rp, acts[stem], dout, args.amp, args.threshold, args.allow_resize, args.fast, args.rgb_ssim))
        all_ok = (len(missing) == 0) and all(r["pass"] for r in results)
        if args.json:
            print(json.dumps({"threshold_pct": args.threshold, "results": results, "missing": missing, "pass": all_ok}, indent=2))
        else:
            print_batch(results, missing, args.threshold)
        return 0 if all_ok else 1

    if ref_p.is_file() and act_p.is_file():
        dout = Path(args.diff_out) if args.diff_out else None
        res = compare_pair(ref_p, act_p, dout, args.amp, args.threshold, args.allow_resize, args.fast, args.rgb_ssim)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print_single(res)
        return 0 if res["pass"] else 1

    print("Error: ref and actual must both be files or both be directories.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
