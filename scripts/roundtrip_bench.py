#!/usr/bin/env python3
"""HyperTrace 6-Tier Complexity SVG -> PNG -> HyperTrace SVG Round-Trip Benchmark.

Generates 6 ground-truth 1280x720 SVGs of increasing vector complexity (flat geometric,
pure linear+radial gradients, glossy UI icon with thin bevel, 5-stop sunset poster,
dashboard infographic, and 141-shape geometric mandala), rasterizes each to PNG, traces
it back to SVG with HyperTrace, re-rasterizes the output SVG with the exact same renderer,
and reports:
  - Ground-truth vs traced object count (inflation ratio)
  - Recovered <linearGradient> and <radialGradient> counts
  - Output SVG size vs ground-truth SVG and PNG (% PNG)
  - Exact SSIM (%) and PSNR (dB) via ffmpeg
  - Trace latency (ms) and optional 2x3 split-screen visual diff grid (--grid)

Usage:
  python3 scripts/roundtrip_bench.py
  python3 scripts/roundtrip_bench.py --preset compact --grid /tmp/roundtrip.jpg
"""

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

SWIFT_SVG2PNG = r'''
import Cocoa
import WebKit

let args = CommandLine.arguments
guard args.count >= 5,
      let w = Int(args[3]),
      let h = Int(args[4]) else {
    fputs("Usage: svg2png <in.svg> <out.png> <w> <h>\n", stderr)
    exit(1)
}
let inPath = args[1]
let outPath = args[2]
let svgStr = try String(contentsOfFile: inPath, encoding: .utf8)
let html = """
<!doctype html><html><head><style>
* { margin: 0; padding: 0; }
html, body { width: \(w)px; height: \(h)px; overflow: hidden; background: transparent; }
svg { width: \(w)px; height: \(h)px; display: block; }
</style></head><body>\(svgStr)</body></html>
"""

class Renderer: NSObject, WKNavigationDelegate {
    let webView: WKWebView
    let w: Int
    let h: Int
    let outPath: String

    init(w: Int, h: Int, outPath: String) {
        self.w = w
        self.h = h
        self.outPath = outPath
        let cfg = WKWebViewConfiguration()
        self.webView = WKWebView(frame: NSRect(x: 0, y: 0, width: w, height: h), configuration: cfg)
        self.webView.setValue(false, forKey: "drawsBackground")
        super.init()
        self.webView.navigationDelegate = self
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        let sc = WKSnapshotConfiguration()
        sc.rect = CGRect(x: 0, y: 0, width: w, height: h)
        sc.snapshotWidth = NSNumber(value: w)
        webView.takeSnapshot(with: sc) { image, err in
            guard let img = image else {
                fputs("Snapshot failed: \(err?.localizedDescription ?? "unknown")\n", stderr)
                exit(1)
            }
            let bitmap = NSBitmapImageRep(
                bitmapDataPlanes: nil,
                pixelsWide: self.w,
                pixelsHigh: self.h,
                bitsPerSample: 8,
                samplesPerPixel: 4,
                hasAlpha: true,
                isPlanar: false,
                colorSpaceName: .deviceRGB,
                bytesPerRow: 0,
                bitsPerPixel: 0
            )!
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
            img.draw(in: NSRect(x: 0, y: 0, width: self.w, height: self.h),
                     from: .zero, operation: .copy, fraction: 1.0)
            NSGraphicsContext.restoreGraphicsState()
            if let png = bitmap.representation(using: .png, properties: [:]) {
                try? png.write(to: URL(fileURLWithPath: self.outPath))
            }
            NSApp.terminate(nil)
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let r = Renderer(w: w, h: h, outPath: outPath)
r.webView.loadHTMLString(html, baseURL: nil)
app.run()
'''


def build_svg_suite(svg_dir: str) -> list[str]:
    os.makedirs(svg_dir, exist_ok=True)

    # Level 1: Minimal Flat Geometric (7 shapes, 0 gradients)
    s1 = """<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <rect width="1280" height="720" fill="#f8fafc"/>
  <rect x="90" y="90" width="320" height="540" fill="#0f172a"/>
  <circle cx="480" cy="360" r="210" fill="#ef4444"/>
  <polygon points="740,120 1160,120 950,600" fill="#2563eb"/>
  <rect x="640" y="420" width="520" height="110" fill="#facc15"/>
  <circle cx="950" cy="280" r="78" fill="#10b981"/>
  <rect x="150" y="160" width="200" height="44" fill="#f8fafc"/>
</svg>"""

    # Level 2: Pure Gradients (3 shapes: 3-stop diagonal linear + off-center 3D radial sphere + 2-stop card)
    s2 = """<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0b3d91"/>
      <stop offset="50%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#fde68a"/>
    </linearGradient>
    <radialGradient id="orb" cx="45%" cy="42%" r="55%">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="45%" stop-color="#f43f5e"/>
      <stop offset="100%" stop-color="#4c0519"/>
    </radialGradient>
    <linearGradient id="card" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#312e81"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <rect width="1280" height="720" fill="url(#bg)"/>
  <rect x="760" y="130" width="400" height="460" rx="44" fill="url(#card)"/>
  <circle cx="420" cy="360" r="230" fill="url(#orb)"/>
</svg>"""

    # Level 3: Glossy UI App Icon with Radial Glow & Crisp 6px Bevel (10 shapes, 4 gradients)
    s3 = """<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <defs>
    <radialGradient id="glow" cx="50%" cy="50%" r="60%">
      <stop offset="0%" stop-color="#1e2a6e"/>
      <stop offset="45%" stop-color="#0c1130"/>
      <stop offset="100%" stop-color="#030510"/>
    </radialGradient>
    <linearGradient id="squircle" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#334155"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <linearGradient id="rim" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#94a3b8"/>
      <stop offset="50%" stop-color="#334155"/>
      <stop offset="100%" stop-color="#64748b"/>
    </linearGradient>
    <radialGradient id="core" cx="45%" cy="40%" r="55%">
      <stop offset="0%" stop-color="#e0f2fe"/>
      <stop offset="40%" stop-color="#38bdf8"/>
      <stop offset="80%" stop-color="#6366f1"/>
      <stop offset="100%" stop-color="#1e1b4b"/>
    </radialGradient>
  </defs>
  <rect width="1280" height="720" fill="url(#glow)"/>
  <rect x="430" y="150" width="420" height="420" rx="92" fill="url(#squircle)" stroke="url(#rim)" stroke-width="6"/>
  <circle cx="640" cy="360" r="148" fill="url(#core)"/>
  <polygon points="640,255 685,355 640,465 595,355" fill="#ffffff" opacity="0.88"/>
  <circle cx="640" cy="355" r="24" fill="#0284c7"/>
  <rect x="110" y="560" width="220" height="18" rx="9" fill="#38bdf8"/>
  <rect x="110" y="596" width="150" height="14" rx="7" fill="#64748b"/>
  <rect x="950" y="560" width="220" height="18" rx="9" fill="#a855f7"/>
  <rect x="1020" y="596" width="150" height="14" rx="7" fill="#64748b"/>
  <circle cx="150" cy="140" r="36" fill="#22d3ee"/>
</svg>"""

    # Level 4: Layered Vector Sunset Poster (18 shapes, 6 gradients)
    trees = [
        f'<polygon points="{tx},{560 - th} {tx - 36},560 {tx + 36},560" fill="#0c1425"/>'
        for tx, th in [(110, 120), (170, 155), (235, 110), (1040, 130), (1105, 165), (1175, 115)]
    ]
    s4 = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <defs>
    <linearGradient id="sky" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="28%" stop-color="#1d4ed8"/>
      <stop offset="56%" stop-color="#ec4899"/>
      <stop offset="80%" stop-color="#fb923c"/>
      <stop offset="100%" stop-color="#fef08a"/>
    </linearGradient>
    <radialGradient id="sun" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="55%" stop-color="#fde047"/>
      <stop offset="100%" stop-color="#f97316"/>
    </radialGradient>
    <linearGradient id="m1" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#7c3aed"/>
      <stop offset="100%" stop-color="#312e81"/>
    </linearGradient>
    <linearGradient id="m2" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#4c1d95"/>
      <stop offset="100%" stop-color="#1e1b4b"/>
    </linearGradient>
    <linearGradient id="lake" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#fb923c"/>
      <stop offset="40%" stop-color="#7e22ce"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <linearGradient id="shore" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#090d1a"/>
      <stop offset="50%" stop-color="#1e293b"/>
      <stop offset="100%" stop-color="#090d1a"/>
    </linearGradient>
  </defs>
  <rect width="1280" height="460" fill="url(#sky)"/>
  <circle cx="640" cy="365" r="105" fill="url(#sun)"/>
  <path d="M0,450 L180,260 L370,380 L560,235 L760,360 L960,220 L1140,340 L1280,260 L1280,460 L0,460 Z" fill="url(#m1)"/>
  <path d="M0,460 L120,340 L310,430 L490,320 L690,425 L890,305 L1080,420 L1280,350 L1280,460 Z" fill="url(#m2)"/>
  <rect y="460" width="1280" height="260" fill="url(#lake)"/>
  <ellipse cx="640" cy="510" rx="135" ry="14" fill="#fde047" opacity="0.85"/>
  <ellipse cx="640" cy="548" rx="95" ry="9" fill="#fb923c" opacity="0.75"/>
  <ellipse cx="640" cy="580" rx="60" ry="6" fill="#f472b6" opacity="0.65"/>
  <path d="M0,530 Q300,565 440,720 L0,720 Z" fill="url(#shore)"/>
  <path d="M1280,520 Q980,565 840,720 L1280,720 Z" fill="url(#shore)"/>
  {''.join(trees)}
  <polygon points="590,625 690,625 674,648 606,648" fill="#0f172a"/>
  <polygon points="638,565 638,620 682,620" fill="#f8fafc"/>
</svg>"""

    # Level 5: Vector Dashboard / Infographic (45 shapes, 2 gradients)
    bars = []
    bar_colors = ["#38bdf8", "#818cf8", "#34d399", "#fbbf24", "#fb7185", "#a78bfa", "#2dd4bf", "#f97316"]
    heights = [180, 290, 220, 350, 270, 390, 310, 420]
    for idx, (hval, col) in enumerate(zip(heights, bar_colors)):
        bx = 120 + idx * 72
        by = 570 - hval
        bars.append(f'<rect x="{bx}" y="{by}" width="46" height="{hval}" rx="8" fill="{col}"/>')
        bars.append(f'<circle cx="{bx + 23}" cy="{by - 24}" r="8" fill="{col}"/>')
    grid = [f'<line x1="100" y1="{y}" x2="700" y2="{y}" stroke="#334155" stroke-width="2"/>' for y in range(170, 580, 80)]
    donut = []
    segs = [(0, 115, "#38bdf8"), (115, 210, "#a855f7"), (210, 285, "#34d399"), (285, 335, "#fbbf24"), (335, 360, "#fb7185")]
    cx, cy, R, r_in = 980, 330, 155, 86
    for a0, a1, col in segs:
        t0, t1 = math.radians(a0 - 90), math.radians(a1 - 90)
        x0, y0 = cx + R * math.cos(t0), cy + R * math.sin(t0)
        x1, y1 = cx + R * math.cos(t1), cy + R * math.sin(t1)
        xi1, yi1 = cx + r_in * math.cos(t1), cy + r_in * math.sin(t1)
        xi0, yi0 = cx + r_in * math.cos(t0), cy + r_in * math.sin(t0)
        large = 1 if (a1 - a0) > 180 else 0
        donut.append(f'<path d="M{x0:.1f},{y0:.1f} A{R},{R} 0 {large},1 {x1:.1f},{y1:.1f} L{xi1:.1f},{yi1:.1f} A{r_in},{r_in} 0 {large},0 {xi0:.1f},{yi0:.1f} Z" fill="{col}"/>')
    legend = []
    for idx, col in enumerate(["#38bdf8", "#a855f7", "#34d399", "#fbbf24", "#fb7185"]):
        lx = 790 + (idx % 3) * 135
        ly = 535 + (idx // 3) * 44
        legend.append(f'<rect x="{lx}" y="{ly}" width="22" height="22" rx="6" fill="{col}"/>')
        legend.append(f'<rect x="{lx + 32}" y="{ly + 5}" width="78" height="12" rx="6" fill="#94a3b8"/>')
    s5 = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <defs>
    <linearGradient id="dbg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0b1120"/>
      <stop offset="100%" stop-color="#1e293b"/>
    </linearGradient>
    <linearGradient id="panel" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#1e293b"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <rect width="1280" height="720" fill="url(#dbg)"/>
  <rect x="64" y="56" width="664" height="608" rx="24" fill="url(#panel)" stroke="#334155" stroke-width="3"/>
  <rect x="760" y="56" width="456" height="608" rx="24" fill="url(#panel)" stroke="#334155" stroke-width="3"/>
  <rect x="104" y="96" width="240" height="22" rx="11" fill="#e2e8f0"/>
  <rect x="800" y="96" width="210" height="22" rx="11" fill="#e2e8f0"/>
  {''.join(grid)}
  {''.join(bars)}
  <polyline points="143,366 215,256 287,326 359,196 431,276 503,156 575,236 647,126" fill="none" stroke="#f8fafc" stroke-width="4"/>
  {''.join(donut)}
  <circle cx="980" cy="330" r="56" fill="#0f172a"/>
  <rect x="945" y="320" width="70" height="20" rx="10" fill="#f8fafc"/>
  {''.join(legend)}
</svg>"""

    # Level 6: Complex Geometric Mandala (141 shapes, 5 gradients)
    petals = []
    cx, cy = 640, 360
    for ring, (n_p, r_in, r_out, w_deg, grad) in enumerate([
        (24, 180, 325, 11, "url(#p1)"),
        (18, 120, 245, 14, "url(#p2)"),
        (12, 65, 165, 18, "url(#p3)"),
    ]):
        for i in range(n_p):
            ang = i * (360.0 / n_p) + ring * 7.5
            a0, a1, a2 = math.radians(ang - w_deg), math.radians(ang), math.radians(ang + w_deg)
            x0, y0 = cx + r_in * math.cos(a0), cy + r_in * math.sin(a0)
            xt, yt = cx + r_out * math.cos(a1), cy + r_out * math.sin(a1)
            x2, y2 = cx + r_in * math.cos(a2), cy + r_in * math.sin(a2)
            petals.append(f'<path d="M{x0:.1f},{y0:.1f} Q{xt:.1f},{yt:.1f} {x2:.1f},{y2:.1f} Z" fill="{grad}" stroke="#0f172a" stroke-width="2"/>')
    dots = []
    for i in range(48):
        a = math.radians(i * 7.5)
        dx, dy = cx + 345 * math.cos(a), cy + 345 * math.sin(a)
        dots.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="{6 if i % 2 == 0 else 3.5}" fill="{"#fde047" if i % 2 == 0 else "#38bdf8"}"/>')
    for i in range(36):
        a = math.radians(i * 10)
        x1, y1 = cx + 380 * math.cos(a), cy + 380 * math.sin(a)
        x2, y2 = cx + 590 * math.cos(a), cy + 590 * math.sin(a)
        dots.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#334155" stroke-width="2"/>')
    s6 = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <defs>
    <radialGradient id="mbg" cx="50%" cy="50%" r="65%">
      <stop offset="0%" stop-color="#312e81"/>
      <stop offset="55%" stop-color="#111827"/>
      <stop offset="100%" stop-color="#020617"/>
    </radialGradient>
    <linearGradient id="p1" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#06b6d4"/>
      <stop offset="100%" stop-color="#3b82f6"/>
    </linearGradient>
    <linearGradient id="p2" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#ec4899"/>
      <stop offset="100%" stop-color="#8b5cf6"/>
    </linearGradient>
    <linearGradient id="p3" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#fef08a"/>
      <stop offset="100%" stop-color="#f97316"/>
    </linearGradient>
    <radialGradient id="center" cx="45%" cy="45%" r="55%">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="60%" stop-color="#facc15"/>
      <stop offset="100%" stop-color="#ea580c"/>
    </radialGradient>
  </defs>
  <rect width="1280" height="720" fill="url(#mbg)"/>
  {''.join(dots)}
  {''.join(petals)}
  <circle cx="640" cy="360" r="64" fill="url(#center)" stroke="#0f172a" stroke-width="4"/>
  <circle cx="640" cy="360" r="22" fill="#0f172a"/>
</svg>"""

    suite = [
        ("01_flat_geo.svg", s1),
        ("02_pure_gradients.svg", s2),
        ("03_ui_icon_bevel.svg", s3),
        ("04_vector_sunset.svg", s4),
        ("05_infographic_ui.svg", s5),
        ("06_complex_mandala.svg", s6),
    ]
    paths = []
    for fname, content in suite:
        p = os.path.join(svg_dir, fname)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        paths.append(p)
    return paths


def make_rasterizer(work_dir: str):
    """Returns a callable `render_svg(svg_path, png_path, w, h)` using resvg, rsvg-convert, or macOS WKWebView."""
    if shutil.which("resvg"):
        return lambda s, o, w, h: subprocess.run(["resvg", "-w", str(w), "-h", str(h), s, o], check=True)
    if shutil.which("rsvg-convert"):
        return lambda s, o, w, h: subprocess.run(["rsvg-convert", "-w", str(w), "-h", str(h), "-o", o, s], check=True)
    if sys.platform == "darwin" and shutil.which("swiftc"):
        src = os.path.join(work_dir, "svg2png.swift")
        bin_path = os.path.join(work_dir, "svg2png")
        with open(src, "w", encoding="utf-8") as f:
            f.write(SWIFT_SVG2PNG)
        subprocess.run(["swiftc", "-O", src, "-o", bin_path], check=True)
        return lambda s, o, w, h: subprocess.run([bin_path, s, o, str(w), str(h)], check=True)
    raise RuntimeError("No SVG rasterizer found (need resvg, rsvg-convert, or macOS swiftc)")


def ffmpeg_ssim_psnr(ref_png: str, test_png: str) -> tuple[float, str]:
    p = subprocess.run(
        ["ffmpeg", "-i", ref_png, "-i", test_png, "-lavfi", "[0:v][1:v]ssim;[0:v][1:v]psnr", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    m_ssim = re.search(r"All:([0-9.]+)", p.stderr)
    m_psnr = re.search(r"average:([0-9.]+|inf)", p.stderr)
    ssim = float(m_ssim.group(1)) * 100.0 if m_ssim else 0.0
    psnr = f"{float(m_psnr.group(1)):.2f}" if (m_psnr and m_psnr.group(1) != "inf") else (m_psnr.group(1) if m_psnr else "?")
    return ssim, psnr


def main():
    ap = argparse.ArgumentParser(description="HyperTrace 6-tier SVG -> PNG -> SVG round-trip benchmark")
    ap.add_argument("--bin", default="./target/release/hypertrace", help="Path to hypertrace binary")
    ap.add_argument("--preset", default="compact", help="HyperTrace preset (default: compact)")
    ap.add_argument("--grid", default="", help="Optional output path for 2x3 split-screen visual comparison JPG")
    ap.add_argument("--extra", nargs="*", default=[], help="Extra CLI flags passed to hypertrace")
    args = ap.parse_args()

    if not os.path.exists(args.bin):
        sys.exit(f"Binary not found at {args.bin}. Run `cargo build --release` first.")

    with tempfile.TemporaryDirectory(prefix="hypertrace_rt_") as work_dir:
        render_svg = make_rasterizer(work_dir)
        svg_paths = build_svg_suite(os.path.join(work_dir, "svgs"))
        out_dir = os.path.join(work_dir, "out")
        os.makedirs(out_dir, exist_ok=True)

        print(f"HyperTrace SVG -> PNG (1280x720) -> SVG Round-Trip Suite (--preset {args.preset})")
        print(f"{'Test SVG':22} | {'GT (sh/g/KB)':16} | {'PNG KB':7} | {'Out (paths/g/KB)':22} | {'Obj×':5} | {'%PNG':6} | {'SSIM':7} | {'PSNR':8} | {'Time':7}")
        print("-" * 124)

        panels = []
        for svg_path in svg_paths:
            name = os.path.basename(svg_path).replace(".svg", "")
            gt_txt = open(svg_path, encoding="utf-8").read()
            gt_shapes = len(re.findall(r"<(rect|circle|ellipse|polygon|polyline|line|path)\b", gt_txt))
            gt_lin = len(re.findall(r"<linearGradient\b", gt_txt))
            gt_rad = len(re.findall(r"<radialGradient\b", gt_txt))
            gt_kb = len(gt_txt) / 1024.0

            gt_png = os.path.join(out_dir, f"{name}_gt.png")
            traced_svg = os.path.join(out_dir, f"{name}_traced.svg")
            traced_png = os.path.join(out_dir, f"{name}_traced.png")

            render_svg(svg_path, gt_png, 1280, 720)
            png_kb = os.path.getsize(gt_png) / 1024.0

            cmd = [args.bin, "--trace", gt_png, traced_svg, "--preset", args.preset] + args.extra
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            m_us = re.search(r"in (\d+) µs", res.stdout)
            ms = int(m_us.group(1)) / 1000.0 if m_us else 0.0

            out_txt = open(traced_svg, encoding="utf-8").read()
            out_paths = len(re.findall(r'[Mm][^Mm"]+', out_txt))
            out_lin = len(re.findall(r"<linearGradient\b", out_txt))
            out_rad = len(re.findall(r"<radialGradient\b", out_txt))
            out_kb = len(out_txt) / 1024.0

            render_svg(traced_svg, traced_png, 1280, 720)
            ssim, psnr = ffmpeg_ssim_psnr(gt_png, traced_png)

            ratio = out_paths / max(gt_shapes, 1)
            pct_png = (out_kb / max(png_kb, 0.01)) * 100.0
            print(f"{name:22} | {gt_shapes:3d}s {gt_lin}L+{gt_rad}R {gt_kb:5.1f}K | {png_kb:6.1f}K | {out_paths:4d}p {out_lin:2d}L+{out_rad}R {out_kb:5.1f}K | {ratio:4.1f}× | {pct_png:5.1f}% | {ssim:6.2f}% | {psnr:>6s}dB | {ms:5.2f}ms")

            if args.grid:
                panel = os.path.join(out_dir, f"{name}_panel.png")
                subprocess.run([
                    "ffmpeg", "-y", "-v", "error", "-i", gt_png, "-i", traced_png,
                    "-filter_complex",
                    "[0:v]scale=640:360,crop=320:360:0:0[l];[1:v]scale=640:360,crop=320:360:320:0[r];[l][r]hstack=inputs=2,drawbox=x=319:y=0:w=2:h=360:color=#38bdf8@0.95:t=fill",
                    panel,
                ], check=True)
                panels.append(panel)

        if args.grid and len(panels) == 6:
            os.makedirs(os.path.dirname(os.path.abspath(args.grid)), exist_ok=True)
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-i", panels[0], "-i", panels[1], "-i", panels[2],
                "-i", panels[3], "-i", panels[4], "-i", panels[5],
                "-filter_complex",
                "[0:v][1:v]hstack=inputs=2[r0];[2:v][3:v]hstack=inputs=2[r1];[4:v][5:v]hstack=inputs=2[r2];[r0][r1][r2]vstack=inputs=3",
                "-q:v", "3", args.grid,
            ], check=True)
            print(f"\nWrote 2x3 split-screen visual comparison grid: {args.grid}")


if __name__ == "__main__":
    main()
