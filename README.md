# ⚡ HYPERTRACE

**Zero-dependency real-time Webcam, MPEG-TS Stream, Video & Batch Image → Vector (SVG) Tracer in Rust + ARM64 NEON SIMD.**

[![CI](https://github.com/henrydennis/hypertrace/actions/workflows/ci.yml/badge.svg)](https://github.com/henrydennis/hypertrace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8.svg)](LICENSE)
[![Dependencies: Zero](https://img.shields.io/badge/Rust%20Dependencies-0-34d399.svg)](Cargo.toml)

![HyperTrace Original vs 91% SSIM Bezier Vector Comparison](docs/showcase.jpg)
*Left: Original HD frame (`960×540`). Right: Pure HyperTrace SVG vector output (`--preset fidelity`: 64 perceptual L2 colors, zero-overshoot Cubic Beziers) — **91.24% full-RGB SSIM** (**93.23% Luma SSIM**, **28.69 dB PSNR**) traced in **3.65 ms** (`274 fps`).*

---

## Highlights

- **Sub-Millisecond Full-Color Vectorization**: Traces `320×180` in **44 µs** (`22,727 fps`), `1280×720` in **134 µs** (`7,463 fps`), `1920×1080` in **261 µs** (`3,831 fps`), and **4K UHD (`3840×2160`) in 770 µs (`1,299 fps`)** on Apple M5 Pro.
- **Ultra-Compact 90%+ SSIM Vectors (`--preset compact`)**: Combines distortion-budgeted run-length CCL rate-distortion blob absorption (`area × luma-weighted ΔRGB²`), spatial local-region `<linearGradient>` merging & promotion, 32×32 snake-ordered contour serialization, integer SVG coordinates (`--compact-coords`), `<g>` attribute hoisting, and automatic SVG `t`/`s` smooth-curve shorthands — achieving **92.8% SSIM in 1,092 paths (`15.7%` of PNG)** or **90.2% SSIM in 791 paths (`9.9%` of PNG — 114× fewer objects!)** on 2K photos, and **97.7% SSIM in 12 paths (`5.3%` of PNG)** on sunsets!
- **Gradient-Aware Object Reduction (`--gradients`, `--preset gradient`)**: Collapses adjacent smooth color bands into multi-stop `<linearGradient>` (2–5 stops) and concentric `<radialGradient>` objects BEFORE contouring via additive sufficient statistics, an `R²`/RMSE accuracy rollback guarantee, and 8-neighbor Gradient-Space Potts Relaxation — running at **433 µs (`2,309 fps`) at 1080p**!
- **Photorealistic 91–97% SSIM Vector Fidelity (`--preset fidelity`)**: Variance-minimizing Median-Cut + 3:4:2 perceptual L2 K-Means (up to **128 colors** via O(1) L1-resident 5-bit LUT), non-destructive isolated-speckle filtering, corner-preserving clamped staircase smoothing, zero-overshoot Catmull-Rom Cubic Beziers, and `eps`-adaptive bevel seam sealing.
- **Zero External Rust Crates**: Pure Rust `std` + hand-tuned ARM64 NEON SIMD (with portable scalar fallback for Linux/x86_64) + native macOS `AVFoundation`, `ImageIO`, and `CoreGraphics` bridges. Compiles from scratch in ~4 seconds.
- **Live GPU-Accelerated Vector Studio & OBS Hub**: Single-producer multi-subscriber server streaming binary vector frames at 60 FPS with credit/ack backpressure, live stream audio (`/audio.mp3`), zero-chrome OBS Browser Source (`/obs`), live H.264 MPEG-TS (`/stream.ts`), SSE (`/events`), and on-demand SVG snapshots (`/frame.svg`).
- **True Video Stream-In → Vector → MPEG-TS / H.264 / RTMP / MP4 Stream-Out**: Pipe any camera, RTSP, HLS, UDP, stdin MPEG-TS, or video file into hardware-accelerated Apple VideoToolbox H.264/HEVC video upscaled to 1080p/4K with infinite vector sharpness.
- **8,000+ Images/Sec Batch Vectorizer**: Worker-per-core directory processor with built-in presets (`sqip`, `logo`, `photo`, `fidelity`, `ink`, `plotter`) and Next.js/Vite-ready JSON manifests with inline `data:image/svg+xml` URIs.

---

## Benchmarks (Apple M5 Pro · ARM64 NEON · 16 Threads)

Reproduce speed on your machine with `RUSTFLAGS="-C target-cpu=native" cargo run --release -- --bench`, and visual fidelity on any photo with `--eval <image.png> --preset fidelity`:

### Speed

| Workload / Mode | Median Latency / Throughput | Engine Peak FPS | Throughput / Output |
|---|---:|---:|---|
| **320 × 180** (10-color Bezier SVG) | **46 µs** | **21,739 fps** | 1.25 Gpx/s · 6.8 KB SVG |
| **640 × 360** (10-color Bezier SVG) | **72 µs** | **13,889 fps** | 3.20 Gpx/s · 11.6 KB SVG |
| **1280 × 720** (HD 720p) | **148 µs** | **6,757 fps** | 6.23 Gpx/s · 20.0 KB SVG |
| **1920 × 1080** (Full HD 1080p) | **250 µs** | **4,000 fps** | 8.29 Gpx/s · 25.4 KB SVG |
| **1920 × 1080 Vector Gradients** (`--gradients`) | **433 µs** | **2,309 fps** | Merged `<linearGradient>` · **15.0 KB (-24%)** |
| **3840 × 2160** (4K UHD) | **742 µs** | **1,348 fps** | **11.18 Gpx/s** · 40.0 KB SVG |
| **640 × 360 Heavy Noise** *(1,657 paths, 10,217 nodes)* | **438 µs** | **2,283 fps** | 88.8 KB SVG |
| **Live MacBook Pro Camera** *(1280×720 → 640×360)* | **366 µs best / 589 µs med** | **2,732 fps** | 607 paths · 35.8 KB SVG |
| **MPEG-TS In → 1080p Vector MPEG-TS Out** | **94.4 fps end-to-end** | **H.264 VideoToolbox** | `1920×1080` `video/mp2t` |
| **Stdin → Stdout MPEG-TS Pipe** (`--stream - -`) | **152.1 fps end-to-end** | **H.264 VideoToolbox** | `960×540` `video/mp2t` |
| **Batch Directory** (`--batch --preset sqip`) | **8,182 images/sec** | — | 200 imgs in `24 ms` + JSON manifest |

### Visual Fidelity, Object Reduction & Compact Size (`--preset compact` / `--gradients`)

| Test Scene *(Original Lossless PNG)* | Solid Fill Baseline (`K=64`) | **Compact Mode (`--preset compact`)** | Object Reduction · % of PNG · SSIM |
|---|---|---|---|
| **960×540 Sunset** *(73.5 KB PNG)* | `108 paths` · `103.4 KB` (`141%`) · `94.90%` | **`12 paths` · `3.9 KB` (`5.3%` PNG / `2.6%` SVGZ)** | **9.0× fewer objects** · **26.5× smaller** · **97.70% SSIM** |
| **2000×1144 2K Pizza** *(1,135 KB PNG)* | `90,393 paths` · `~4,200 KB` (`370%`) · `96.8%` | **`1,092 paths` · `178.0 KB` (`15.7%` PNG)** | **82.8× fewer objects** · **< 16% PNG** · **92.77% SSIM** |
| **2000×1144 2K Pizza** *(90% floor tune)* | `90,393 paths` · `~4,200 KB` (`370%`) · `96.8%` | **`791 paths` · `112.5 KB` (`9.9%` PNG / `4.0%` SVGZ)** | **114.3× fewer objects** · **< 10% PNG** · **90.23% SSIM** |
| **960×540 HD Beach** *(557 KB PNG, fine text)* | `63,811 paths` · `1,914 KB` (`343%`) · `93.37%` | **`16,011 paths` · `388.6 KB` (`69.7%` PNG / `22%` SVGZ)** *(strict 90%)* | **4.0× fewer objects** · **4.9× smaller** · **90.35% SSIM** |
| **960×540 HD Beach** *(default `--preset compact`)* | `63,811 paths` · `1,914 KB` (`343%`) · `93.37%` | **`9,669 paths` · `238.7 KB` (`42.8%` PNG / `14.7%` SVGZ)** | **6.6× fewer objects** · **8.0× smaller** · **87.30% SSIM** |

### Built-In 8-Category Example Suite ([`examples/`](examples/))

![HyperTrace 8-Category Split-Screen Showcase (Left: Original | Right: Compact Vector)](docs/examples_showcase.jpg)
*Split-screen comparison across all 8 bundled `1280×720` images in [`examples/`](examples/) (**Left**: Original · **Right**: Pure HyperTrace `--preset compact` SVG).*

Reproduce on your machine in one command: `./target/release/hypertrace --batch examples/ out_svgs/ --preset compact`

| Example Image (`1280×720`) | Category | `--preset compact` (`paths` · `SVG KB` · `% of PNG`) | SSIM / PSNR | Trace Time |
|---|---|---|---:|---:|
| [`01_logo_emblem.jpg`](examples/01_logo_emblem.jpg) | Geometric Logo | **`94 paths`** · **`14.0 KB`** (`9.7%` PNG · **78× fewer** vs fidelity) | **98.70%** / 32.4 dB | **3.0 ms** |
| [`02_glass_ui_icon.jpg`](examples/02_glass_ui_icon.jpg) | Glossy 3D UI Icon | **`192 paths`** · **`48.2 KB`** (`19.1%` PNG · **19.1× fewer**) | **94.90%** / 33.3 dB | **6.9 ms** |
| [`03_poster_canyon.jpg`](examples/03_poster_canyon.jpg) | Poster Illustration | **`701 paths`** · **`64.6 KB`** (`8.8%` PNG · **33.0× fewer**) | **92.56%** / 28.5 dB | **6.4 ms** |
| [`04_anime_viaduct.jpg`](examples/04_anime_viaduct.jpg) | Cel Anime Scene | **`24,231 paths`** · **`473.9 KB`** (`39.1%` PNG · 5.4× smaller) | **80.88%** *(89.7% fidelity)* | **13.4 ms** |
| [`05_product_camera.jpg`](examples/05_product_camera.jpg) | Studio Product Photo | **`2,256 paths`** · **`119.7 KB`** (`27.6%` PNG · **14.0× fewer**) | **91.98%** / 28.9 dB | **9.2 ms** |
| [`06_portrait_studio.jpg`](examples/06_portrait_studio.jpg) | Editorial Portrait | **`1,577 paths`** · **`159.6 KB`** (`22.8%` PNG · **14.0× fewer**) | **89.60%** / 30.4 dB | **9.3 ms** |
| [`07_architecture_museum.jpg`](examples/07_architecture_museum.jpg) | Modern Architecture | **`3,371 paths`** · **`154.0 KB`** (`22.9%` PNG · **7.1× fewer**) | **89.25%** / 27.1 dB | **8.4 ms** |
| [`08_landscape_alpine.jpg`](examples/08_landscape_alpine.jpg) | Alpine Landscape | **`21,137 paths`** · **`562.1 KB`** (`49.6%` PNG · 5.6× smaller) | **84.45%** *(87.5% fidelity)* | **14.4 ms** |

### Ground-Truth SVG → PNG → HyperTrace SVG Round-Trip Suite ([`scripts/roundtrip_bench.py`](scripts/roundtrip_bench.py))

![HyperTrace 6-Tier SVG Round-Trip Showcase (Left: Ground-Truth SVG | Right: Round-Trip Vector)](docs/roundtrip_showcase.jpg)
*6-tier complexity round-trip test (**Left**: Ground-Truth SVG rasterized at `1280×720` · **Right**: Traced back to SVG with `--preset compact` and re-rasterized via the same renderer).*

Reproduce with: `python3 scripts/roundtrip_bench.py --grid docs/roundtrip_showcase.jpg`

| Complexity Tier | Ground Truth (`shapes · grads · KB`) | PNG KB | HyperTrace Output (`paths · grads · KB`) | Obj Ratio | % PNG | SSIM / PSNR | Trace Time |
|---|---|---:|---|---:|---:|---:|---:|
| **L1 — Flat Geometric** | `7s · 0L+0R · 0.5 KB` | `39.4 KB` | **`8p · 0L+0R · 1.4 KB`** | **`1.1×`** | **3.5%** | **99.02%** / 32.9 dB | **2.6 ms** |
| **L2 — Pure Gradients** | `3s · 2L+1R · 0.9 KB` | `758.8 KB` | **`7p · 2L+1R · 3.4 KB`** | **`2.3×`** | **0.4%** | **98.59%** / 36.2 dB | **3.1 ms** |
| **L3 — UI Icon + Bevel** | `10s · 2L+2R · 1.7 KB` | `756.5 KB` | **`40p · 4L+3R · 11.2 KB`** | **`4.0×`** | **1.5%** | **96.90%** / 35.2 dB | **4.5 ms** |
| **L4 — Sunset Poster** | `18s · 5L+1R · 2.7 KB` | `284.7 KB` | **`61p · 17L+2R · 10.6 KB`** | **`3.4×`** | **3.7%** | **96.76%** / 33.2 dB | **3.3 ms** |
| **L5 — Dashboard UI** | `45s · 2L+0R · 3.7 KB` | `345.8 KB` | **`120p · 3L+0R · 10.6 KB`** | **`2.7×`** | **3.1%** | **95.81%** / 28.8 dB | **5.2 ms** |
| **L6 — Complex Mandala** | `141s · 3L+2R · 12.1 KB` | `980.0 KB` | **`371p · 20L+3R · 39.7 KB`** | **`2.6×`** | **4.1%** | **94.50%** / 29.9 dB | **6.3 ms** |

---

## Architecture

```mermaid
flowchart LR
    A["Input<br/>AVFoundation 1080p / HLS / RTSP / File"] --> B["Direct-Sample Palette<br/>384px k-means++ + EMA (~2 µs)"]
    A --> C["Mega-Fused Planar NEON L1 Strip Engine<br/>Decode + 2x Box + Mirror + 3x3 Blur +<br/>32px Dual-Chain Quantize + Despeckle + Seeds"]
    B --> C
    C --> D["Parallel Per-Color LPT Workers<br/>Zero-Mul Crack Follower + Border-Pinned Smooth +<br/>Zero-Sqrt RDP + Corner-Aware Bezier (Q/C/L)"]
    D --> E["Zero-Alloc Fixed-Point SVG<br/>(/frame.svg, /events, --batch)"]
    D --> F["Binary Vector Opcodes (0x04)<br/>60fps GPU Canvas Studio & OBS"]
    D --> G["CoreGraphics Vector Rasterizer<br/>-> VideoToolbox H.264/HEVC MPEG-TS"]
```

Key algorithmic optimizations:
1. **Mega-Fused Planar L1 Ring Buffers** ([`src/fused.rs`](src/fused.rs)): Keeps ~24 KB/thread of planar `R/G/B` and label rows hot in L1d cache, collapsing 5 full-frame passes into 1 dynamic strip-stolen pass across heterogeneous P+E cores.
2. **Zero-LUT 32-Pixel Dual-Chain NEON Quantizer**: Preloads centroid broadcast registers once per worker and interleaves two 16-pixel `vabdq_u8 + vhaddq_u8 + vcltq_u8 + vminq_u8 + vbslq_u8` chains to saturate 4-wide NEON pipes.
3. **Zero-`memset` Generation-Stamped Topological Contour Extraction** ([`src/contour.rs`](src/contour.rs)): Single-byte `AtomicU8` visited table cleared only once every 254 frames; tracks only vertical-UP crack edges so outer loops and exact holes (`fill-rule="evenodd"`) are extracted once with zero hierarchy tree and zero multiplications per step.
4. **Border-Pinned Seam-Free Curve Fitting** ([`src/curve.rs`](src/curve.rs), [`src/svg.rs`](src/svg.rs)): Reversal-invariant `[0.25, 0.5, 0.25]` staircase elimination, zero-`sqrt` corner detection, outer-frame edge pinning, dominant-color hysteresis, and raw-pointer 2-digit decimal LUT half-pixel SVG emission.

---

## Installation

Requires Rust 1.75+ (and `ffmpeg` in `PATH` for `--stream`, `--video`, `--input`, `/stream.ts`, and `/audio.mp3`).

```bash
git clone https://github.com/henrydennis/hypertrace.git
cd hypertrace
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

---

## Quick Start

### 1. Live Webcam Vector Studio & OBS Hub
```bash
# Launch live webcam studio (auto-opens http://127.0.0.1:8765)
./target/release/hypertrace

# Or pull any live public HLS/RTSP/UDP webcam or MP4 directly into Studio (with live audio!)
./target/release/hypertrace \
  --input "https://5ed325193d4e1.streamlock.net:444/LiveTV/KTVHD/playlist.m3u8" \
  --width 960 --colors 14

# Built-in 60fps demo scene (no camera required)
./target/release/hypertrace --demo
```

**Live Endpoints** (all fed from one shared zero-copy producer):
- `http://127.0.0.1:8765/` — Interactive Studio UI (60fps GPU Canvas, 20× zoom/pan, presets, live audio toggle, `.svg` & `.webm` export)
- `http://127.0.0.1:8765/obs` — Zero-chrome OBS / VJ Browser Source (append `?bg=transparent` for transparent overlays)
- `http://127.0.0.1:8765/stream.ts` — Live Hardware-Encoded **MPEG-TS H.264** (`video/mp2t`) stream for VLC, `ffplay`, or OBS Media Source (`?w=1920&h=1080&fps=30&bitrate=8M`)
- `http://127.0.0.1:8765/frame.svg` — Latest live traced SVG snapshot (`image/svg+xml`)
- `http://127.0.0.1:8765/events` — Server-Sent Events (`text/event-stream`) live SVG feed
- `http://127.0.0.1:8765/audio.mp3` — Live audio passthrough for `--input` streams

### 2. Video Stream-In → Vector → MPEG-TS / RTMP / MP4 Stream-Out (`--stream`)
```bash
# Live Webcam -> UDP MPEG-TS stream (open udp://@:1234 in VLC or OBS)
./target/release/hypertrace --stream camera "udp://127.0.0.1:1234?pkt_size=1316" --out-width 1280 --style cyber

# Any HLS / RTSP / MP4 / TS stream -> Vector-upscaled 1080p MPEG-TS or MP4
./target/release/hypertrace --stream input.ts out_1080p.ts --width 640 --out-width 1920 --fps 30
./target/release/hypertrace --stream input.mp4 rotoscoped_1080p.mp4 --width 960 --out-width 1920 --style pop

# Unix Stdin -> Stdout MPEG-TS pipeline
cat input.ts | ./target/release/hypertrace --stream - - --width 640 --out-width 1280 | ffplay -

# Live RTMP broadcast (Twitch / YouTube / Nginx-RTMP)
./target/release/hypertrace --stream camera rtmp://live.example.com/app/stream_key --out-width 1920 --bitrate 6M
```

### 3. High-Speed Batch Image & Video Pipelines (`--batch`, `--video`, `--trace`)
```bash
# Batch vectorize a folder into tiny SQIP placeholders + manifest.json (with data:image/svg+xml URIs)
./target/release/hypertrace --batch ./photos ./out_svgs --preset sqip --manifest ./manifest.json

# Built-in presets: sqip | logo | photo | fidelity | gradient | compact | ink | plotter
./target/release/hypertrace --batch ./icons ./svg_icons --preset logo
./target/release/hypertrace --batch ./photos ./compact_svgs --preset compact
./target/release/hypertrace --batch ./photos ./fidelity_svgs --preset fidelity
./target/release/hypertrace --batch ./photos ./grad_svgs --preset gradient
./target/release/hypertrace --batch ./sketches ./plotter_svgs --preset plotter

# Convert video to standalone interactive HTML5 Vector Video, zero-JS CSS-animated .svg, or .svg sequence
./target/release/hypertrace --video clip.mp4 player.html --width 640 --fps 24
./target/release/hypertrace --video clip.mp4 loop.svg --width 480 --fps 15 --max-frames 60
./target/release/hypertrace --video clip.mp4 ./svg_frames/ --width 640 --fps 24

# Trace a single image (PNG, JPEG, HEIC, WebP, TIFF, PPM) with true SVG <linearGradient>s
./target/release/hypertrace --trace photo.jpg output.svg --preset gradient
./target/release/hypertrace --trace photo.jpg ultra.svg --preset fidelity --gradients

# Measure exact SSIM (%) and PSNR (dB) on any image
./target/release/hypertrace --eval photo.jpg --preset fidelity

# Run official benchmark (320p -> 4K UHD + Heavy Noise Stress)
./target/release/hypertrace --bench
```

---

## License

MIT © [Henry Dennis](LICENSE)
