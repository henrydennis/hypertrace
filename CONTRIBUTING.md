# Contributing to HyperTrace

Thank you for your interest in contributing to **HyperTrace**!

## Design Principles

1. **Zero External Rust Dependencies**: HyperTrace compiles in ~3–4 seconds with only `std` (plus native macOS system frameworks on Apple Silicon via `build.rs`). Keep the core dependency-free.
2. **Zero Per-Frame Heap Allocations**: All scratch buffers, visited tables, contour pools, and output buffers live in reusable workspaces (`TracerEngine`, `FusedWorkspace`, `ParallelContourWorkspace`, `CurveScratch`).
3. **Measure Everything**: Performance changes should be verified with `./target/release/hypertrace --bench` (with `RUSTFLAGS="-C target-cpu=native"`).

## Development Setup

```bash
# Run tests
RUSTFLAGS="-C target-cpu=native" cargo test --release

# Build optimized native binary
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Run full benchmark suite (320p -> 4K UHD + Heavy Noise Stress)
./target/release/hypertrace --bench
```

## Welcome Contributions

- **x86_64 AVX2 / AVX-512 SIMD kernels** in `src/fused.rs`, `src/simd.rs`, and `src/contour.rs`
- **Linux V4L2 / PipeWire** & **Windows Media Foundation** native camera backends
- **Cross-platform software/GPU vector rasterizer** for non-macOS `--stream` MPEG-TS output
- **Additional export formats** (DXF / G-code for CNC & pen plotters, Lottie JSON)
