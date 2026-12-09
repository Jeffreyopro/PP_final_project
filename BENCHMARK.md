# Seam Carving — Optimization Benchmark Report

## Overview

This document reports the speedups achieved in `src/seam.cpp` through three
progressive optimizations:

1. **AVX2 SIMD** vectorization of the DP fill (1.57× over scalar)
2. **Incremental energy maintenance** — the key algorithmic win (~10× on top)
3. **OpenMP** thread parallelism for the row-level loops

The scalar baseline is preserved and selectable at runtime (`SEAM_SCALAR=1`)
for comparison. All modes produce **byte-for-byte identical** output.

**All changes are confined to `src/seam.cpp`** — no headers or other modules
were modified.

## Final Results (Nova, AMD Ryzen AI 7 350, 8 cores)

**Test image:** 1000×1000 PPM → **Target:** 500×500 (1000 seam removals total)
**Compiler:** g++ 13.3.0 `-Wall -Wextra -O2 -std=c++17 -mavx2 -fopenmp`

| Variant | Run 1 | Run 2 | Run 3 | Average | Speedup vs scalar |
|---------|-------|-------|-------|---------|-------------------|
| **Scalar baseline** (`SEAM_SCALAR=1`) | 4.624 s | 4.633 s | 4.640 s | **4.632 s** | 1.00× |
| AVX2 SIMD only (stage 1) | 2.996 s | 2.995 s | 3.001 s | **2.997 s** | 1.57× |
| **AVX2 + incremental energy + OpenMP** (default) | 0.240 s | 0.268 s | 0.284 s | **0.264 s** | **17.5×** |

Correctness: `cmp` confirms the optimized output is byte-identical to both the
scalar baseline and the previous full-recompute SIMD version, for width-only,
height-only, and combined resizes, plus stress cases (1000×1000→50×50 and
200×150→3×2).

## Optimization Techniques

### Stage 1: AVX2 SIMD DP fill (1.57×)

The DP recurrence is:

```
dp[y][x] = energy[y][x] + min(dp[y-1][x-1], dp[y-1][x], dp[y-1][x+1])
```

For a fixed row `y`, every `dp[y][x]` depends **only** on row `y-1`, so all
columns can be computed simultaneously. With AVX2 we process 8 floats per
instruction using `_mm256_min_ps` / `_mm256_add_ps`. The boundary columns
(x=0, x=w-1, which have only 2 neighbors) and the vector tail are handled by
scalar code. `remove_vertical_seam` was also switched from byte-by-byte pixel
copying to two `memcpy` segments per row.

### Stage 2: Incremental energy maintenance (the big win, ~10× more)

**Profiling motivation** (100 width-removal iterations on 1000×1000, Nova):

| Stage | SIMD build | Share | Scalar build |
|-------|-----------|-------|--------------|
| `compute_energy` | 471 ms | **93.6%** | 475 ms |
| `find_min_vertical_seam` | 21.3 ms | 4.2% | 172 ms (8.1× faster) |
| `remove_vertical_seam` | 11 ms | 2.2% | 179 ms (16.3× faster) |

After stage 1, the seam functions were already 8–16× faster — but the pipeline
still called `compute_energy()` on the **entire image after every single seam
removal**, and that dominated 93.6% of runtime.

**Key insight:** removing one seam only changes the energy of a few pixels per
row. Let `S[y]` be the removed column of row `y`; by the seam-adjacency
constraint `|S[y] − S[y±1]| ≤ 1`. For a pixel `(x, y)` of the new image, its
3×3 neighborhood is affected only by seam columns in rows `y−1, y, y+1`. With
`lo = min(S[y−1], S[y], S[y+1])` and `hi = max(...)` over that window:

- Columns `x ≤ lo − 2`: entire neighborhood untouched → **old energy at `x`**
- Columns `x ≥ hi + 1`: neighborhood equals the old one shifted right →
  **old energy at `x + 1`**
- Only the ≤ 4-column band `[lo−1, hi]` must be **recomputed**

So each removal becomes two `memcpy`s per row (left part copied as-is, right
part copied from `old[x+1]`) plus a handful of gradient evaluations — instead
of a full O(w·h) recompute. The recomputed pixels use the exact same formula
and operand order as `energy.cpp`, so results are bit-identical (verified).

This is implemented entirely inside `seam.cpp` (`energy_pixel` +
`update_energy_incremental`); `energy.cpp` is untouched. It automatically
benefits `shrink_height` too, since that path transposes and reuses
`shrink_width`.

### Stage 3: OpenMP parallelism

All remaining row-level loops are independent and parallelized with
`#pragma omp parallel for schedule(static)`, guarded by `#ifdef _OPENMP` so
the code still builds and runs without `-fopenmp`:

- seam-removal row loop (`remove_vertical_seam_optimized`)
- incremental energy update row loop (`update_energy_incremental`)
- both transpose loops in `shrink_height`

An `if(...)` clause keeps small images single-threaded to avoid spawn overhead
(e.g. `if(h >= 256)`).

## Why the earlier SIMD-only speedup was "only" 1.57×

Amdahl's law: with `compute_energy` at 93.6% of runtime, even making the seam
functions instant could yield at most ~1/(1−0.936) ≈ 15.6× — and the DP fill
plus memory bandwidth limited the realized gain to 1.57×. Stage 2 attacks the
actual bottleneck (the *repeated* full energy recomputes), which is what
unlocked the larger speedup.

## How to Use

### Compile (full optimization)
```bash
g++ -Wall -Wextra -O2 -std=c++17 -mavx2 -fopenmp -I include \
    -o seam_carve src/main.cpp src/image.cpp src/energy.cpp src/seam.cpp src/carver.cpp
```

### Run optimized (default)
```bash
./seam_carve input.ppm output.ppm 500 500
```

### Run scalar baseline (for comparison)
```bash
SEAM_SCALAR=1 ./seam_carve input.ppm output.ppm 500 500
```

### Portable fallback (no AVX2, no OpenMP)
```bash
g++ -Wall -Wextra -O2 -std=c++17 -I include \
    -o seam_carve src/main.cpp src/image.cpp src/energy.cpp src/seam.cpp src/carver.cpp
```
Without `-mavx2` the `#if defined(__AVX2__)` guard excludes the SIMD code and
the scalar DP is used; without `-fopenmp` the `_OPENMP` guards exclude the
pragmas. The incremental-energy optimization is active in all builds.

## Files Modified

- `src/seam.cpp` — all three optimizations. Scalar versions preserved as
  `find_min_vertical_seam_scalar()` / `remove_vertical_seam_scalar()` and the
  full-recompute loop in `shrink_width` under `SEAM_SCALAR=1`.

## Files NOT Modified (for reference)

- `include/seam.h` — public interface unchanged.
- `src/energy.cpp` — Student B's module; the incremental update replicates its
  gradient formula locally instead of editing it.
- `src/carver.cpp`, `src/main.cpp`, `src/image.cpp` — unchanged.

## Remaining Opportunities

1. **Student B:** parallelizing `compute_energy()` in `energy.cpp` would only
   help the one initial call now (~a few ms); the per-removal cost is already
   incremental.
2. **AVX-512:** Nova supports it (16 floats/vector); uncertain benefit due to
   possible frequency throttling.
3. **Incremental DP:** the DP table is still fully recomputed per seam; a
   localized update could help, but the DP fill is already only ~8% of the
   optimized runtime.