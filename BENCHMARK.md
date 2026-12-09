# Seam Carving — Optimization Benchmark Report

## Overview

This document reports the speedups achieved in `src/seam.cpp` through a series
of progressive optimizations:

1. **AVX2 SIMD** vectorization of the DP fill (1.57× over scalar)
2. **Incremental energy maintenance** — the key algorithmic win (~10× on top)
3. **OpenMP** thread parallelism for the row-level loops
4. **Buffer reuse** — eliminate per-iteration allocate + zero-fill of buffers
   that are fully overwritten (~1.9× on top)
5. **DP restructure** — write rows directly into one persistent table, no
   intermediate row copies (~1.4× on top)
6. **Incremental DP** — after each seam removal only a growing band of each DP
   row changes; the rest is a one-column shift (~1.25× on top)

AVX-512 was also implemented and measured: it is **neutral** on this machine
(see below) and is folded into the same unified code path.

The scalar baseline is preserved and selectable at runtime (`SEAM_SCALAR=1`)
for comparison. All modes produce **byte-for-byte identical** output.

**All changes are confined to `src/seam.cpp`** — no headers or other modules
were modified.

## Final Results (Nova, AMD Ryzen AI 7 350, 8 cores)

**Test image:** 1000×1000 PPM → **Target:** 500×500 (1000 seam removals total)
**Compiler:** g++ 13.3.0 `-Wall -Wextra -O2 -std=c++17 -mavx2 -fopenmp`

Progression (wall time, program-reported / measured where noted):

| Variant | Time | Speedup vs scalar |
|---------|------|-------------------|
| **Scalar baseline** (`SEAM_SCALAR=1`) | **4.632 s** | 1.00× |
| AVX2 SIMD only (stage 1) | 2.997 s | 1.57× |
| + incremental energy + OpenMP (stage 3, commit `ddfe76d`) | 0.264 s | 17.5× |
| + buffer reuse (stage 4) | ~0.136 s | ~34× |
| + DP restructure (stage 5) | ~0.099 s (med) | ~47× |
| **+ incremental DP (stage 6, final)** | **~0.093 s (med)** | **~50×** |

Stages 5–6 measured with an interleaved 3-way benchmark on Nova (15 runs per
variant, alternating binaries to cancel machine drift; wall ms per run):

| Build | Median | Average | Min | Max |
|-------|--------|---------|-----|-----|
| Pre-incremental (stage 5) | 116 / 124 | 121.8 / 132.5 | 107 | 168 / 173 |
| **Final AVX2 build** | **91 / 95** | **95.1 / 100.5** | 81 / 83 | 121 / 128 |
| Final AVX-512 build | 91 / 92 | 100.2 / 100.3 | 81 / 84 | 148 / 143 |

Two independent 15-run sessions shown (separated by `/`): the ~20–25% gain of
the incremental-DP build over the pre-incremental build reproduces in both.

Correctness: `cmp`/SHA-256 confirms the optimized output is byte-identical to
both the scalar baseline and the previous full-recompute SIMD version, for
width-only, height-only, and combined resizes, plus stress cases (1000×1000→
50×50 and 200×150→3×2). The final build was verified on **15 cases × 4 modes**
(AVX-512, AVX2, plain, scalar) on Nova — all byte-identical, including 1×1
targets, 1-pixel dimensions, constant-energy and gradient images, and
non-square crops (800×1000).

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
`update_energy_into`); `energy.cpp` is untouched. It automatically
benefits `shrink_height` too, since that path transposes and reuses
`shrink_width`.

### Stage 3: OpenMP parallelism

All remaining row-level loops are independent and parallelized with
`#pragma omp parallel for schedule(static)`, guarded by `#ifdef _OPENMP` so
the code still builds and runs without `-fopenmp`:

- seam-removal row loop (`remove_vertical_seam_optimized`)
- incremental energy update row loop (`update_energy_into`)
- both transpose loops in `shrink_height`

An `if(...)` clause keeps small images single-threaded to avoid spawn overhead
(e.g. `if(h >= 256)`).

Thread scaling measured on Nova (`seam_carve256`, 1000×1000→500×500, 5 runs
each, avg/best wall ms): 1 thread = 169/167, 2 threads = 125/124, 4 threads =
99/98, 8 threads = 100/94. OpenMP pulls real weight up to ~4 cores; the
default thread count is fine.

### Stage 4: Buffer reuse (~1.9×)

**Profiling motivation:** with the energy map already incremental, a fresh
profile showed `shrink_width` still spent ~36% of its time on
allocate + zero-fill of buffers that the next step fully overwrites anyway
(the DP table and the per-iteration image/energy copies).

Fixes, all inside `seam.cpp`:

- The DP table becomes a `thread_local`, grow-only persistent buffer. Every
  entry is overwritten each call, so the zero-fill of a fresh `std::vector`
  (~h·w floats per call × 500 calls) was pure waste. Only grow when a larger
  table is needed; stale tail bytes are never read.
- Image and energy-map buffers are ping-ponged between iterations with
  `std::swap`: `remove_vertical_seam_into()` writes into a reusable buffer,
  and `prepare_energy_buffer()` + `update_energy_into()` produce the updated
  energy map into the alternate buffer. No per-iteration heap traffic.
- `save_ppm` writes exactly `width*height*3` bytes, so oversized reused
  buffers are safe.

### Stage 5: DP restructure — direct-write rows (~1.4×)

The old DP fill computed each row into a temporary `dp_curr` and then
`memcpy`'d it into the table (needed when rows were ping-ponged). With the
persistent table, row `y` can be written **directly** into `dp_all` and read
row `y−1` in place — the rows never overlap, so no intermediate buffer and no
per-row copy remain. This also let the AVX2 and AVX-512 fills share one
row-fill routine, `dp_fill_row_range()`, with the ISA chosen at compile time
inside it (AVX-512 > AVX2 > scalar); the standalone duplicated AVX-512
function was deleted in favor of a single unified dispatch.

Measured effect on the AVX2 build: wall ~136 ms → ~99 ms; per-call DP fill at
1000×1000 dropped from ~0.181 ms to ~0.103 ms.

**AVX-512 verdict:** on this Zen 5 machine (Ryzen AI 7 350) 512-bit ops are
double-pumped, and this DP is bandwidth-bound, so AVX-512 measured **neutral**
(interleaved 15 runs: AVX-512 med = 100 ms vs AVX2 med = 98 ms). It is kept in
the unified path because it costs nothing and helps on machines with native
512-bit datapaths.

### Stage 6: Incremental DP — localized band updates (~1.25×)

After the DP restructure, the full O(w·h) DP recompute was again the dominant
cost (~55% of `shrink_width`). But removing one seam column only changes a
*narrow, growing band* of each DP row:

- Let `S[y]` be the removed seam column. For row `y`, the seam columns in the
  3-row window give `lo[y] = min(S[y−1..y+1])`, `hi[y] = max(S[y−1..y+1])`.
- Define growing bounds `K[0] = lo[0] − 1`, `K[y] = min(lo[y] − 1, K[y−1] − 1)`
  and `U[0] = hi[0] + 1`, `U[y] = max(hi[y] + 1, U[y−1] + 1)`.
- Then for every row `y`:
  - columns `x < K[y]`: unchanged (their future neighborhoods can't reach the
    seam) — **clean prefix, left in place for free**;
  - columns `x ≥ U[y]`: equal to the old values shifted one column left —
    **one `memmove` per row**;
  - the band `[max(0,K[y]), min(w′−1, U[y]−1)]` is recomputed with the exact
    same recurrence and operand order as the full fill (`dp_fill_row_range`),
    reading the already-updated row `y−1`, so results are bit-identical;
  - row 0 is special-cased: `dp[0][x] = energy[0][x]`, so its band is just a
    copy of the new energies.

The table keeps a **fixed stride = original width**, so the clean prefix never
moves and the suffix `memmove` stays a single contiguous copy per row.
`shrink_width` now fills the table once (`dp_fill_full`) and then maintains it
incrementally (`dp_incremental_update`) for all 500 iterations.

Measured effect (same-session interleaved benchmark above): median wall
116–124 ms → 91–95 ms, i.e. **~20–25% faster**; ~50× total over the scalar
baseline. Edge cases (h = 1, target width 1, constant-energy images where the
band degenerates) were verified bit-identical against the scalar baseline.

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
# add -mavx512f for the AVX-512 path (auto-selected when supported)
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
Without `-mavx2` the `SEAM_HAVE_AVX2` / `SEAM_HAVE_AVX512` macros stay unset,
the SIMD row-fill is excluded, and the scalar DP is used; without `-fopenmp`
the `_OPENMP` guards exclude the pragmas. The algorithmic optimizations
(incremental energy, buffer reuse, incremental DP) are active in all builds.

## Files Modified

- `src/seam.cpp` — all optimizations. Scalar versions preserved as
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
2. **AVX-512:** resolved — measured neutral on this Zen 5 machine (512-bit ops
   are double-pumped and the DP is bandwidth-bound); it is kept in the unified
   compile-time-selected path at no cost.
3. **Incremental DP:** done (stage 6) — the DP table is now maintained
   incrementally with per-row band updates + a one-column shift.
4. Further gains would require attacking the remaining per-row `memmove` /
   band-recompute cost itself (e.g. batched or lazy seam updates), or
   offloading the one-time initial `compute_energy` to Student B's module.

## Note on the official CMake build

`CMakeLists.txt` compiles with `-Wall -Wextra -O2 -std=c++17` only — no
`-mavx2` and no `-fopenmp`. The official build therefore uses the scalar SIMD
path and is single-threaded, but still benefits from the algorithmic
optimizations (incremental energy, buffer reuse, incremental DP), which are
all active regardless of ISA/OMP flags. The flags above (`-mavx2 -fopenmp`,
optionally `-mavx512f`) unlock the SIMD and thread parallelism.