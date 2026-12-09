#include "seam.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

// Optional thread parallelism (enabled when compiled with -fopenmp).
#ifdef _OPENMP
#include <omp.h>
#endif

// AVX2 intrinsics for SIMD vectorization (8 floats per vector)
#if defined(__AVX2__)
#include <immintrin.h>
#define SEAM_HAVE_AVX2 1
#endif

// AVX-512 intrinsics (16 floats per vector). Compiling with -mavx512f also
// defines __AVX2__, so the include above already covers this.
#if defined(__AVX512F__)
#define SEAM_HAVE_AVX512 1
#endif

// ============================================================
// Runtime mode selection.
// Set environment variable SEAM_SCALAR=1 to force scalar mode.
// Default: use SIMD/optimized version.
// This allows benchmarking both versions without recompilation.
// ============================================================
static bool g_use_scalar = false;
static bool g_mode_initialized = false;

static void ensure_mode_initialized() {
    if (!g_mode_initialized) {
        const char* env = std::getenv("SEAM_SCALAR");
        g_use_scalar = (env != nullptr && env[0] == '1');
        g_mode_initialized = true;
    }
}

// ============================================================
// SCALAR version of find_min_vertical_seam (original baseline)
// ============================================================
static VerticalSeam find_min_vertical_seam_scalar(const EnergyMap& energy) {
    int w = energy.width;
    int h = energy.height;
    VerticalSeam seam;

    if (w <= 0 || h <= 0) return seam;

    // dp[y][x] = minimal cumulative energy of a seam ending at (x, y).
    std::vector<std::vector<float>> dp(h, std::vector<float>(w, 0.0f));

    // Initialize first row.
    for (int x = 0; x < w; ++x) {
        dp[0][x] = energy.at(x, 0);
    }

    // Fill DP table.
    for (int y = 1; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float best = dp[y - 1][x];
            if (x > 0 && dp[y - 1][x - 1] < best) best = dp[y - 1][x - 1];
            if (x + 1 < w && dp[y - 1][x + 1] < best) best = dp[y - 1][x + 1];
            dp[y][x] = energy.at(x, y) + best;
        }
    }

    // Find the column with minimal energy in the last row.
    int bx = 0;
    float best = dp[h - 1][0];
    for (int x = 1; x < w; ++x) {
        if (dp[h - 1][x] < best) {
            best = dp[h - 1][x];
            bx = x;
        }
    }

    // Backtrack from bottom to top.
    seam.resize(h);
    seam[h - 1] = bx;
    for (int y = h - 1; y > 0; --y) {
        int cx = seam[y];
        int nx = cx;
        float best = dp[y - 1][cx];
        if (cx > 0 && dp[y - 1][cx - 1] < best) {
            best = dp[y - 1][cx - 1];
            nx = cx - 1;
        }
        if (cx + 1 < w && dp[y - 1][cx + 1] < best) {
            best = dp[y - 1][cx + 1];
            nx = cx + 1;
        }
        seam[y - 1] = nx;
    }

    return seam;
}

// ============================================================
// DP row fill (shared by the full compute and the incremental update).
//
// Fills row[a..b] (inclusive, 0 <= a <= b < w) of a DP row:
//   row[x] = energy[x] + min(prev[x-1], prev[x], prev[x+1])
// The boundary cells x=0 and x=w-1 have only two neighbors.
// The interior [max(a,1), min(b,w-2)] is vectorized with the best
// available ISA (AVX-512 > AVX2 > scalar); boundaries and the tail are
// scalar. dp[y][x] depends only on row y-1, so all x values in a row
// can be computed in parallel.
// ============================================================
static void dp_fill_row_range(float* row, const float* prev_row,
                              const float* energy_row, int w, int a, int b) {
    if (a > b) return;

    // Left boundary (x=0): only two neighbors (x and x+1).
    if (a == 0) {
        float best = prev_row[0];
        if (w > 1 && prev_row[1] < best) best = prev_row[1];
        row[0] = energy_row[0] + best;
        if (b == 0) return;
    }

    // Vectorized interior: x in [max(a,1), min(b, w-2)].
    int x = a > 0 ? a : 1;
    const int m_hi = b < w - 1 ? b : w - 2;
#if defined(SEAM_HAVE_AVX512)
    for (; x + 15 <= m_hi; x += 16) {
        __m512 prev_left  = _mm512_loadu_ps(prev_row + x - 1);
        __m512 prev_mid   = _mm512_loadu_ps(prev_row + x);
        __m512 prev_right = _mm512_loadu_ps(prev_row + x + 1);

        __m512 min_lr = _mm512_min_ps(prev_left, prev_mid);
        __m512 min_best = _mm512_min_ps(min_lr, prev_right);

        __m512 energy_val = _mm512_loadu_ps(energy_row + x);
        _mm512_storeu_ps(row + x, _mm512_add_ps(energy_val, min_best));
    }
#elif defined(SEAM_HAVE_AVX2)
    for (; x + 7 <= m_hi; x += 8) {
        // Load 8 consecutive values from previous row at offsets -1, 0, +1
        __m256 prev_left  = _mm256_loadu_ps(prev_row + x - 1);
        __m256 prev_mid   = _mm256_loadu_ps(prev_row + x);
        __m256 prev_right = _mm256_loadu_ps(prev_row + x + 1);

        // Element-wise minimum of the three neighbors
        __m256 min_lr = _mm256_min_ps(prev_left, prev_mid);
        __m256 min_best = _mm256_min_ps(min_lr, prev_right);

        // Add energy values
        __m256 energy_val = _mm256_loadu_ps(energy_row + x);
        __m256 result = _mm256_add_ps(energy_val, min_best);

        _mm256_storeu_ps(row + x, result);
    }
#endif

    // Handle remaining elements (tail) with scalar code.
    for (; x <= m_hi; ++x) {
        float best = prev_row[x];
        if (prev_row[x - 1] < best) best = prev_row[x - 1];
        if (prev_row[x + 1] < best) best = prev_row[x + 1];
        row[x] = energy_row[x] + best;
    }

    // Right boundary (x=w-1): only two neighbors (x-1 and x).
    if (b == w - 1 && w > 1) {
        float best = prev_row[w - 1];
        if (prev_row[w - 2] < best) best = prev_row[w - 2];
        row[w - 1] = energy_row[w - 1] + best;
    }
}

// ============================================================
// Full DP table fill (shared by the public find_min_vertical_seam
// and shrink_width's first iteration).
//
// Fills dp[y][x] for all y in [0, h), x in [0, w) with row stride
// `stride` (>= w):
//   dp[0][x] = energy[0][x]
//   dp[y][x] = energy[y][x] + min(dp[y-1][x-1..x+1])
// using dp_fill_row_range for the recurrence rows.
// ============================================================
static void dp_fill_full(std::vector<float>& dp, int stride,
                         const float* energy_data, int energy_stride,
                         int w, int h) {
    if (w <= 0 || h <= 0) return;

    // Row 0 is just a copy of the first energy row.
    float* row0 = &dp[0];
    for (int x = 0; x < w; ++x) row0[x] = energy_data[x];

    for (int y = 1; y < h; ++y) {
        const float* prev_row = &dp[static_cast<size_t>(y - 1) * stride];
        const float* energy_row =
            energy_data + static_cast<size_t>(y) * energy_stride;
        float* curr_row = &dp[static_cast<size_t>(y) * stride];
        dp_fill_row_range(curr_row, prev_row, energy_row, w, 0, w - 1);
    }
}

// ============================================================
// Seam extraction from a filled DP table: pick the minimal column
// of the last row, then backtrack to the top. `stride` is the number
// of floats per row in `dp`; only the first `w` entries of each row
// are valid.
// ============================================================
static VerticalSeam dp_find_seam(const std::vector<float>& dp, int stride,
                                 int w, int h) {
    VerticalSeam seam;
    if (w <= 0 || h <= 0) return seam;

    // Find the column with minimal energy in the last row.
    const float* last_row = &dp[static_cast<size_t>(h - 1) * stride];
    int bx = 0;
    float best = last_row[0];
    for (int x = 1; x < w; ++x) {
        if (last_row[x] < best) {
            best = last_row[x];
            bx = x;
        }
    }

    // Backtrack from bottom to top (inherently sequential).
    seam.resize(h);
    seam[h - 1] = bx;
    for (int y = h - 1; y > 0; --y) {
        int cx = seam[y];
        int nx = cx;
        const float* row_above = &dp[static_cast<size_t>(y - 1) * stride];
        float best = row_above[cx];
        if (cx > 0 && row_above[cx - 1] < best) {
            best = row_above[cx - 1];
            nx = cx - 1;
        }
        if (cx + 1 < w && row_above[cx + 1] < best) {
            best = row_above[cx + 1];
            nx = cx + 1;
        }
        seam[y - 1] = nx;
    }

    return seam;
}

// ============================================================
// Optimized find_min_vertical_seam: fills a persistent DP table
// (flat array, best available ISA) and extracts the seam. The
// incremental variant used by shrink_width reuses the same
// dp_fill_row_range / dp_find_seam building blocks.
// ============================================================
#if defined(SEAM_HAVE_AVX512) || defined(SEAM_HAVE_AVX2)
static VerticalSeam find_min_vertical_seam_full(const EnergyMap& energy) {
    int w = energy.width;
    int h = energy.height;
    VerticalSeam seam;

    if (w <= 0 || h <= 0) return seam;

    // Use flat arrays for better cache locality and direct SIMD access.
    // dp_all stores all rows for backtracking. Reuse a persistent buffer
    // across calls: every row of dp_all is fully overwritten each call, so
    // the zero-fill of a fresh allocation (~h*w floats) would be wasted work.
    // Only grow when a larger table is needed; stale tail bytes are never read.
    thread_local std::vector<float> dp_all;
    const std::size_t dp_all_need = static_cast<std::size_t>(h) * w;
    if (dp_all.size() < dp_all_need) dp_all.resize(dp_all_need);

    dp_fill_full(dp_all, w, energy.data.data(), w, w, h);

    return dp_find_seam(dp_all, w, w, h);
}
#endif  // SEAM_HAVE_AVX512 || SEAM_HAVE_AVX2

// ============================================================
// Public interface: dispatches to scalar or SIMD version
// based on SEAM_SCALAR environment variable.
// Priority: AVX-512 > AVX2 > scalar (selected at compile time
// inside dp_fill_row_range).
// ============================================================
VerticalSeam find_min_vertical_seam(const EnergyMap& energy) {
    ensure_mode_initialized();
#if defined(SEAM_HAVE_AVX512) || defined(SEAM_HAVE_AVX2)
    if (!g_use_scalar) {
        return find_min_vertical_seam_full(energy);
    }
#endif
    return find_min_vertical_seam_scalar(energy);
}

// ============================================================
// Incremental DP update (optimization).
//
// After removing seam S from an image of width w, the DP table of the
// new (width w-1) image can be derived from the old table WITHOUT a
// full recompute:
//
//   For each row y, let lo[y]/hi[y] be the min/max of the seam columns
//   in the 3-row window {S[y-1], S[y], S[y+1]} - the same window that
//   determines which energies change (see update_energy_into).
//
//   Define the clean-prefix / clean-suffix boundaries by
//     K[y] = min(lo[y] - 1, K[y-1] - 1),  K[0] = lo[0] - 1
//     U[y] = max(hi[y] + 1, U[y-1] + 1),  U[0] = hi[0] + 1
//
//   Then the new DP row D'[y] satisfies (proof by induction on y):
//     D'[y][x] = D[y][x]     for x < K[y]    (clean prefix: unchanged)
//     D'[y][x] = D[y][x+1]   for x >= U[y]   (clean suffix: shifted copy)
//     band K[y] <= x < U[y]: must be recomputed from the recurrence
//
//   Induction sketch: D'[y][x] = E'[y][x] + min(D'[y-1][x-1..x+1]).
//   For x < K[y] we have x+1 <= lo[y]-2, so E'[y][x] = E[y][x] (the
//   whole 3-row window misses the removed column), and x+1 < K[y-1],
//   so all three inputs D'[y-1][x-1..x+1] equal D[y-1][x-1..x+1] by
//   the induction hypothesis; hence D'[y][x] = D[y][x]. Symmetric for
//   x >= U[y] (using E'[y][x] = E[y][x+1] and D'[y-1][x-1..x+1] =
//   D[y-1][x..x+2]). Row 0 is special: D[0][x] = E[0][x] with no
//   recurrence, so its band is a plain copy of the new energies.
//
//   The table lives in a persistent buffer with FIXED stride = original
//   width, so the clean prefix is already in place (no copy at all);
//   the clean suffix is shifted left by one column (memmove); only the
//   band is recomputed. Rows must be processed top-down because the
//   band of row y reads the just-updated row y-1.
// ============================================================
static void dp_incremental_update(std::vector<float>& dp, int stride,
                                  int w_new, int h,
                                  const EnergyMap& new_em,
                                  const VerticalSeam& seam) {
    // On entry the table holds the DP of the OLD image (width w_new+1);
    // on exit it holds the DP of the NEW image (width w_new). `new_em`
    // is the energy map of the new image; `seam` the removed seam.
    int K_prev = 0;   // K[y-1]
    int U_prev = 0;   // U[y-1]

    for (int y = 0; y < h; ++y) {
        // Seam columns in the 3-row window that influences row y.
        int s = seam[y];
        int lo = s, hi = s;
        if (y > 0) {
            lo = std::min(lo, seam[y - 1]);
            hi = std::max(hi, seam[y - 1]);
        }
        if (y + 1 < h) {
            lo = std::min(lo, seam[y + 1]);
            hi = std::max(hi, seam[y + 1]);
        }

        int K = (y == 0) ? lo - 1 : std::min(lo - 1, K_prev - 1);
        int U = (y == 0) ? hi + 1 : std::max(hi + 1, U_prev + 1);
        K_prev = K;
        U_prev = U;

        float* row = &dp[static_cast<size_t>(y) * stride];
        const float* energy_row =
            new_em.data.data() + static_cast<size_t>(y) * new_em.width;

        if (y == 0) {
            // Row 0: D'[0][x] = E'[0][x]. Clean prefix [0, K) and clean
            // suffix [U, w_new) are already correct in the buffer; the
            // band is a plain copy of the new energies.
            int a = K > 0 ? K : 0;
            int b = U - 1;
            if (b > w_new - 1) b = w_new - 1;
            if (a <= b) {
                std::memcpy(row + a, energy_row + a,
                            static_cast<std::size_t>(b - a + 1) * sizeof(float));
            }
        } else {
            // Recurrence rows: recompute the band with the same
            // formula/operand order as a full compute (bit-identical),
            // reading the already-updated row y-1.
            const float* prev_row = &dp[static_cast<size_t>(y - 1) * stride];
            int a = K > 0 ? K : 0;
            int b = U - 1;
            if (b > w_new - 1) b = w_new - 1;
            if (a <= b) {
                dp_fill_row_range(row, prev_row, energy_row, w_new, a, b);
            }
        }

        // Clean suffix: D'[y][x] = D[y][x+1] for x in [U, w_new-1].
        // Shift the row left by one column; memmove handles the overlap.
        if (U <= w_new - 1) {
            std::memmove(row + U, row + U + 1,
                         static_cast<std::size_t>(w_new - U) * sizeof(float));
        }
    }
}

// ============================================================
// SCALAR version of remove_vertical_seam (original baseline)
// ============================================================
static bool remove_vertical_seam_scalar(Image& img, const VerticalSeam& seam) {
    int w = img.width;
    int h = img.height;

    if (w <= 1) return false;
    if (static_cast<int>(seam.size()) != h) return false;

    for (int y = 0; y < h; ++y) {
        if (seam[y] < 0 || seam[y] >= w) return false;
    }
    for (int y = 1; y < h; ++y) {
        if (std::abs(seam[y] - seam[y - 1]) > 1) return false;
    }

    Image out(w - 1, h);
    for (int y = 0; y < h; ++y) {
        int sx = seam[y];
        int dst_x = 0;
        for (int x = 0; x < w; ++x) {
            if (x == sx) continue;
            std::uint8_t* src = img.pixel(x, y);
            std::uint8_t* dst = out.pixel(dst_x, y);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            ++dst_x;
        }
    }

    img = std::move(out);
    return true;
}

// ============================================================
// OPTIMIZED version of remove_vertical_seam
// Uses memcpy for contiguous segments instead of byte-by-byte copy.
// For each row, splits into two segments:
//   - Left segment [0, seam[y]): copied as-is
//   - Right segment [seam[y]+1, w): shifted left by 1
// ============================================================
static bool remove_vertical_seam_optimized(Image& img, const VerticalSeam& seam) {
    int w = img.width;
    int h = img.height;

    if (w <= 1) return false;
    if (static_cast<int>(seam.size()) != h) return false;

    // Validate seam columns.
    for (int y = 0; y < h; ++y) {
        if (seam[y] < 0 || seam[y] >= w) return false;
    }
    for (int y = 1; y < h; ++y) {
        if (std::abs(seam[y] - seam[y - 1]) > 1) return false;
    }

    Image out(w - 1, h);
    const int src_stride = w * 3;   // bytes per source row
    const int dst_stride = (w - 1) * 3;  // bytes per destination row

    // Rows are independent; parallelize when OpenMP is available.
    // The `if` clause keeps small images on a single thread to avoid
    // thread-spawn overhead dominating the work.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(h >= 256)
#endif
    for (int y = 0; y < h; ++y) {
        int sx = seam[y];
        const std::uint8_t* src_row = img.data.data() + static_cast<size_t>(y) * src_stride;
        std::uint8_t* dst_row = out.data.data() + static_cast<size_t>(y) * dst_stride;

        // Copy left segment: pixels [0, sx) stay at the same position.
        int left_bytes = sx * 3;
        if (left_bytes > 0) {
            std::memcpy(dst_row, src_row, left_bytes);
        }

        // Copy right segment: pixels [sx+1, w) shift left by 1.
        int right_start = (sx + 1) * 3;
        int right_bytes = (w - sx - 1) * 3;
        if (right_bytes > 0) {
            std::memcpy(dst_row + sx * 3, src_row + right_start, right_bytes);
        }
    }

    img = std::move(out);
    return true;
}

// ============================================================
// Buffer-reusing variant of the optimized seam removal.
// Writes the (width-1) result into `dst`, whose existing data buffer is
// reused when large enough (no fresh allocate+zero-fill each iteration).
// `src` is left untouched. Used by shrink_width's optimized loop.
// ============================================================
static bool remove_vertical_seam_into(Image& dst, const Image& src,
                                      const VerticalSeam& seam) {
    int w = src.width;
    int h = src.height;

    if (w <= 1) return false;
    if (static_cast<int>(seam.size()) != h) return false;

    // Validate seam columns.
    for (int y = 0; y < h; ++y) {
        if (seam[y] < 0 || seam[y] >= w) return false;
    }
    for (int y = 1; y < h; ++y) {
        if (std::abs(seam[y] - seam[y - 1]) > 1) return false;
    }

    dst.width = w - 1;
    dst.height = h;
    const std::size_t need = static_cast<std::size_t>(w - 1) * h * 3;
    if (dst.data.size() < need) dst.data.resize(need);  // grow only if needed

    const int src_stride = w * 3;
    const int dst_stride = (w - 1) * 3;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(h >= 256)
#endif
    for (int y = 0; y < h; ++y) {
        int sx = seam[y];
        const std::uint8_t* src_row =
            src.data.data() + static_cast<std::size_t>(y) * src_stride;
        std::uint8_t* dst_row =
            dst.data.data() + static_cast<std::size_t>(y) * dst_stride;

        int left_bytes = sx * 3;
        if (left_bytes > 0) {
            std::memcpy(dst_row, src_row, left_bytes);
        }

        int right_start = (sx + 1) * 3;
        int right_bytes = (w - sx - 1) * 3;
        if (right_bytes > 0) {
            std::memcpy(dst_row + sx * 3, src_row + right_start, right_bytes);
        }
    }

    return true;
}

// ============================================================
// Public interface: dispatches to scalar or optimized version
// ============================================================
bool remove_vertical_seam(Image& img, const VerticalSeam& seam) {
    ensure_mode_initialized();
    if (!g_use_scalar) {
        return remove_vertical_seam_optimized(img, seam);
    }
    return remove_vertical_seam_scalar(img, seam);
}

// ============================================================
// Incremental energy maintenance (optimization).
//
// compute_energy() is called once per seam removal in the original
// design, which dominates the runtime. But removing a single seam
// only changes the energy of a few pixels per row:
//
//   Let S[y] be the removed column of row y (|S[y]-S[y']| <= 1 for
//   adjacent rows). After removal, for a pixel (x, y) of the NEW image:
//     - if x + 1 < min(S[y-1], S[y], S[y+1]):  its whole 3x3 neighborhood
//       is untouched            -> energy equals the OLD energy at x.
//     - if x - 1 >= max(S[y-1], S[y], S[y+1]): its neighborhood equals the
//       OLD neighborhood at x+1 -> energy equals the OLD energy at x+1.
//     - only the <= 4 columns between those bounds must be recomputed.
//
// So instead of O(w*h) gradient evaluations per removal we do O(h)
// copies/shifts (memcpy) plus O(h) recomputations of a few pixels.
// The recomputed values are bit-identical to compute_energy() because
// they use exactly the same formula and operand order.
// ============================================================

// Energy of a single pixel; formula copied verbatim from energy.cpp so the
// result is bit-identical to compute_energy().
static float energy_pixel(const Image& img, int x, int y) {
    int w = img.width;
    int h = img.height;
    int x0 = std::max(0, std::min(w - 1, x - 1));
    int x1 = std::max(0, std::min(w - 1, x + 1));
    int y0 = std::max(0, std::min(h - 1, y - 1));
    int y1 = std::max(0, std::min(h - 1, y + 1));
    const std::uint8_t* left = img.pixel(x0, y);
    const std::uint8_t* right = img.pixel(x1, y);
    const std::uint8_t* top = img.pixel(x, y0);
    const std::uint8_t* bottom = img.pixel(x, y1);

    float dx = 0.0f, dy = 0.0f;
    for (int c = 0; c < 3; ++c) {
        float d = static_cast<float>(right[c]) - static_cast<float>(left[c]);
        dx += d * d;
        d = static_cast<float>(bottom[c]) - static_cast<float>(top[c]);
        dy += d * d;
    }
    return std::sqrt(dx + dy);
}

// Builds the energy map of the image AFTER `seam` was removed from it.
// old_em: energy map of the pre-removal image (width == img.width + 1).
// img:    the post-removal image.
// seam:   the seam that was removed (one column per row).
// Makes `em` logically (w, h) and ensures its data buffer holds at least
// w*h floats, reusing the existing buffer when it is already large enough.
// Avoids a fresh allocate+zero-fill each iteration; the fill below
// overwrites every element that is actually read (stale tail is never read).
static void prepare_energy_buffer(EnergyMap& em, int w, int h) {
    em.width = w;
    em.height = h;
    const std::size_t need = static_cast<std::size_t>(w) * h;
    if (em.data.size() < need) em.data.resize(need);
}

static void update_energy_into(EnergyMap& em,
                               const EnergyMap& old_em,
                               const Image& img,
                               const VerticalSeam& seam) {
    int w = img.width;      // new width (old width - 1)
    int h = img.height;
    int old_w = old_em.width;

    // Defensive fallback: if the inputs are inconsistent, do a full recompute.
    if (old_w != w + 1 || old_em.height != h ||
        static_cast<int>(seam.size()) != h) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(h >= 256)
#endif
        for (int y = 0; y < h; ++y) {
            float* row = em.data.data() + static_cast<std::size_t>(y) * w;
            for (int x = 0; x < w; ++x) row[x] = energy_pixel(img, x, y);
        }
        return;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(h >= 256)
#endif
    for (int y = 0; y < h; ++y) {
        // Seam columns in the 3-row window that influences pixel (x, y).
        int s = seam[y];
        int lo = s, hi = s;
        if (y > 0) {
            lo = std::min(lo, seam[y - 1]);
            hi = std::max(hi, seam[y - 1]);
        }
        if (y + 1 < h) {
            lo = std::min(lo, seam[y + 1]);
            hi = std::max(hi, seam[y + 1]);
        }

        const float* old_row =
            old_em.data.data() + static_cast<size_t>(y) * old_w;
        float* new_row =
            em.data.data() + static_cast<size_t>(y) * w;

        // Left part: columns [0, lo-2] keep their old energy unchanged.
        int left_count = lo - 1;
        if (left_count > 0) {
            if (left_count > w) left_count = w;  // defensive clamp
            std::memcpy(new_row, old_row,
                        static_cast<size_t>(left_count) * sizeof(float));
        }

        // Right part: columns [hi+1, w-1] equal old columns [hi+2, old_w-1].
        int right_start = hi + 1;
        int right_count = w - right_start;
        if (right_count > 0) {
            std::memcpy(new_row + right_start, old_row + right_start + 1,
                        static_cast<size_t>(right_count) * sizeof(float));
        }

        // Band: columns [lo-1, hi] have mixed neighborhoods -> recompute.
        int band_lo = std::max(0, lo - 1);
        int band_hi = std::min(w - 1, hi);
        for (int c = band_lo; c <= band_hi; ++c) {
            new_row[c] = energy_pixel(img, c, y);
        }
    }
}

// ============================================================
// shrink_width: repeatedly removes seams to reduce image width.
// ============================================================
bool shrink_width(Image& img, int num) {
    if (num <= 0) return true;
    int w = img.width;
    int target = w - num;
    if (target < 1) target = 1;
    num = w - target;

    ensure_mode_initialized();

    if (g_use_scalar) {
        // Original baseline: full energy recompute on every iteration.
        for (int i = 0; i < num; ++i) {
            EnergyMap em = compute_energy(img);
            VerticalSeam seam = find_min_vertical_seam(em);
            if (seam.empty()) return false;
            if (!remove_vertical_seam(img, seam)) return false;
        }
        return true;
    }

    // Optimized path: compute the energy map once, then maintain it
    // incrementally after each seam removal. The image and energy-map buffers
    // are ping-ponged between iterations, so the per-iteration
    // allocate + zero-fill of buffers that are fully overwritten anyway is
    // eliminated (that zero-fill was ~1/3 of the runtime). Stale tail bytes
    // are never read; only the logical width*height region is used.
    //
    // The DP table is kept persistently across iterations and updated
    // incrementally (dp_incremental_update): removing one seam column only
    // changes a growing band of each DP row, so the per-iteration full
    // O(w*h) recompute collapses to a band recompute plus a left shift.
    EnergyMap em = compute_energy(img);
    EnergyMap em_buf;  // reusable energy buffer (ping-pongs with em)
    Image img_buf;     // reusable image buffer (ping-pongs with img)

    // Persistent DP table with a FIXED stride = original width, so each
    // row's clean prefix stays in place during incremental updates.
    const int W0 = img.width;
    const int H0 = img.height;
    std::vector<float> dp(static_cast<std::size_t>(W0) * H0);
    dp_fill_full(dp, W0, em.data.data(), em.width, W0, H0);

    // `w` (original width) tracks the current image width as seams are removed.
    for (int i = 0; i < num; ++i) {
        VerticalSeam seam = dp_find_seam(dp, W0, w, H0);
        if (seam.empty()) return false;
        if (!remove_vertical_seam_into(img_buf, img, seam)) return false;
        std::swap(img, img_buf);  // img = new image; img_buf keeps the old buffer
        if (i + 1 < num) {
            prepare_energy_buffer(em_buf, img.width, img.height);
            update_energy_into(em_buf, em, img, seam);
            std::swap(em, em_buf);  // em = updated map; em_buf keeps the old buffer
            // Update the DP table to match the new energy map incrementally.
            dp_incremental_update(dp, W0, img.width, H0, em, seam);
            w = img.width;
        }
    }
    return true;
}

// ============================================================
// shrink_height: removes horizontal seams by transposing.
// ============================================================
bool shrink_height(Image& img, int num) {
    if (num <= 0) return true;

    int w = img.width;
    int h = img.height;
    int target = h - num;
    if (target < 1) target = 1;
    num = h - target;

    // Transpose the image. Each row of the source maps to a distinct row of
    // the destination, so rows are independent and can run in parallel.
    Image transposed(h, w);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(static_cast<long long>(w) * h >= 65536)
#endif
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::uint8_t* src = img.pixel(x, y);
            std::uint8_t* dst = transposed.pixel(y, x);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
    }

    if (!shrink_width(transposed, num)) return false;

    // Transpose back. Rows are independent (see above).
    int new_h = transposed.width;   // == h - num
    int new_w = transposed.height;  // == w
    Image result(new_w, new_h);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(static_cast<long long>(new_w) * new_h >= 65536)
#endif
    for (int y = 0; y < new_h; ++y) {
        for (int x = 0; x < new_w; ++x) {
            const std::uint8_t* src = transposed.pixel(y, x);
            std::uint8_t* dst = result.pixel(x, y);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
    }

    img = std::move(result);
    return true;
}
