#include "seam.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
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
// SIMD/VECTORIZED version of find_min_vertical_seam
// Uses AVX2 to process 8 pixels simultaneously.
// Key insight: dp[y][x] depends only on row y-1, so all x values
// in a row can be computed in parallel.
// ============================================================
#if defined(SEAM_HAVE_AVX2)
static VerticalSeam find_min_vertical_seam_simd(const EnergyMap& energy) {
    int w = energy.width;
    int h = energy.height;
    VerticalSeam seam;

    if (w <= 0 || h <= 0) return seam;

    // Use flat arrays for better cache locality and direct SIMD access.
    // dp_all stores all rows for backtracking.
    std::vector<float> dp_all(static_cast<size_t>(h) * w, 0.0f);
    std::vector<float> dp_prev(w, 0.0f);
    std::vector<float> dp_curr(w, 0.0f);

    const float* energy_data = energy.data.data();

    // Initialize first row.
    for (int x = 0; x < w; ++x) {
        dp_prev[x] = energy_data[x];  // energy.at(x, 0) = data[0 * w + x]
    }
    std::memcpy(&dp_all[0], dp_prev.data(), w * sizeof(float));

    // Fill DP table row by row, vectorized across x using AVX2.
    for (int y = 1; y < h; ++y) {
        const float* prev_row = dp_prev.data();
        const float* energy_row = energy_data + static_cast<size_t>(y) * w;
        float* curr_row = dp_curr.data();

        // Left boundary (x=0): only two neighbors (x and x+1)
        {
            float best = prev_row[0];
            if (w > 1 && prev_row[1] < best) best = prev_row[1];
            curr_row[0] = energy_row[0] + best;
        }

        // Vectorized middle section: process 8 pixels at a time.
        // For x in [1, w-2], dp[y][x] = energy[y][x] + min(dp[y-1][x-1], dp[y-1][x], dp[y-1][x+1])
        int x = 1;
        for (; x + 7 < w - 1; x += 8) {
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

            // Store result
            _mm256_storeu_ps(curr_row + x, result);
        }

        // Handle remaining elements (tail) with scalar code
        for (; x < w - 1; ++x) {
            float best = prev_row[x];
            if (prev_row[x - 1] < best) best = prev_row[x - 1];
            if (prev_row[x + 1] < best) best = prev_row[x + 1];
            curr_row[x] = energy_row[x] + best;
        }

        // Right boundary (x=w-1): only two neighbors (x-1 and x)
        {
            float best = prev_row[w - 1];
            if (w > 1 && prev_row[w - 2] < best) best = prev_row[w - 2];
            curr_row[w - 1] = energy_row[w - 1] + best;
        }

        // Store current row for backtracking
        std::memcpy(&dp_all[static_cast<size_t>(y) * w], curr_row, w * sizeof(float));

        // Swap prev and curr for next iteration
        std::swap(dp_prev, dp_curr);
    }

    // Find the column with minimal energy in the last row.
    const float* last_row = &dp_all[static_cast<size_t>(h - 1) * w];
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
        const float* row_above = &dp_all[static_cast<size_t>(y - 1) * w];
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
#endif  // SEAM_HAVE_AVX2

// ============================================================
// Public interface: dispatches to scalar or SIMD version
// based on SEAM_SCALAR environment variable.
// ============================================================
VerticalSeam find_min_vertical_seam(const EnergyMap& energy) {
    ensure_mode_initialized();
#if defined(SEAM_HAVE_AVX2)
    if (!g_use_scalar) {
        return find_min_vertical_seam_simd(energy);
    }
#endif
    return find_min_vertical_seam_scalar(energy);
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
static EnergyMap update_energy_incremental(const EnergyMap& old_em,
                                           const Image& img,
                                           const VerticalSeam& seam) {
    int w = img.width;      // new width (old width - 1)
    int h = img.height;
    int old_w = old_em.width;

    // Defensive fallback: if the inputs are inconsistent, do a full recompute.
    if (old_w != w + 1 || old_em.height != h ||
        static_cast<int>(seam.size()) != h) {
        return compute_energy(img);
    }

    EnergyMap em(w, h);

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

    return em;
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
    // incrementally after each seam removal (see update_energy_incremental).
    EnergyMap em = compute_energy(img);
    for (int i = 0; i < num; ++i) {
        VerticalSeam seam = find_min_vertical_seam(em);
        if (seam.empty()) return false;
        if (!remove_vertical_seam(img, seam)) return false;
        if (i + 1 < num) {
            em = update_energy_incremental(em, img, seam);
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
