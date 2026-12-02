#include "seam.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>

VerticalSeam find_min_vertical_seam(const EnergyMap& energy) {
    int w = energy.width;
    int h = energy.height;
    VerticalSeam seam;

    if (w <= 0 || h <= 0) return seam;

    // dp[y][x] = minimal cumulative energy of a seam ending at (x, y).
    // We keep only the previous row to save memory, but store full dp for
    // backtracking. For clarity (scalar version), store the whole table.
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

bool remove_vertical_seam(Image& img, const VerticalSeam& seam) {
    int w = img.width;
    int h = img.height;

    if (w <= 1) return false; // cannot shrink below width 1
    if (static_cast<int>(seam.size()) != h) return false;

    // Validate seam columns.
    for (int y = 0; y < h; ++y) {
        if (seam[y] < 0 || seam[y] >= w) return false;
    }
    // Adjacent rows must differ by at most 1.
    for (int y = 1; y < h; ++y) {
        if (std::abs(seam[y] - seam[y - 1]) > 1) return false;
    }

    Image out(w - 1, h);
    for (int y = 0; y < h; ++y) {
        int sx = seam[y];
        int dst_x = 0;
        for (int x = 0; x < w; ++x) {
            if (x == sx) continue; // skip the seam pixel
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

bool shrink_width(Image& img, int num) {
    if (num <= 0) return true;
    int w = img.width;
    int target = w - num;
    if (target < 1) target = 1;
    num = w - target;

    for (int i = 0; i < num; ++i) {
        EnergyMap em = compute_energy(img);
        VerticalSeam seam = find_min_vertical_seam(em);
        if (seam.empty()) return false;
        if (!remove_vertical_seam(img, seam)) return false;
    }
    return true;
}

bool shrink_height(Image& img, int num) {
    if (num <= 0) return true;

    // Remove horizontal seams by transposing: treat columns as rows.
    // Build a transposed image, remove vertical seams, transpose back.
    int w = img.width;
    int h = img.height;
    int target = h - num;
    if (target < 1) target = 1;
    num = h - target;

    Image transposed(h, w);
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

    // transposed is now (h - num) x w. Transpose back to w x (h - num).
    int new_h = transposed.width;   // == h - num
    int new_w = transposed.height;  // == w
    Image result(new_w, new_h);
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
