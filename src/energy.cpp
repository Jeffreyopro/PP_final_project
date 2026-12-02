#include "energy.h"

#include <cmath>
#include <algorithm>

EnergyMap::EnergyMap(int w, int h) : width(w), height(h) {
    data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0.0f);
}

float& EnergyMap::at(int x, int y) {
    return data[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(x)];
}

float EnergyMap::at(int x, int y) const {
    return data[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(x)];
}

static int clamp(int v, int lo, int hi) {
    return std::max(lo, std::min(hi, v));
}

EnergyMap compute_energy(const Image& img) {
    int w = img.width;
    int h = img.height;
    EnergyMap em(w, h);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // Gradient in x direction: compare left and right neighbors.
            int x0 = clamp(x - 1, 0, w - 1);
            int x1 = clamp(x + 1, 0, w - 1);
            const std::uint8_t* left = img.pixel(x0, y);
            const std::uint8_t* right = img.pixel(x1, y);

            // Gradient in y direction: compare top and bottom neighbors.
            int y0 = clamp(y - 1, 0, h - 1);
            int y1 = clamp(y + 1, 0, h - 1);
            const std::uint8_t* top = img.pixel(x, y0);
            const std::uint8_t* bottom = img.pixel(x, y1);

            float dx = 0.0f, dy = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float d = static_cast<float>(right[c]) - static_cast<float>(left[c]);
                dx += d * d;
                d = static_cast<float>(bottom[c]) - static_cast<float>(top[c]);
                dy += d * d;
            }

            // Energy = magnitude of the gradient.
            em.at(x, y) = std::sqrt(dx + dy);
        }
    }

    return em;
}
