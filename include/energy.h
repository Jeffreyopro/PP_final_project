#ifndef SEAM_CARVING_ENERGY_H
#define SEAM_CARVING_ENERGY_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "image.h"

// EnergyMap holds the per-pixel energy value. Higher energy = more important
// to keep. Stored row-major as floats: energy[y * width + x].
struct EnergyMap {
    int width = 0;
    int height = 0;
    std::vector<float> data;

    EnergyMap() = default;
    EnergyMap(int w, int h);

    float& at(int x, int y);
    float at(int x, int y) const;
};

// Compute the energy map of an image using the magnitude of the color gradient
// (dual of neighboring pixels). Border pixels use a clamped/edge replication.
//
// Student note: This module is parallelization-friendly — each pixel's energy
// is independent of the others, so it maps naturally to data parallelism.
EnergyMap compute_energy(const Image& img);

#endif // SEAM_CARVING_ENERGY_H
