#ifndef SEAM_CARVING_SEAM_H
#define SEAM_CARVING_SEAM_H

#include <cstdint>
#include <vector>

#include "energy.h"
#include "image.h"

// A seam is a path from top to bottom (vertical seam), one pixel per row,
// where consecutive pixels are in adjacent columns (column difference <= 1).
// seam_y[row] = column index of the seam pixel in that row.
using VerticalSeam = std::vector<int>;

// Find the minimum-energy vertical seam using dynamic programming.
// Returns the seam as a list of column indices, one per row (top to bottom).
VerticalSeam find_min_vertical_seam(const EnergyMap& energy);

// Remove a vertical seam from the image, producing a new image with
// width reduced by 1. Returns false if the seam is invalid.
bool remove_vertical_seam(Image& img, const VerticalSeam& seam);

// Convenience: shrink image width by removing `num` vertical seams (one at a time).
bool shrink_width(Image& img, int num);

// Convenience: shrink image height by transposing logic (remove horizontal seams).
bool shrink_height(Image& img, int num);

#endif // SEAM_CARVING_SEAM_H
