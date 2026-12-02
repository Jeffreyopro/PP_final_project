#ifndef SEAM_CARVING_CARVER_H
#define SEAM_CARVING_CARVER_H

#include <string>

#include "image.h"

// SeamCarver drives the seam-carving pipeline: energy -> seam -> remove.
// It exposes a single high-level operation so main.cpp stays thin.
//
// Student note: This is the orchestration layer. If your team parallelizes
// energy or seam finding, you only need to swap the calls inside carver.cpp.
class SeamCarver {
public:
    SeamCarver() = default;

    // Resize image to target_width x target_height by removing seams.
    // Only downscaling is supported (target <= current size).
    // Returns true on success.
    bool resize(Image& img, int target_width, int target_height);

private:
    bool reduce_width(Image& img, int target_width);
    bool reduce_height(Image& img, int target_height);
};

#endif // SEAM_CARVING_CARVER_H
