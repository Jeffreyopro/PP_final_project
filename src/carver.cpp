#include "carver.h"

#include "energy.h"
#include "seam.h"

bool SeamCarver::reduce_width(Image& img, int target_width) {
    int current = img.width;
    if (target_width >= current) return true;
    if (target_width < 1) target_width = 1;
    return shrink_width(img, current - target_width);
}

bool SeamCarver::reduce_height(Image& img, int target_height) {
    int current = img.height;
    if (target_height >= current) return true;
    if (target_height < 1) target_height = 1;
    return shrink_height(img, current - target_height);
}

bool SeamCarver::resize(Image& img, int target_width, int target_height) {
    if (target_width < 1 || target_height < 1) return false;

    // Reduce width first, then height. Order matters little for correctness
    // but affects which content is preserved; width-first is a common choice.
    if (!reduce_width(img, target_width)) return false;
    if (!reduce_height(img, target_height)) return false;
    return true;
}
