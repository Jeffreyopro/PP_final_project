#ifndef SEAM_CARVING_IMAGE_H
#define SEAM_CARVING_IMAGE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// A simple RGB image stored row-major.
// Each pixel is 3 bytes (R, G, B). This module owns image I/O (PPM format)
// and basic pixel access. Other modules only read pixels through this struct.
//
// Student note: This is a good module to keep stable while others parallelize
// energy/seam computation, because the image layout is the shared contract.
struct Image {
    int width = 0;
    int height = 0;
    // Row-major layout: pixel (x, y) is at data[(y * width + x) * 3 + c]
    std::vector<std::uint8_t> data;

    Image() = default;
    Image(int w, int h);

    int channels() const { return 3; }
    std::size_t pixel_index(int x, int y) const;
    bool in_bounds(int x, int y) const;

    // Get a const pointer to the R byte of pixel (x, y).
    const std::uint8_t* pixel(int x, int y) const;
    std::uint8_t* pixel(int x, int y);

    // Grayscale luminance of pixel (x, y) in [0, 255].
    std::uint8_t luminance(int x, int y) const;
};

// Load a PPM (P6 binary) image from path. Returns false on failure.
bool load_ppm(const std::string& path, Image& img);

// Save image as PPM (P6 binary) to path. Returns false on failure.
bool save_ppm(const std::string& path, const Image& img);

#endif // SEAM_CARVING_IMAGE_H
