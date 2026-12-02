#include "image.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

Image::Image(int w, int h) : width(w), height(h) {
    data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3, 0);
}

std::size_t Image::pixel_index(int x, int y) const {
    return (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(x)) *
           3;
}

bool Image::in_bounds(int x, int y) const {
    return x >= 0 && x < width && y >= 0 && y < height;
}

const std::uint8_t* Image::pixel(int x, int y) const {
    return &data[pixel_index(x, y)];
}

std::uint8_t* Image::pixel(int x, int y) {
    return &data[pixel_index(x, y)];
}

std::uint8_t Image::luminance(int x, int y) const {
    const std::uint8_t* p = pixel(x, y);
    // Standard luminance: 0.299*R + 0.587*G + 0.114*B
    return static_cast<std::uint8_t>(
        0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2] + 0.5f);
}

static bool read_header(FILE* f, int& width, int& height, int& maxval) {
    char magic[3] = {0};
    if (std::fread(magic, 1, 2, f) != 2) return false;
    if (magic[0] != 'P' || magic[1] != '6') return false;

    auto skip_whitespace_and_comments = [&]() {
        int c = std::fgetc(f);
        while (c != EOF) {
            if (c == '#') {
                // comment until end of line
                while ((c = std::fgetc(f)) != EOF && c != '\n')
                    ;
                if (c == EOF) break;
                c = std::fgetc(f);
            }
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                std::ungetc(c, f);
                return;
            }
            c = std::fgetc(f);
        }
    };

    skip_whitespace_and_comments();
    int w = 0, h = 0, m = 0;
    if (std::fscanf(f, "%d %d %d", &w, &h, &m) != 3) return false;
    width = w;
    height = h;
    maxval = m;
    // consume the single whitespace after maxval
    int c = std::fgetc(f);
    if (c != '\n' && c != ' ' && c != '\t' && c != '\r') {
        std::ungetc(c, f);
    }
    return true;
}

bool load_ppm(const std::string& path, Image& img) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::cerr << "Error: cannot open input file: " << path << "\n";
        return false;
    }

    int w = 0, h = 0, maxval = 0;
    if (!read_header(f, w, h, maxval)) {
        std::cerr << "Error: invalid PPM header in: " << path << "\n";
        std::fclose(f);
        return false;
    }
    if (maxval != 255) {
        std::cerr << "Error: only 8-bit PPM (maxval 255) is supported, got "
                  << maxval << "\n";
        std::fclose(f);
        return false;
    }

    Image result(w, h);
    std::size_t total = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3;
    if (std::fread(result.data.data(), 1, total, f) != total) {
        std::cerr << "Error: truncated PPM data in: " << path << "\n";
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    img = std::move(result);
    return true;
}

bool save_ppm(const std::string& path, const Image& img) {
    if (img.width <= 0 || img.height <= 0 || img.data.empty()) {
        std::cerr << "Error: cannot save empty image.\n";
        return false;
    }

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::cerr << "Error: cannot open output file: " << path << "\n";
        return false;
    }

    std::fprintf(f, "P6\n%d %d\n255\n", img.width, img.height);
    std::size_t total =
        static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.height) * 3;
    if (std::fwrite(img.data.data(), 1, total, f) != total) {
        std::cerr << "Error: failed writing PPM data to: " << path << "\n";
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    return true;
}
