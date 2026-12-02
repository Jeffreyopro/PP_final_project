#include <chrono>
#include <iostream>
#include <string>

#include "carver.h"
#include "image.h"

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " <input.ppm> <output.ppm> <target_width> <target_height>\n"
              << "  Downscales a PPM image using scalar seam carving.\n"
              << "  target_width/target_height must be <= original dimensions.\n";
}

int main(int argc, char** argv) {
    if (argc != 5) {
        print_usage(argv[0]);
        return 1;
    }

    std::string input_path = argv[1];
    std::string output_path = argv[2];

    int target_width = 0;
    int target_height = 0;
    try {
        target_width = std::stoi(argv[3]);
        target_height = std::stoi(argv[4]);
    } catch (...) {
        std::cerr << "Error: invalid target dimensions.\n";
        print_usage(argv[0]);
        return 1;
    }

    Image img;
    if (!load_ppm(input_path, img)) {
        return 1;
    }

    std::cout << "Loaded image: " << img.width << "x" << img.height << "\n";
    std::cout << "Target size:  " << target_width << "x" << target_height << "\n";

    if (target_width > img.width || target_height > img.height) {
        std::cerr << "Error: target dimensions must not exceed original size "
                  << "(only downscaling supported).\n";
        return 1;
    }

    SeamCarver carver;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!carver.resize(img, target_width, target_height)) {
        std::cerr << "Error: seam carving failed.\n";
        return 1;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double seconds = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "Result image: " << img.width << "x" << img.height << "\n";
    std::cout << "Elapsed time: " << seconds << " s\n";

    if (!save_ppm(output_path, img)) {
        return 1;
    }

    std::cout << "Saved to: " << output_path << "\n";
    return 0;
}
