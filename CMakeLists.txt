cmake_minimum_required(VERSION 3.10)
project(SeamCarving VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /O2)
else()
    add_compile_options(-Wall -Wextra -O2 -std=c++17)
endif()

add_executable(seam_carve
    src/main.cpp
    src/image.cpp
    src/energy.cpp
    src/seam.cpp
    src/carver.cpp
)

target_include_directories(seam_carve PRIVATE include)

# Optional: install the binary
install(TARGETS seam_carve DESTINATION bin)
