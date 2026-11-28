// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace jfs {

/// 8-bit interleaved image: 1 channel (grayscale) or 3 channels (RGB).
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<std::uint8_t> px;

    Image() = default;
    Image(int w, int h, int c) : width(w), height(h), channels(c), px(static_cast<std::size_t>(w) * h * c, 0) {}
    std::uint8_t* row(int y) { return px.data() + static_cast<std::size_t>(y) * width * channels; }
    const std::uint8_t* row(int y) const { return px.data() + static_cast<std::size_t>(y) * width * channels; }
};

/// Binary PPM (P6, RGB) / PGM (P5, gray) with maxval 255.
Image read_pnm(const std::string& path);
void write_pnm(const std::string& path, const Image& img);

std::vector<std::uint8_t> read_file(const std::string& path);
void write_file(const std::string& path, const std::vector<std::uint8_t>& data);

/// PSNR in dB over all samples of all channels (peak 255). +inf for identical images.
double psnr(const Image& a, const Image& b);
/// Largest absolute per-sample difference.
int max_abs_diff(const Image& a, const Image& b);

/// Deterministic synthetic test image (gradients, edges, texture, noise).
Image make_test_image(int width, int height, int channels, std::uint32_t seed = 1);

}  // namespace jfs
