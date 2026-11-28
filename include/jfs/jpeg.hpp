// SPDX-License-Identifier: MIT
// Baseline (sequential, Huffman, 8-bit) JPEG encoder and decoder written from scratch.
#pragma once

#include <cstdint>
#include <vector>

#include "jfs/image.hpp"

namespace jfs {

enum class Subsampling {
    S444,  ///< no chroma subsampling
    S422,  ///< chroma halved horizontally
    S420,  ///< chroma halved in both directions (libjpeg's default)
};

struct EncodeOptions {
    int quality = 75;                         ///< 1..100, same scaling as libjpeg's jpeg_set_quality
    Subsampling subsampling = Subsampling::S420;
    bool optimize_huffman = false;            ///< two-pass: build image-specific Huffman tables (like cjpeg -optimize)
    bool parallel = true;                     ///< OpenMP for colour conversion and DCT/quantisation
    int restart_interval = 0;                 ///< MCUs between RSTn markers, 0 = none
};

/// Wall-clock time spent in each encoder stage, in milliseconds.
struct EncodeStats {
    double color_ms = 0;    ///< RGB->YCbCr + chroma downsampling + edge padding
    double dct_ms = 0;      ///< forward DCT + quantisation + zig-zag of every block
    double entropy_ms = 0;  ///< Huffman (statistics pass when optimising) + bitstream + markers
    double total_ms() const { return color_ms + dct_ms + entropy_ms; }
};

std::vector<std::uint8_t> encode_jpeg(const Image& img, const EncodeOptions& opt = {}, EncodeStats* stats = nullptr);

/// Decodes baseline / extended-sequential Huffman JPEGs with 1 or 3 components, any sampling factors,
/// restart markers and multiple scans. Throws std::runtime_error on unsupported or corrupt input.
Image decode_jpeg(const std::uint8_t* data, std::size_t size);
inline Image decode_jpeg(const std::vector<std::uint8_t>& d) { return decode_jpeg(d.data(), d.size()); }

}  // namespace jfs
