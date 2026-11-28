// SPDX-License-Identifier: MIT
// Minimal libjpeg(-turbo) wrapper used as the reference implementation in tests and comparisons.
#pragma once

#include <cstdint>
#include <vector>

#include "jfs/jpeg.hpp"

namespace jfs::ref {

struct LibjpegOptions {
    int quality = 75;
    Subsampling subsampling = Subsampling::S420;
    bool optimize_huffman = false;
    bool float_dct = false;      ///< JDCT_FLOAT instead of the default JDCT_ISLOW
    int restart_interval = 0;
};

std::vector<std::uint8_t> libjpeg_encode(const Image& img, const LibjpegOptions& opt);
/// Throws std::runtime_error with libjpeg's message if the stream is rejected.
Image libjpeg_decode(const std::vector<std::uint8_t>& jpg);

}  // namespace jfs::ref
