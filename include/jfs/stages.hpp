// SPDX-License-Identifier: MIT
// The individual coding stages, exposed so they can be unit-tested and benchmarked on their own.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace jfs {

// ------------------------------------------------------------------ colour (JFIF / BT.601 full range)
void rgb_to_ycbcr(float r, float g, float b, float& y, float& cb, float& cr);
void ycbcr_to_rgb(float y, float cb, float cr, float& r, float& g, float& b);

// ------------------------------------------------------------------ 8x8 DCT (type-II, JPEG scaling)
/// Direct O(N^4) evaluation of the JPEG FDCT formula. Slow; used as the reference in tests.
void fdct_8x8_reference(const float in[64], float out[64]);
/// Separable row/column matrix FDCT (what the encoder uses).
void fdct_8x8(const float in[64], float out[64]);
/// Separable inverse DCT.
void idct_8x8(const float in[64], float out[64]);

// ------------------------------------------------------------------ quantisation & zig-zag
extern const std::array<std::uint8_t, 64> kStdLuminanceQuant;    ///< ITU-T T.81 Annex K.1, natural order
extern const std::array<std::uint8_t, 64> kStdChrominanceQuant;
/// zigzag index -> natural (row-major) index
extern const std::array<std::uint8_t, 64> kZigzagToNatural;

/// libjpeg's quality scaling: quality 50 = Annex K table, 100 = all ones. Natural order, clamped to 1..255.
std::array<std::uint16_t, 64> scale_quant_table(const std::array<std::uint8_t, 64>& base, int quality);

// ------------------------------------------------------------------ Huffman
/// A Huffman table in JPEG DHT form: bits[i] = number of codes of length i+1, plus the symbol list.
struct HuffmanSpec {
    std::array<std::uint8_t, 16> bits{};
    std::vector<std::uint8_t> values;
};

/// The four "typical" tables of ITU-T T.81 Annex K.3.
const HuffmanSpec& std_dc_luminance();
const HuffmanSpec& std_ac_luminance();
const HuffmanSpec& std_dc_chrominance();
const HuffmanSpec& std_ac_chrominance();

/// Optimal length-limited (<= 16 bits) table for the given symbol frequencies (Annex K.2 procedure,
/// with one code point reserved so no code consists of all 1-bits).
HuffmanSpec build_optimal_huffman(const std::array<std::uint32_t, 256>& freq);

/// Canonical code assignment (Annex C): code and length per symbol (length 0 = symbol absent).
struct HuffmanCodes {
    std::array<std::uint16_t, 256> code{};
    std::array<std::uint8_t, 256> length{};
};
HuffmanCodes make_codes(const HuffmanSpec& spec);

/// Magnitude category (number of bits) of a DCT coefficient / DC difference.
inline int magnitude_category(int v) {
    unsigned a = static_cast<unsigned>(v < 0 ? -v : v);
    int n = 0;
    while (a) { ++n; a >>= 1; }
    return n;
}

/// Bit-level writer with JPEG 0xFF byte stuffing.
class BitWriter {
public:
    explicit BitWriter(std::vector<std::uint8_t>& out) : out_(out) {}
    void put(std::uint32_t bits, int n);  ///< write the low n bits of `bits`, MSB first (n <= 24)
    void flush();                          ///< pad the final byte with 1-bits
private:
    std::vector<std::uint8_t>& out_;
    std::uint32_t acc_ = 0;
    int nbits_ = 0;
};

}  // namespace jfs
