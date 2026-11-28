// SPDX-License-Identifier: MIT
#include "jfs/stages.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace jfs {

// =====================================================================================  colour
void rgb_to_ycbcr(float r, float g, float b, float& y, float& cb, float& cr) {
    y = 0.299f * r + 0.587f * g + 0.114f * b;
    cb = -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f;
    cr = 0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f;
}

void ycbcr_to_rgb(float y, float cb, float cr, float& r, float& g, float& b) {
    cb -= 128.0f;
    cr -= 128.0f;
    r = y + 1.402f * cr;
    g = y - 0.344136f * cb - 0.714136f * cr;
    b = y + 1.772f * cb;
}

// =====================================================================================  DCT
namespace {
constexpr double kPi = 3.14159265358979323846;

/// M[u][x] = C(u)/2 * cos((2x+1) u pi / 16), C(0) = 1/sqrt(2), else 1.
/// With this matrix F = M f M^T is exactly the JPEG FDCT, and f = M^T F M its inverse.
struct DctMatrix {
    float m[8][8];
    DctMatrix() {
        for (int u = 0; u < 8; ++u)
            for (int x = 0; x < 8; ++x)
                m[u][x] = static_cast<float>((u == 0 ? 1.0 / std::sqrt(2.0) : 1.0) / 2.0 *
                                             std::cos((2 * x + 1) * u * kPi / 16.0));
    }
};
const DctMatrix kDct;
}  // namespace

void fdct_8x8_reference(const float in[64], float out[64]) {
    for (int v = 0; v < 8; ++v)
        for (int u = 0; u < 8; ++u) {
            double s = 0;
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x)
                    s += in[y * 8 + x] * std::cos((2 * x + 1) * u * kPi / 16) * std::cos((2 * y + 1) * v * kPi / 16);
            const double cu = u == 0 ? 1 / std::sqrt(2.0) : 1, cv = v == 0 ? 1 / std::sqrt(2.0) : 1;
            out[v * 8 + u] = static_cast<float>(0.25 * cu * cv * s);
        }
}

void fdct_8x8(const float in[64], float out[64]) {
    float tmp[64];
    // rows: tmp[y][u] = sum_x in[y][x] * M[u][x]
    for (int y = 0; y < 8; ++y)
        for (int u = 0; u < 8; ++u) {
            float s = 0;
            for (int x = 0; x < 8; ++x) s += in[y * 8 + x] * kDct.m[u][x];
            tmp[y * 8 + u] = s;
        }
    // columns: out[v][u] = sum_y M[v][y] * tmp[y][u]
    for (int v = 0; v < 8; ++v)
        for (int u = 0; u < 8; ++u) {
            float s = 0;
            for (int y = 0; y < 8; ++y) s += kDct.m[v][y] * tmp[y * 8 + u];
            out[v * 8 + u] = s;
        }
}

void idct_8x8(const float in[64], float out[64]) {
    float tmp[64];
    // columns: tmp[y][u] = sum_v M[v][y] * in[v][u]
    for (int y = 0; y < 8; ++y)
        for (int u = 0; u < 8; ++u) {
            float s = 0;
            for (int v = 0; v < 8; ++v) s += kDct.m[v][y] * in[v * 8 + u];
            tmp[y * 8 + u] = s;
        }
    // rows: out[y][x] = sum_u tmp[y][u] * M[u][x]
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            float s = 0;
            for (int u = 0; u < 8; ++u) s += tmp[y * 8 + u] * kDct.m[u][x];
            out[y * 8 + x] = s;
        }
}

// =====================================================================================  quantisation
const std::array<std::uint8_t, 64> kStdLuminanceQuant = {
    16, 11, 10, 16, 24,  40,  51,  61,  12, 12, 14, 19, 26,  58,  60,  55,
    14, 13, 16, 24, 40,  57,  69,  56,  14, 17, 22, 29, 51,  87,  80,  62,
    18, 22, 37, 56, 68,  109, 103, 77,  24, 35, 55, 64, 81,  104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};

const std::array<std::uint8_t, 64> kStdChrominanceQuant = {
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99,
    99, 99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};

const std::array<std::uint8_t, 64> kZigzagToNatural = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
    41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
    30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

std::array<std::uint16_t, 64> scale_quant_table(const std::array<std::uint8_t, 64>& base, int quality) {
    quality = std::clamp(quality, 1, 100);
    const int scale = quality < 50 ? 5000 / quality : 200 - 2 * quality;
    std::array<std::uint16_t, 64> q{};
    for (int i = 0; i < 64; ++i) q[i] = static_cast<std::uint16_t>(std::clamp((base[i] * scale + 50) / 100, 1, 255));
    return q;
}

// =====================================================================================  Huffman
namespace {
HuffmanSpec make_spec(std::initializer_list<int> bits, std::initializer_list<int> vals) {
    HuffmanSpec s;
    int i = 0;
    for (int b : bits) s.bits[i++] = static_cast<std::uint8_t>(b);
    for (int v : vals) s.values.push_back(static_cast<std::uint8_t>(v));
    return s;
}
}  // namespace

const HuffmanSpec& std_dc_luminance() {
    static const HuffmanSpec s = make_spec({0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0},
                                           {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    return s;
}
const HuffmanSpec& std_dc_chrominance() {
    static const HuffmanSpec s = make_spec({0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0},
                                           {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    return s;
}
const HuffmanSpec& std_ac_luminance() {
    static const HuffmanSpec s = make_spec(
        {0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d},
        {0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71,
         0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72,
         0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37,
         0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
         0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
         0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3,
         0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
         0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
         0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa});
    return s;
}
const HuffmanSpec& std_ac_chrominance() {
    static const HuffmanSpec s = make_spec(
        {0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77},
        {0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22,
         0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1,
         0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36,
         0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
         0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
         0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a,
         0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
         0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
         0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa});
    return s;
}

HuffmanSpec build_optimal_huffman(const std::array<std::uint32_t, 256>& freq_in) {
    // Annex K.2 (Figures K.1-K.4). Symbol 256 is a pseudo-symbol with frequency 1 that reserves
    // the all-ones code word.
    std::array<long, 257> freq{};
    for (int i = 0; i < 256; ++i) freq[i] = freq_in[i];
    freq[256] = 1;
    std::array<int, 257> codesize{};
    std::array<int, 257> others;
    others.fill(-1);

    for (;;) {
        int c1 = -1, c2 = -1;
        long v = 1L << 62;
        for (int i = 0; i <= 256; ++i)  // smallest non-zero frequency (largest index on ties)
            if (freq[i] && freq[i] <= v) { v = freq[i]; c1 = i; }
        v = 1L << 62;
        for (int i = 0; i <= 256; ++i)  // next smallest
            if (freq[i] && freq[i] <= v && i != c1) { v = freq[i]; c2 = i; }
        if (c2 < 0) break;
        freq[c1] += freq[c2];
        freq[c2] = 0;
        ++codesize[c1];
        while (others[c1] >= 0) { c1 = others[c1]; ++codesize[c1]; }
        others[c1] = c2;
        ++codesize[c2];
        while (others[c2] >= 0) { c2 = others[c2]; ++codesize[c2]; }
    }

    std::array<int, 33> bits{};
    for (int i = 0; i <= 256; ++i)
        if (codesize[i]) {
            if (codesize[i] > 32) throw std::runtime_error("Huffman code length overflow");
            ++bits[codesize[i]];
        }
    // Limit code lengths to 16 bits (Figure K.3).
    for (int i = 32; i > 16; --i)
        while (bits[i] > 0) {
            int j = i - 2;
            while (bits[j] == 0) --j;
            bits[i] -= 2;
            bits[i - 1] += 1;
            bits[j + 1] += 2;
            bits[j] -= 1;
        }
    int i = 16;
    while (bits[i] == 0) --i;
    bits[i] -= 1;  // remove the reserved code point

    HuffmanSpec s;
    for (int k = 1; k <= 16; ++k) s.bits[k - 1] = static_cast<std::uint8_t>(bits[k]);
    for (int len = 1; len <= 32; ++len)
        for (int sym = 0; sym < 256; ++sym)
            if (codesize[sym] == len) s.values.push_back(static_cast<std::uint8_t>(sym));
    return s;
}

HuffmanCodes make_codes(const HuffmanSpec& spec) {
    HuffmanCodes c;
    unsigned code = 0;
    std::size_t k = 0;
    for (int len = 1; len <= 16; ++len) {
        for (int n = 0; n < spec.bits[len - 1]; ++n) {
            if (k >= spec.values.size()) throw std::runtime_error("Huffman table: too few symbols");
            const auto sym = spec.values[k++];
            c.code[sym] = static_cast<std::uint16_t>(code++);
            c.length[sym] = static_cast<std::uint8_t>(len);
        }
        if (code > (1u << len)) throw std::runtime_error("Huffman table: over-subscribed");
        code <<= 1;
    }
    return c;
}

// =====================================================================================  bit writer
void BitWriter::put(std::uint32_t bits, int n) {
    acc_ = (acc_ << n) | (bits & ((1u << n) - 1));
    nbits_ += n;
    while (nbits_ >= 8) {
        const auto byte = static_cast<std::uint8_t>(acc_ >> (nbits_ - 8));
        out_.push_back(byte);
        if (byte == 0xFF) out_.push_back(0x00);  // byte stuffing
        nbits_ -= 8;
    }
    acc_ &= (1u << nbits_) - 1;
}

void BitWriter::flush() {
    if (nbits_ > 0) put(0x7F, 8 - nbits_);  // pad with 1-bits
}

}  // namespace jfs
