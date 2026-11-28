// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <set>

#include "jfs/stages.hpp"

using namespace jfs;

// ------------------------------------------------------------------ colour
TEST(Color, KnownValues) {
    float y, cb, cr;
    rgb_to_ycbcr(255, 255, 255, y, cb, cr);
    EXPECT_NEAR(y, 255, 1e-3);
    EXPECT_NEAR(cb, 128, 1e-3);
    EXPECT_NEAR(cr, 128, 1e-3);
    rgb_to_ycbcr(255, 0, 0, y, cb, cr);
    EXPECT_NEAR(y, 76.245, 1e-3);
    EXPECT_NEAR(cr, 255.5, 1e-3);
}

TEST(Color, RoundTripWithinRounding) {
    std::mt19937 rng(3);
    for (int i = 0; i < 10000; ++i) {
        const float r = rng() % 256, g = rng() % 256, b = rng() % 256;
        float y, cb, cr, r2, g2, b2;
        rgb_to_ycbcr(r, g, b, y, cb, cr);
        ycbcr_to_rgb(y, cb, cr, r2, g2, b2);
        EXPECT_NEAR(r2, r, 1e-2);
        EXPECT_NEAR(g2, g, 1e-2);
        EXPECT_NEAR(b2, b, 1e-2);
    }
}

// ------------------------------------------------------------------ DCT
TEST(Dct, SeparableMatchesReferenceFormula) {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> d(-128, 127);
    for (int t = 0; t < 50; ++t) {
        float in[64], a[64], b[64];
        for (float& v : in) v = d(rng);
        fdct_8x8_reference(in, a);
        fdct_8x8(in, b);
        for (int i = 0; i < 64; ++i) EXPECT_NEAR(a[i], b[i], 2e-3) << i;
    }
}

TEST(Dct, ConstantBlockHasOnlyDc) {
    float in[64], out[64];
    std::fill(in, in + 64, 10.0f);
    fdct_8x8(in, out);
    EXPECT_NEAR(out[0], 80.0f, 1e-4);  // DC = 8 * mean with JPEG scaling
    for (int i = 1; i < 64; ++i) EXPECT_NEAR(out[i], 0.0f, 1e-4);
}

TEST(Dct, InverseRoundTrip) {
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> d(-128, 127);
    float in[64], f[64], back[64];
    for (float& v : in) v = d(rng);
    fdct_8x8(in, f);
    idct_8x8(f, back);
    for (int i = 0; i < 64; ++i) EXPECT_NEAR(back[i], in[i], 1e-3);
}

TEST(Dct, Orthonormal_EnergyPreserved) {  // Parseval: sum f^2 == sum F^2
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> d(-128, 127);
    float in[64], f[64];
    for (float& v : in) v = d(rng);
    fdct_8x8(in, f);
    double e1 = 0, e2 = 0;
    for (int i = 0; i < 64; ++i) { e1 += in[i] * in[i]; e2 += f[i] * f[i]; }
    EXPECT_NEAR(e1, e2, e1 * 1e-5);
}

TEST(Dct, SingleBasisFunction) {
    // An image equal to one cosine basis function transforms to a single coefficient.
    const double pi = 3.14159265358979323846;
    float in[64], out[64];
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) in[y * 8 + x] = static_cast<float>(50 * std::cos((2 * x + 1) * 3 * pi / 16) * std::cos((2 * y + 1) * 2 * pi / 16));
    fdct_8x8(in, out);
    for (int i = 0; i < 64; ++i) {
        if (i == 2 * 8 + 3) EXPECT_GT(std::abs(out[i]), 100.0f);
        else EXPECT_NEAR(out[i], 0.0f, 1e-3) << i;
    }
}

// ------------------------------------------------------------------ quantisation, zig-zag
TEST(Quant, LibjpegQualityScaling) {
    EXPECT_EQ(scale_quant_table(kStdLuminanceQuant, 50)[0], 16);           // q50 == Annex K table
    EXPECT_EQ(scale_quant_table(kStdLuminanceQuant, 50)[63], 99);
    for (auto v : scale_quant_table(kStdLuminanceQuant, 100)) EXPECT_EQ(v, 1);
    EXPECT_EQ(scale_quant_table(kStdLuminanceQuant, 75)[0], 8);            // (16*50+50)/100
    EXPECT_EQ(scale_quant_table(kStdLuminanceQuant, 10)[0], 80);           // scale 500
    for (auto v : scale_quant_table(kStdChrominanceQuant, 1)) EXPECT_EQ(v, 255);  // clamped for baseline
}

TEST(Zigzag, IsPermutationAndStartsCorrectly) {
    std::set<int> s(kZigzagToNatural.begin(), kZigzagToNatural.end());
    EXPECT_EQ(s.size(), 64u);
    EXPECT_EQ(*s.begin(), 0);
    EXPECT_EQ(*s.rbegin(), 63);
    const int first[] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24};
    for (int i = 0; i < 10; ++i) EXPECT_EQ(kZigzagToNatural[i], first[i]);
    // consecutive entries are always neighbours (8-connected) in the 8x8 grid
    for (int i = 1; i < 64; ++i) {
        const int a = kZigzagToNatural[i - 1], b = kZigzagToNatural[i];
        EXPECT_LE(std::abs(a % 8 - b % 8), 1);
        EXPECT_LE(std::abs(a / 8 - b / 8), 1);
    }
}

// ------------------------------------------------------------------ Huffman
namespace {
double kraft_sum(const HuffmanSpec& s) {
    double k = 0;
    for (int l = 1; l <= 16; ++l) k += s.bits[l - 1] * std::ldexp(1.0, -l);
    return k;
}
bool is_prefix_free(const HuffmanSpec& s) {
    const auto c = make_codes(s);
    for (auto a : s.values)
        for (auto b : s.values) {
            if (a == b || c.length[a] > c.length[b]) continue;
            if ((c.code[b] >> (c.length[b] - c.length[a])) == c.code[a]) return false;
        }
    return true;
}
}  // namespace

TEST(Huffman, StandardTablesAreValid) {
    for (const HuffmanSpec* s : {&std_dc_luminance(), &std_ac_luminance(), &std_dc_chrominance(), &std_ac_chrominance()}) {
        int total = 0;
        for (auto b : s->bits) total += b;
        EXPECT_EQ(total, static_cast<int>(s->values.size()));
        EXPECT_LT(kraft_sum(*s), 1.0);  // no all-ones code word
        EXPECT_TRUE(is_prefix_free(*s));
    }
    EXPECT_EQ(std_ac_luminance().values.size(), 162u);
    EXPECT_EQ(std_ac_chrominance().values.size(), 162u);
}

TEST(Huffman, OptimalTableIsValidAndCompact) {
    std::array<std::uint32_t, 256> freq{};
    freq[0] = 1000; freq[1] = 500; freq[2] = 250; freq[3] = 125; freq[4] = 1;
    const auto s = build_optimal_huffman(freq);
    EXPECT_EQ(s.values.size(), 5u);
    EXPECT_LT(kraft_sum(s), 1.0);
    EXPECT_TRUE(is_prefix_free(s));
    const auto c = make_codes(s);
    EXPECT_EQ(c.length[0], 1);  // most frequent symbol gets the shortest code
    EXPECT_LE(c.length[0], c.length[1]);
    EXPECT_LE(c.length[1], c.length[2]);
}

TEST(Huffman, LengthLimitedTo16Bits) {
    // Fibonacci frequencies produce a maximally skewed tree (depth ~ number of symbols).
    std::array<std::uint32_t, 256> freq{};
    std::uint32_t a = 1, b = 1;
    for (int i = 0; i < 30; ++i) { freq[i] = a; const auto t = a + b; a = b; b = t; }
    const auto s = build_optimal_huffman(freq);
    EXPECT_EQ(s.values.size(), 30u);
    EXPECT_LT(kraft_sum(s), 1.0);
    EXPECT_TRUE(is_prefix_free(s));
}

TEST(Huffman, SingleSymbol) {
    std::array<std::uint32_t, 256> freq{};
    freq[7] = 42;
    const auto s = build_optimal_huffman(freq);
    ASSERT_EQ(s.values.size(), 1u);
    EXPECT_EQ(make_codes(s).length[7], 1);  // reserved all-ones code forces a 1-bit code "0"
}

TEST(Magnitude, Categories) {
    EXPECT_EQ(magnitude_category(0), 0);
    EXPECT_EQ(magnitude_category(1), 1);
    EXPECT_EQ(magnitude_category(-1), 1);
    EXPECT_EQ(magnitude_category(2), 2);
    EXPECT_EQ(magnitude_category(-3), 2);
    EXPECT_EQ(magnitude_category(4), 3);
    EXPECT_EQ(magnitude_category(1023), 10);
    EXPECT_EQ(magnitude_category(-2047), 11);
}

TEST(BitWriter, StuffsFFAndPadsWithOnes) {
    std::vector<std::uint8_t> out;
    BitWriter bw(out);
    bw.put(0xFF, 8);
    bw.put(0x1, 1);
    bw.flush();
    // 0xFF 0x00 (stuffed), then "1" + seven padding 1-bits = 0xFF, which must be stuffed too.
    const std::vector<std::uint8_t> expected = {0xFF, 0x00, 0xFF, 0x00};
    EXPECT_EQ(out, expected);
}

TEST(BitWriter, PacksMsbFirst) {
    std::vector<std::uint8_t> out;
    BitWriter bw(out);
    bw.put(0b101, 3);
    bw.put(0b00110, 5);
    bw.put(0b1, 1);
    bw.flush();
    const std::vector<std::uint8_t> expected = {0b10100110, 0b11111111, 0x00};
    EXPECT_EQ(out, expected);
}
