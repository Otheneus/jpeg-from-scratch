// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cstring>

#include "jfs/jpeg.hpp"

using namespace jfs;

namespace {
bool has_marker(const std::vector<std::uint8_t>& j, int m) {
    for (std::size_t i = 0; i + 1 < j.size(); ++i)
        if (j[i] == 0xFF && j[i + 1] == m) return true;
    return false;
}
}  // namespace

TEST(Codec, FileStructure) {
    const auto j = encode_jpeg(make_test_image(40, 24, 3));
    ASSERT_GT(j.size(), 20u);
    EXPECT_EQ(j[0], 0xFF);
    EXPECT_EQ(j[1], 0xD8);  // SOI
    EXPECT_EQ(j[2], 0xFF);
    EXPECT_EQ(j[3], 0xE0);  // APP0
    EXPECT_EQ(std::memcmp(&j[6], "JFIF\0", 5), 0);
    EXPECT_EQ(j[j.size() - 2], 0xFF);
    EXPECT_EQ(j[j.size() - 1], 0xD9);  // EOI
    for (int m : {0xDB, 0xC0, 0xC4, 0xDA}) EXPECT_TRUE(has_marker(j, m)) << std::hex << m;
}

TEST(Codec, RoundTripQuality) {
    const Image img = make_test_image(96, 80, 3);
    const double p100 = psnr(decode_jpeg(encode_jpeg(img, {100, Subsampling::S444})), img);
    const double p90 = psnr(decode_jpeg(encode_jpeg(img, {90, Subsampling::S444})), img);
    const double p50 = psnr(decode_jpeg(encode_jpeg(img, {50, Subsampling::S420})), img);
    // The test image contains Gaussian noise (sigma 6), which caps the achievable PSNR at mid qualities.
    EXPECT_GT(p100, 48.0);
    EXPECT_GT(p90, 31.0);
    EXPECT_GT(p50, 26.0);
    EXPECT_GT(p100, p90);
    EXPECT_GT(p90, p50);
}

TEST(Codec, HigherQualityGivesLargerFiles) {
    const Image img = make_test_image(128, 128, 3);
    std::size_t prev = 0;
    for (int q : {10, 30, 50, 75, 90, 100}) {
        const auto sz = encode_jpeg(img, {q}).size();
        EXPECT_GT(sz, prev) << "q=" << q;
        prev = sz;
    }
}

TEST(Codec, OddSizesAllSubsamplings) {
    for (auto [w, h] : std::vector<std::pair<int, int>>{{1, 1}, {7, 3}, {8, 8}, {9, 17}, {16, 16}, {33, 65}, {100, 1}}) {
        const Image img = make_test_image(w, h, 3);
        for (auto ss : {Subsampling::S444, Subsampling::S422, Subsampling::S420}) {
            EncodeOptions o;
            o.quality = 95;
            o.subsampling = ss;
            const Image out = decode_jpeg(encode_jpeg(img, o));
            ASSERT_EQ(out.width, w);
            ASSERT_EQ(out.height, h);
            ASSERT_EQ(out.channels, 3);
            // Tiny, noisy, saturated images lose a lot to chroma subsampling (libjpeg scores the same,
            // see test_libjpeg.cpp), so the bar is lower for subsampled modes.
            EXPECT_GT(psnr(out, img), ss == Subsampling::S444 ? 30.0 : 15.0) << w << "x" << h;
        }
    }
}

TEST(Codec, Grayscale) {
    const Image img = make_test_image(50, 37, 1);
    const Image out = decode_jpeg(encode_jpeg(img, {90}));
    EXPECT_EQ(out.channels, 1);
    EXPECT_GT(psnr(out, img), 35.0);
}

TEST(Codec, OptimizedHuffmanIsSmallerAndDecodesIdentically) {
    const Image img = make_test_image(200, 150, 3);
    EncodeOptions a, b;
    b.optimize_huffman = true;
    const auto ja = encode_jpeg(img, a), jb = encode_jpeg(img, b);
    EXPECT_LT(jb.size(), ja.size());
    // Huffman coding is lossless: same coefficients, so identical pixels.
    EXPECT_EQ(max_abs_diff(decode_jpeg(ja), decode_jpeg(jb)), 0);
}

TEST(Codec, RestartMarkers) {
    const Image img = make_test_image(120, 90, 3);
    EncodeOptions a, b;
    b.restart_interval = 3;
    const auto ja = encode_jpeg(img, a), jb = encode_jpeg(img, b);
    EXPECT_TRUE(has_marker(jb, 0xDD));
    EXPECT_TRUE(has_marker(jb, 0xD0));
    EXPECT_EQ(max_abs_diff(decode_jpeg(ja), decode_jpeg(jb)), 0);
}

TEST(Codec, ParallelOutputIsByteIdenticalToSerial) {
    const Image img = make_test_image(333, 222, 3);
    for (bool opt : {false, true}) {
        EncodeOptions s, p;
        s.parallel = false;
        p.parallel = true;
        s.optimize_huffman = p.optimize_huffman = opt;
        EXPECT_EQ(encode_jpeg(img, s), encode_jpeg(img, p));
    }
}

TEST(Codec, StatsAreFilled) {
    EncodeStats st;
    encode_jpeg(make_test_image(64, 64, 3), {}, &st);
    EXPECT_GE(st.color_ms, 0);
    EXPECT_GT(st.total_ms(), 0);
}

TEST(Decoder, RejectsGarbage) {
    std::vector<std::uint8_t> junk = {1, 2, 3, 4, 5};
    EXPECT_THROW(decode_jpeg(junk), std::runtime_error);
    std::vector<std::uint8_t> truncated = encode_jpeg(make_test_image(16, 16, 3));
    truncated.resize(30);
    EXPECT_THROW(decode_jpeg(truncated), std::runtime_error);
}

TEST(Decoder, RejectsProgressive) {
    auto j = encode_jpeg(make_test_image(16, 16, 3));
    for (std::size_t i = 0; i + 1 < j.size(); ++i)
        if (j[i] == 0xFF && j[i + 1] == 0xC0) { j[i + 1] = 0xC2; break; }
    EXPECT_THROW(decode_jpeg(j), std::runtime_error);
}

TEST(Encoder, RejectsBadInput) {
    EXPECT_THROW(encode_jpeg(Image(0, 5, 3)), std::invalid_argument);
    EXPECT_THROW(encode_jpeg(Image(4, 4, 2)), std::invalid_argument);
}
