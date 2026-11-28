// SPDX-License-Identifier: MIT
// Cross-checks against libjpeg(-turbo): our files must be accepted by a strict, standard decoder,
// and our decoder must handle files produced by libjpeg.
#include <gtest/gtest.h>

#include "jfs/jpeg.hpp"
#include "libjpeg_wrap.hpp"

using namespace jfs;
using ref::libjpeg_decode;
using ref::libjpeg_encode;

TEST(Libjpeg, DecodesOurFilesWithoutWarnings) {
    for (auto [w, h] : std::vector<std::pair<int, int>>{{1, 1}, {13, 7}, {64, 48}, {257, 129}})
        for (int ch : {1, 3})
            for (auto ss : {Subsampling::S444, Subsampling::S422, Subsampling::S420})
                for (bool opt : {false, true})
                    for (int rst : {0, 2}) {
                        const Image img = make_test_image(w, h, ch);
                        EncodeOptions o;
                        o.quality = 80;
                        o.subsampling = ss;
                        o.optimize_huffman = opt;
                        o.restart_interval = rst;
                        const auto j = encode_jpeg(img, o);
                        Image theirs;
                        ASSERT_NO_THROW(theirs = libjpeg_decode(j)) << w << "x" << h << " ch=" << ch;
                        EXPECT_EQ(theirs.width, w);
                        EXPECT_EQ(theirs.height, h);
                        EXPECT_EQ(theirs.channels, ch);
                        // Same coefficients, so our decoder and libjpeg's should agree closely (they
                        // differ only in IDCT arithmetic and chroma upsampling rounding).
                        const Image ours = decode_jpeg(j);
                        EXPECT_GT(psnr(ours, theirs), 40.0) << w << "x" << h << " ch=" << ch;
                    }
}

TEST(Libjpeg, OurDecoderReadsLibjpegFiles) {
    const Image img = make_test_image(301, 199, 3);
    for (auto ss : {Subsampling::S444, Subsampling::S422, Subsampling::S420})
        for (bool opt : {false, true})
            for (int rst : {0, 5}) {
                ref::LibjpegOptions o;
                o.quality = 85;
                o.subsampling = ss;
                o.optimize_huffman = opt;
                o.restart_interval = rst;
                const auto j = libjpeg_encode(img, o);
                const Image theirs = libjpeg_decode(j);
                const Image ours = decode_jpeg(j);
                ASSERT_EQ(ours.width, img.width);
                EXPECT_GT(psnr(ours, theirs), 40.0);
                EXPECT_LE(max_abs_diff(ours, theirs), 12);
            }
}

TEST(Libjpeg, SameRateDistortionAsLibjpeg) {
    // Same quantisation tables => quality within a fraction of a dB and size within a few percent.
    for (auto [w, h] : std::vector<std::pair<int, int>>{{8, 8}, {33, 65}, {96, 80}, {256, 192}})
        for (auto ss : {Subsampling::S444, Subsampling::S420})
            for (int q : {30, 75, 95}) {
                const Image img = make_test_image(w, h, 3);
                EncodeOptions o;
                o.quality = q;
                o.subsampling = ss;
                ref::LibjpegOptions lo;
                lo.quality = q;
                lo.subsampling = ss;
                const auto a = encode_jpeg(img, o), b = libjpeg_encode(img, lo);
                EXPECT_NEAR(psnr(libjpeg_decode(a), img), psnr(libjpeg_decode(b), img), 0.5) << w << "x" << h << " q" << q;
                if (w * h >= 96 * 80) EXPECT_NEAR(double(a.size()) / b.size(), 1.0, 0.05) << w << "x" << h << " q" << q;
            }
}

TEST(Libjpeg, Grayscale) {
    const Image img = make_test_image(77, 55, 1);
    const auto j = libjpeg_encode(img, {});
    EXPECT_GT(psnr(decode_jpeg(j), libjpeg_decode(j)), 45.0);
}

TEST(Libjpeg, SameQuantTablesAsLibjpeg) {
    // At equal quality our DQT segments must be byte-identical to libjpeg's.
    const Image img = make_test_image(32, 32, 3);
    for (int q : {10, 50, 75, 95}) {
        auto extract = [](const std::vector<std::uint8_t>& j) {
            std::vector<std::uint8_t> dqt;
            for (std::size_t i = 0; i + 3 < j.size(); ++i)
                if (j[i] == 0xFF && j[i + 1] == 0xDB) {
                    const int len = (j[i + 2] << 8) | j[i + 3];
                    dqt.insert(dqt.end(), j.begin() + i, j.begin() + i + 2 + len);
                }
            return dqt;
        };
        ref::LibjpegOptions lo;
        lo.quality = q;
        EXPECT_EQ(extract(encode_jpeg(img, {q})), extract(libjpeg_encode(img, lo))) << "q=" << q;
    }
}
