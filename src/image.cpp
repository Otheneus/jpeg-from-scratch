// SPDX-License-Identifier: MIT
#include "jfs/image.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>

namespace jfs {

namespace {
int read_header_int(std::istream& in) {
    for (;;) {
        const int c = in.peek();
        if (c == '#') {
            std::string line;
            std::getline(in, line);
        } else if (std::isspace(c)) {
            in.get();
        } else {
            break;
        }
    }
    int v = -1;
    in >> v;
    return v;
}
}  // namespace

Image read_pnm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string magic;
    in >> magic;
    int ch = magic == "P6" ? 3 : magic == "P5" ? 1 : 0;
    if (!ch) throw std::runtime_error(path + ": expected binary PPM (P6) or PGM (P5)");
    const int w = read_header_int(in), h = read_header_int(in), maxval = read_header_int(in);
    in.get();
    if (w <= 0 || h <= 0 || maxval != 255) throw std::runtime_error(path + ": unsupported header (need maxval 255)");
    Image img(w, h, ch);
    in.read(reinterpret_cast<char*>(img.px.data()), static_cast<std::streamsize>(img.px.size()));
    if (!in) throw std::runtime_error(path + ": truncated");
    return img;
}

void write_pnm(const std::string& path, const Image& img) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out << (img.channels == 3 ? "P6\n" : "P5\n") << img.width << ' ' << img.height << "\n255\n";
    out.write(reinterpret_cast<const char*>(img.px.data()), static_cast<std::streamsize>(img.px.size()));
}

std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

void write_file(const std::string& path, const std::vector<std::uint8_t>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

double psnr(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels)
        throw std::invalid_argument("psnr: image shapes differ");
    double se = 0;
    for (std::size_t i = 0; i < a.px.size(); ++i) {
        const double d = static_cast<double>(a.px[i]) - b.px[i];
        se += d * d;
    }
    if (se == 0) return std::numeric_limits<double>::infinity();
    return 10.0 * std::log10(255.0 * 255.0 * a.px.size() / se);
}

int max_abs_diff(const Image& a, const Image& b) {
    if (a.px.size() != b.px.size()) throw std::invalid_argument("max_abs_diff: size mismatch");
    int m = 0;
    for (std::size_t i = 0; i < a.px.size(); ++i) m = std::max(m, std::abs(int(a.px[i]) - int(b.px[i])));
    return m;
}

Image make_test_image(int width, int height, int channels, std::uint32_t seed) {
    Image img(width, height, channels);
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 6.0f);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const float u = static_cast<float>(x) / std::max(1, width - 1), v = static_cast<float>(y) / std::max(1, height - 1);
            const bool disc = (u - 0.5f) * (u - 0.5f) + (v - 0.5f) * (v - 0.5f) < 0.08f;
            const float tex = 30.0f * std::sin(30.0f * u) * std::cos(20.0f * v);
            float rgb[3] = {200 * u + tex, 180 * v + (disc ? 60.f : 0.f), 120 + 100 * (u - v) - tex};
            for (int c = 0; c < channels; ++c) {
                const float val = channels == 1 ? (rgb[0] + rgb[1] + rgb[2]) / 3 : rgb[c];
                img.row(y)[x * channels + c] = static_cast<std::uint8_t>(std::clamp(val + noise(rng), 0.0f, 255.0f));
            }
        }
    return img;
}

}  // namespace jfs
