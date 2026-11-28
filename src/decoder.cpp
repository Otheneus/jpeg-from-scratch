// SPDX-License-Identifier: MIT
// Baseline / extended-sequential Huffman JPEG decoder.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include "jfs/jpeg.hpp"
#include "jfs/stages.hpp"

namespace jfs {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("decode_jpeg: " + msg); }

struct HuffDecoder {
    bool defined = false;
    std::array<int, 18> maxcode{};  // largest code of length l, -1 if none (index 17: sentinel)
    std::array<int, 17> valptr{};   // index into vals of the first code of length l
    std::array<int, 17> mincode{};
    std::vector<std::uint8_t> vals;
    // 9-bit lookahead: (length << 8) | symbol, 0 = needs the slow path
    std::array<std::uint16_t, 512> fast{};

    void build(const HuffmanSpec& s) {
        vals = s.values;
        int code = 0, k = 0;
        fast.fill(0);
        for (int l = 1; l <= 16; ++l) {
            const int n = s.bits[l - 1];
            if (n == 0) {
                maxcode[l] = -1;
            } else {
                valptr[l] = k;
                mincode[l] = code;
                for (int i = 0; i < n; ++i, ++code, ++k) {
                    if (k >= static_cast<int>(vals.size())) fail("bad DHT");
                    if (l <= 9) {
                        const int shift = 9 - l;
                        for (int f = code << shift; f < ((code + 1) << shift); ++f)
                            fast[f] = static_cast<std::uint16_t>((l << 8) | vals[k]);
                    }
                }
                maxcode[l] = code - 1;
            }
            code <<= 1;
        }
        maxcode[17] = 0x7FFFFFFF;
        defined = true;
    }
};

class BitReader {
public:
    BitReader(const std::uint8_t* d, std::size_t n, std::size_t pos) : d_(d), n_(n), pos_(pos) {}

    std::uint32_t peek(int nbits) {
        fill(nbits);
        return static_cast<std::uint32_t>(acc_ >> (64 - nbits));
    }
    void skip(int nbits) { acc_ <<= nbits; cnt_ -= nbits; }
    int get(int nbits) {
        if (nbits == 0) return 0;
        const int v = static_cast<int>(peek(nbits));
        skip(nbits);
        return v;
    }

    int decode(const HuffDecoder& h) {
        if (!h.defined) fail("scan uses an undefined Huffman table");
        const std::uint16_t f = h.fast[peek(9)];
        if (f) {
            skip(f >> 8);
            return f & 0xFF;
        }
        int code = static_cast<int>(peek(9));
        skip(9);
        int l = 9;
        while (l < 16 && code > h.maxcode[l]) {
            code = (code << 1) | get(1);
            ++l;
            if (h.maxcode[l] >= 0 && code <= h.maxcode[l]) break;
        }
        if (h.maxcode[l] < 0 || code > h.maxcode[l]) fail("invalid Huffman code");
        return h.vals[h.valptr[l] + code - h.mincode[l]];
    }

    /// Consume an expected RSTn marker and reset the bit buffer.
    void restart() {
        acc_ = 0;
        cnt_ = 0;
        marker_ = false;
        while (pos_ + 1 < n_ && !(d_[pos_] == 0xFF && d_[pos_ + 1] >= 0xD0 && d_[pos_ + 1] <= 0xD7)) ++pos_;
        if (pos_ + 1 >= n_) fail("missing restart marker");
        pos_ += 2;
    }

    /// Byte position of the first marker after the entropy-coded data.
    std::size_t end_of_scan() {
        std::size_t p = pos_;
        while (p + 1 < n_ && !(d_[p] == 0xFF && d_[p + 1] != 0x00 && !(d_[p + 1] >= 0xD0 && d_[p + 1] <= 0xD7))) ++p;
        return p;
    }

private:
    void fill(int nbits) {
        while (cnt_ < nbits) {
            std::uint64_t b = 0;
            if (!marker_ && pos_ < n_) {
                b = d_[pos_];
                if (b == 0xFF) {
                    const std::uint8_t nx = pos_ + 1 < n_ ? d_[pos_ + 1] : 0xD9;
                    if (nx == 0x00) pos_ += 2;  // stuffed byte
                    else { marker_ = true; b = 0; }  // hit a marker: feed zeros
                } else {
                    ++pos_;
                }
            }
            acc_ |= b << (56 - cnt_);
            cnt_ += 8;
        }
    }
    const std::uint8_t* d_;
    std::size_t n_, pos_;
    std::uint64_t acc_ = 0;
    int cnt_ = 0;
    bool marker_ = false;
};

inline int extend(int v, int t) { return v < (1 << (t - 1)) ? v - (1 << t) + 1 : v; }

struct Comp {
    int id = 0, h = 1, v = 1, tq = 0;
    int bw = 0, bh = 0;            // allocated blocks (whole MCUs)
    int width = 0, height = 0;     // true component dimensions in samples
    std::vector<std::uint8_t> plane;
    int pred = 0;
};

}  // namespace

Image decode_jpeg(const std::uint8_t* d, std::size_t n) {
    if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) fail("not a JPEG (missing SOI)");
    std::array<std::array<std::uint16_t, 64>, 4> qt{};  // zig-zag order
    std::array<bool, 4> qt_defined{};
    std::array<HuffDecoder, 4> dc_tab, ac_tab;
    std::vector<Comp> comps;
    int width = 0, height = 0, hmax = 1, vmax = 1, mcus_x = 0, mcus_y = 0;
    int restart_interval = 0;
    bool have_frame = false, done = false;
    std::size_t pos = 2;

    auto u16 = [&](std::size_t p) {
        if (p + 1 >= n) fail("truncated");
        return (d[p] << 8) | d[p + 1];
    };

    while (!done) {
        while (pos < n && d[pos] != 0xFF) ++pos;            // tolerate garbage between segments
        while (pos < n && d[pos] == 0xFF) ++pos;            // fill bytes
        if (pos >= n) fail("unexpected end of file");
        const int marker = d[pos++];
        if (marker == 0xD9) break;                          // EOI
        if (marker >= 0xD0 && marker <= 0xD7) continue;     // stray RST
        const int len = u16(pos);
        if (len < 2 || pos + len > n) fail("bad segment length");
        const std::size_t seg = pos + 2, seg_end = pos + len;

        switch (marker) {
            case 0xC0:
            case 0xC1: {  // baseline / extended sequential, Huffman
                if (d[seg] != 8) fail("only 8-bit precision is supported");
                height = u16(seg + 1);
                width = u16(seg + 3);
                const int nf = d[seg + 5];
                if (width == 0 || height == 0) fail("zero-sized image (DNL not supported)");
                if (nf != 1 && nf != 3) fail("only 1- or 3-component images are supported");
                comps.assign(nf, {});
                for (int i = 0; i < nf; ++i) {
                    comps[i].id = d[seg + 6 + 3 * i];
                    comps[i].h = d[seg + 7 + 3 * i] >> 4;
                    comps[i].v = d[seg + 7 + 3 * i] & 15;
                    comps[i].tq = d[seg + 8 + 3 * i] & 3;
                    if (comps[i].h < 1 || comps[i].h > 4 || comps[i].v < 1 || comps[i].v > 4) fail("bad sampling factors");
                    hmax = std::max(hmax, comps[i].h);
                    vmax = std::max(vmax, comps[i].v);
                }
                mcus_x = (width + 8 * hmax - 1) / (8 * hmax);
                mcus_y = (height + 8 * vmax - 1) / (8 * vmax);
                for (auto& c : comps) {
                    c.bw = mcus_x * c.h;
                    c.bh = mcus_y * c.v;
                    c.width = (width * c.h + hmax - 1) / hmax;
                    c.height = (height * c.v + vmax - 1) / vmax;
                    c.plane.assign(static_cast<std::size_t>(c.bw) * 8 * c.bh * 8, 0);
                }
                have_frame = true;
                break;
            }
            case 0xC2: case 0xC3: case 0xC5: case 0xC6: case 0xC7: case 0xC9: case 0xCA: case 0xCB:
            case 0xCD: case 0xCE: case 0xCF:
                fail("progressive, lossless, hierarchical and arithmetic-coded JPEGs are not supported");
            case 0xC4: {  // DHT
                std::size_t p = seg;
                while (p < seg_end) {
                    const int tc = d[p] >> 4, th = d[p] & 15;
                    if (tc > 1 || th > 3) fail("bad DHT class/id");
                    HuffmanSpec s;
                    int total = 0;
                    for (int i = 0; i < 16; ++i) total += s.bits[i] = d[p + 1 + i];
                    if (p + 17 + total > seg_end) fail("truncated DHT");
                    s.values.assign(d + p + 17, d + p + 17 + total);
                    (tc == 0 ? dc_tab : ac_tab)[th].build(s);
                    p += 17 + total;
                }
                break;
            }
            case 0xDB: {  // DQT
                std::size_t p = seg;
                while (p < seg_end) {
                    const int pq = d[p] >> 4, tq = d[p] & 15;
                    if (tq > 3 || pq > 1) fail("bad DQT");
                    for (int k = 0; k < 64; ++k)
                        qt[tq][k] = pq ? static_cast<std::uint16_t>(u16(p + 1 + 2 * k)) : d[p + 1 + k];
                    qt_defined[tq] = true;
                    p += 1 + (pq ? 128 : 64);
                }
                break;
            }
            case 0xDD:  // DRI
                restart_interval = u16(seg);
                break;
            case 0xDA: {  // SOS
                if (!have_frame) fail("SOS before SOF");
                const int ns = d[seg];
                if (ns < 1 || ns > 4) fail("bad SOS");
                std::vector<Comp*> sc;
                std::vector<int> td, ta;
                for (int i = 0; i < ns; ++i) {
                    const int id = d[seg + 1 + 2 * i];
                    auto it = std::find_if(comps.begin(), comps.end(), [&](const Comp& c) { return c.id == id; });
                    if (it == comps.end()) fail("SOS references unknown component");
                    sc.push_back(&*it);
                    td.push_back(d[seg + 2 + 2 * i] >> 4);
                    ta.push_back(d[seg + 2 + 2 * i] & 15);
                    if (td.back() > 3 || ta.back() > 3) fail("bad table id");
                    if (!qt_defined[it->tq]) fail("missing quantisation table");
                }
                const int ss = d[seg + 1 + 2 * ns], se = d[seg + 2 + 2 * ns];
                if (ss != 0 || se != 63) fail("spectral selection is not sequential");

                BitReader br(d, n, seg_end);
                for (auto* c : sc) c->pred = 0;
                auto decode_block = [&](Comp& c, int si, int bx, int by) {
                    std::array<int, 64> zz{};
                    const int t = br.decode(dc_tab[td[si]]);
                    if (t > 11) fail("bad DC category");
                    c.pred += t ? extend(br.get(t), t) : 0;
                    zz[0] = c.pred;
                    for (int k = 1; k < 64;) {
                        const int rs = br.decode(ac_tab[ta[si]]);
                        const int r = rs >> 4, s = rs & 15;
                        if (s == 0) {
                            if (r != 15) break;  // EOB
                            k += 16;
                            continue;
                        }
                        k += r;
                        if (k > 63) fail("AC coefficient index out of range");
                        zz[k++] = extend(br.get(s), s);
                    }
                    float coef[64], pix[64];
                    const auto& q = qt[c.tq];
                    for (int k = 0; k < 64; ++k) coef[kZigzagToNatural[k]] = static_cast<float>(zz[k] * q[k]);
                    idct_8x8(coef, pix);
                    if (bx >= c.bw || by >= c.bh) return;  // block outside the allocated plane
                    const int stride = c.bw * 8;
                    std::uint8_t* dst = c.plane.data() + static_cast<std::size_t>(by) * 8 * stride + bx * 8;
                    for (int y = 0; y < 8; ++y)
                        for (int x = 0; x < 8; ++x)
                            dst[static_cast<std::size_t>(y) * stride + x] =
                                static_cast<std::uint8_t>(std::clamp(std::lround(pix[y * 8 + x] + 128.0f), 0L, 255L));
                };

                int units_done = 0;
                auto maybe_restart = [&]() {
                    if (restart_interval > 0 && units_done > 0 && units_done % restart_interval == 0) {
                        br.restart();
                        for (auto* c : sc) c->pred = 0;
                    }
                };
                if (ns == 1) {  // non-interleaved: one block per MCU, component's own block grid
                    Comp& c = *sc[0];
                    const int nbx = (c.width + 7) / 8, nby = (c.height + 7) / 8;
                    for (int by = 0; by < nby; ++by)
                        for (int bx = 0; bx < nbx; ++bx) {
                            maybe_restart();
                            decode_block(c, 0, bx, by);
                            ++units_done;
                        }
                } else {
                    for (int my = 0; my < mcus_y; ++my)
                        for (int mx = 0; mx < mcus_x; ++mx) {
                            maybe_restart();
                            for (int si = 0; si < ns; ++si) {
                                Comp& c = *sc[si];
                                for (int v = 0; v < c.v; ++v)
                                    for (int h = 0; h < c.h; ++h) decode_block(c, si, mx * c.h + h, my * c.v + v);
                            }
                            ++units_done;
                        }
                }
                pos = br.end_of_scan();
                continue;  // pos already points at the next marker
            }
            default:
                break;  // APPn, COM, DNL... skipped
        }
        pos = seg_end;
    }
    if (!have_frame) fail("no frame header");

    // ------------------------------------------------------------------ upsampling + colour conversion
    Image img(width, height, static_cast<int>(comps.size()));
    // Centred bilinear upsampling (for 2x this is libjpeg's "fancy" triangle filter: weights 3/4, 1/4).
    auto sample = [&](const Comp& c, int x, int y) -> float {
        const int stride = c.bw * 8;
        if (c.h == hmax && c.v == vmax) return c.plane[static_cast<std::size_t>(y) * stride + x];
        const float fx = static_cast<float>(c.h) / hmax, fy = static_cast<float>(c.v) / vmax;
        const float sx = std::clamp((x + 0.5f) * fx - 0.5f, 0.0f, static_cast<float>(c.width - 1));
        const float sy = std::clamp((y + 0.5f) * fy - 0.5f, 0.0f, static_cast<float>(c.height - 1));
        const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
        const int x1 = std::min(x0 + 1, c.width - 1), y1 = std::min(y0 + 1, c.height - 1);
        const float ax = sx - x0, ay = sy - y0;
        auto at = [&](int xx, int yy) { return static_cast<float>(c.plane[static_cast<std::size_t>(yy) * stride + xx]); };
        const float top = at(x0, y0) + ax * (at(x1, y0) - at(x0, y0));
        const float bot = at(x0, y1) + ax * (at(x1, y1) - at(x0, y1));
        return top + ay * (bot - top);
    };
    auto to_u8 = [](float v) { return static_cast<std::uint8_t>(std::clamp(std::lround(v), 0L, 255L)); };

#pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        std::uint8_t* row = img.row(y);
        for (int x = 0; x < width; ++x) {
            if (comps.size() == 1) {
                row[x] = static_cast<std::uint8_t>(sample(comps[0], x, y));
            } else {
                float r, g, b;
                ycbcr_to_rgb(sample(comps[0], x, y), sample(comps[1], x, y), sample(comps[2], x, y), r, g, b);
                row[3 * x] = to_u8(r);
                row[3 * x + 1] = to_u8(g);
                row[3 * x + 2] = to_u8(b);
            }
        }
    }
    return img;
}

}  // namespace jfs
