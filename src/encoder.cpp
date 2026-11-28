// SPDX-License-Identifier: MIT
// Baseline JPEG encoder. Pipeline:
//   RGB -> YCbCr (float) -> edge padding + chroma downsampling -> per 8x8 block: level shift, FDCT,
//   quantisation, zig-zag -> DC differencing + run-length/category coding -> Huffman -> JFIF file.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "jfs/jpeg.hpp"
#include "jfs/stages.hpp"

namespace jfs {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Component {
    int id = 0;
    int h = 1, v = 1;     // sampling factors
    int tq = 0;           // quantisation table index
    int td = 0, ta = 0;   // DC / AC Huffman table index
    int bw = 0, bh = 0;   // size in blocks (padded to whole MCUs)
    // Raw arrays (not std::vector) so the memory is not zero-filled by one thread: pages are first
    // touched inside the parallel loops, which matters for multi-threaded scaling.
    std::unique_ptr<float[]> plane;          // bw*8 x bh*8 samples
    std::unique_ptr<std::int16_t[]> coef;    // bw*bh blocks of 64 quantised coefficients, zig-zag order
};

void put_u16(std::vector<std::uint8_t>& o, int v) {
    o.push_back(static_cast<std::uint8_t>(v >> 8));
    o.push_back(static_cast<std::uint8_t>(v & 0xFF));
}
void put_marker(std::vector<std::uint8_t>& o, int m) {
    o.push_back(0xFF);
    o.push_back(static_cast<std::uint8_t>(m));
}

void write_dht(std::vector<std::uint8_t>& o, int tc, int th, const HuffmanSpec& s) {
    put_marker(o, 0xC4);
    put_u16(o, 2 + 1 + 16 + static_cast<int>(s.values.size()));
    o.push_back(static_cast<std::uint8_t>((tc << 4) | th));
    for (auto b : s.bits) o.push_back(b);
    for (auto v : s.values) o.push_back(v);
}

/// Calls `emit(dc_table, ac_table, run_size_symbol...)` style visitor over all symbols of one block.
/// Used both for gathering statistics and for the actual encoding.
template <typename DcSym, typename AcSym>
void visit_block(const std::int16_t* zz, int& pred, DcSym&& dc_sym, AcSym&& ac_sym) {
    const int diff = zz[0] - pred;
    pred = zz[0];
    const int dcat = magnitude_category(diff);
    dc_sym(dcat, diff);
    int run = 0;
    for (int k = 1; k < 64; ++k) {
        const int c = zz[k];
        if (c == 0) { ++run; continue; }
        while (run > 15) { ac_sym(0xF0, 0, 0); run -= 16; }  // ZRL
        const int cat = magnitude_category(c);
        ac_sym((run << 4) | cat, cat, c);
        run = 0;
    }
    if (run > 0) ac_sym(0x00, 0, 0);  // EOB
}

/// Low `cat` bits representing value v (one's-complement style for negatives, as JPEG specifies).
inline std::uint32_t magnitude_bits(int v, int cat) {
    return static_cast<std::uint32_t>(v < 0 ? v + (1 << cat) - 1 : v);
}

}  // namespace

std::vector<std::uint8_t> encode_jpeg(const Image& img, const EncodeOptions& opt, EncodeStats* stats) {
    if (img.width <= 0 || img.height <= 0 || img.width > 65535 || img.height > 65535)
        throw std::invalid_argument("encode_jpeg: image size must be 1..65535");
    if (img.channels != 1 && img.channels != 3) throw std::invalid_argument("encode_jpeg: need 1 or 3 channels");
    const bool color = img.channels == 3;
    const bool par = opt.parallel;
    (void)par;
    EncodeStats st;

    // ------------------------------------------------------------------ component layout
    std::vector<Component> comps(color ? 3 : 1);
    comps[0].id = 1;
    if (color) {
        comps[0].h = opt.subsampling == Subsampling::S444 ? 1 : 2;
        comps[0].v = opt.subsampling == Subsampling::S420 ? 2 : 1;
        for (int c = 1; c < 3; ++c) {
            comps[c].id = c + 1;
            comps[c].tq = comps[c].td = comps[c].ta = 1;
        }
    }
    const int hmax = comps[0].h, vmax = comps[0].v;
    const int mcu_w = 8 * hmax, mcu_h = 8 * vmax;
    const int mcus_x = (img.width + mcu_w - 1) / mcu_w, mcus_y = (img.height + mcu_h - 1) / mcu_h;
    const int pw = mcus_x * mcu_w, ph = mcus_y * mcu_h;  // padded full-resolution size
    for (auto& c : comps) {
        c.bw = mcus_x * c.h;
        c.bh = mcus_y * c.v;
        c.plane.reset(new float[static_cast<std::size_t>(c.bw) * 8 * c.bh * 8]);
        c.coef.reset(new std::int16_t[static_cast<std::size_t>(c.bw) * c.bh * 64]);
    }

    // ------------------------------------------------------------------ colour conversion + downsampling
    // One fused pass: each iteration handles one chroma row, i.e. vmax luma rows. Luma is stored at full
    // resolution; Cb/Cr are averaged over hmax x vmax pixels directly, so no full-resolution chroma
    // planes are ever materialised. Edges are padded by replicating the last column/row (as libjpeg does).
    auto t0 = Clock::now();
    {
        float* Y = comps[0].plane.get();
        const int cw = color ? comps[1].bw * 8 : 0;
        const float norm = 1.0f / (hmax * vmax);
        const int groups = ph / vmax;
#pragma omp parallel for schedule(dynamic, 4) if (par)
        for (int g = 0; g < groups; ++g) {
            if (!color) {
                const std::uint8_t* src = img.row(std::min(g, img.height - 1));
                float* dst = Y + static_cast<std::size_t>(g) * pw;
                for (int x = 0; x < pw; ++x) dst[x] = src[std::min(x, img.width - 1)];
                continue;
            }
            float* cb_row = comps[1].plane.get() + static_cast<std::size_t>(g) * cw;
            float* cr_row = comps[2].plane.get() + static_cast<std::size_t>(g) * cw;
            for (int cx = 0; cx < cw; ++cx) {
                float scb = 0, scr = 0;
                for (int dy = 0; dy < vmax; ++dy) {
                    const int y = g * vmax + dy;
                    const std::uint8_t* src = img.row(std::min(y, img.height - 1));
                    float* yrow = Y + static_cast<std::size_t>(y) * pw;
                    for (int dx = 0; dx < hmax; ++dx) {
                        const int x = cx * hmax + dx;
                        const std::uint8_t* p = src + static_cast<std::size_t>(std::min(x, img.width - 1)) * 3;
                        float cb, cr;
                        rgb_to_ycbcr(p[0], p[1], p[2], yrow[x], cb, cr);
                        scb += cb;
                        scr += cr;
                    }
                }
                cb_row[cx] = scb * norm;
                cr_row[cx] = scr * norm;
            }
        }
    }
    st.color_ms = ms_since(t0);

    // ------------------------------------------------------------------ DCT + quantisation + zig-zag
    std::array<std::array<std::uint16_t, 64>, 2> qt = {scale_quant_table(kStdLuminanceQuant, opt.quality),
                                                       scale_quant_table(kStdChrominanceQuant, opt.quality)};
    t0 = Clock::now();
    for (auto& c : comps) {
        const int stride = c.bw * 8;
        std::array<float, 64> recip;
        for (int i = 0; i < 64; ++i) recip[i] = 1.0f / qt[c.tq][i];
        const int nblocks = c.bw * c.bh;
        // Dynamic scheduling in chunks of 64 blocks: balances fast P-cores against slower E-cores.
#pragma omp parallel for schedule(dynamic, 64) if (par)
        for (int b = 0; b < nblocks; ++b) {
            const int bx = b % c.bw, by = b / c.bw;
            float in[64], out[64];
            const float* src = c.plane.get() + static_cast<std::size_t>(by) * 8 * stride + bx * 8;
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x) in[y * 8 + x] = src[static_cast<std::size_t>(y) * stride + x] - 128.0f;
            fdct_8x8(in, out);
            std::int16_t* zz = c.coef.get() + static_cast<std::size_t>(b) * 64;
            for (int k = 0; k < 64; ++k) {
                const int n = kZigzagToNatural[k];
                // Baseline limits: AC magnitude category <= 10, DC <= 11.
                const long q = std::lround(out[n] * recip[n]);
                zz[k] = static_cast<std::int16_t>(k == 0 ? std::clamp(q, -2047L, 2047L) : std::clamp(q, -1023L, 1023L));
            }
        }
    }
    st.dct_ms = ms_since(t0);

    // ------------------------------------------------------------------ entropy coding + file
    t0 = Clock::now();
    const int ntables = color ? 2 : 1;
    std::array<HuffmanSpec, 2> dc_spec = {std_dc_luminance(), std_dc_chrominance()};
    std::array<HuffmanSpec, 2> ac_spec = {std_ac_luminance(), std_ac_chrominance()};

    // Iterate the MCUs in scan order, calling fn(component, block pointer, restart_now).
    const int total_mcus = mcus_x * mcus_y;
    auto for_each_block = [&](auto&& fn, auto&& on_restart) {
        for (int m = 0; m < total_mcus; ++m) {
            if (opt.restart_interval > 0 && m > 0 && m % opt.restart_interval == 0) on_restart(m / opt.restart_interval - 1);
            const int mx = m % mcus_x, my = m / mcus_x;
            for (std::size_t ci = 0; ci < comps.size(); ++ci) {
                auto& c = comps[ci];
                for (int v = 0; v < c.v; ++v)
                    for (int h = 0; h < c.h; ++h) {
                        const int bx = mx * c.h + h, by = my * c.v + v;
                        fn(static_cast<int>(ci), c.coef.get() + (static_cast<std::size_t>(by) * c.bw + bx) * 64);
                    }
            }
        }
    };

    if (opt.optimize_huffman) {
        std::array<std::array<std::uint32_t, 256>, 2> dcf{}, acf{};
        std::vector<int> pred(comps.size(), 0);
        for_each_block(
            [&](int ci, const std::int16_t* zz) {
                const int t = comps[ci].td;
                visit_block(zz, pred[ci], [&](int cat, int) { ++dcf[t][cat]; },
                            [&](int sym, int, int) { ++acf[t][sym]; });
            },
            [&](int) { std::fill(pred.begin(), pred.end(), 0); });
        for (int t = 0; t < ntables; ++t) {
            dc_spec[t] = build_optimal_huffman(dcf[t]);
            ac_spec[t] = build_optimal_huffman(acf[t]);
        }
    }
    std::array<HuffmanCodes, 2> dc_codes, ac_codes;
    for (int t = 0; t < ntables; ++t) {
        dc_codes[t] = make_codes(dc_spec[t]);
        ac_codes[t] = make_codes(ac_spec[t]);
    }

    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(img.width) * img.height / 2 + 1024);
    put_marker(out, 0xD8);  // SOI
    // APP0 / JFIF 1.01, no density information, no thumbnail
    put_marker(out, 0xE0);
    put_u16(out, 16);
    for (char ch : {'J', 'F', 'I', 'F', '\0'}) out.push_back(static_cast<std::uint8_t>(ch));
    out.insert(out.end(), {1, 1, 0, 0, 1, 0, 1, 0, 0});
    // DQT (8-bit precision, zig-zag order)
    for (int t = 0; t < ntables; ++t) {
        put_marker(out, 0xDB);
        put_u16(out, 2 + 1 + 64);
        out.push_back(static_cast<std::uint8_t>(t));
        for (int k = 0; k < 64; ++k) out.push_back(static_cast<std::uint8_t>(qt[t][kZigzagToNatural[k]]));
    }
    // SOF0: baseline DCT
    put_marker(out, 0xC0);
    put_u16(out, 8 + 3 * static_cast<int>(comps.size()));
    out.push_back(8);
    put_u16(out, img.height);
    put_u16(out, img.width);
    out.push_back(static_cast<std::uint8_t>(comps.size()));
    for (const auto& c : comps) {
        out.push_back(static_cast<std::uint8_t>(c.id));
        out.push_back(static_cast<std::uint8_t>((c.h << 4) | c.v));
        out.push_back(static_cast<std::uint8_t>(c.tq));
    }
    // DHT
    for (int t = 0; t < ntables; ++t) {
        write_dht(out, 0, t, dc_spec[t]);
        write_dht(out, 1, t, ac_spec[t]);
    }
    if (opt.restart_interval > 0) {  // DRI
        put_marker(out, 0xDD);
        put_u16(out, 4);
        put_u16(out, opt.restart_interval);
    }
    // SOS: one interleaved scan with all components, spectral selection 0..63
    put_marker(out, 0xDA);
    put_u16(out, 6 + 2 * static_cast<int>(comps.size()));
    out.push_back(static_cast<std::uint8_t>(comps.size()));
    for (const auto& c : comps) {
        out.push_back(static_cast<std::uint8_t>(c.id));
        out.push_back(static_cast<std::uint8_t>((c.td << 4) | c.ta));
    }
    out.insert(out.end(), {0, 63, 0});

    {
        BitWriter bw(out);
        std::vector<int> pred(comps.size(), 0);
        for_each_block(
            [&](int ci, const std::int16_t* zz) {
                const auto& dct = dc_codes[comps[ci].td];
                const auto& act = ac_codes[comps[ci].ta];
                visit_block(
                    zz, pred[ci],
                    [&](int cat, int diff) {
                        bw.put(dct.code[cat], dct.length[cat]);
                        if (cat) bw.put(magnitude_bits(diff, cat), cat);
                    },
                    [&](int sym, int cat, int val) {
                        if (act.length[sym] == 0) throw std::logic_error("symbol missing from AC table");
                        bw.put(act.code[sym], act.length[sym]);
                        if (cat) bw.put(magnitude_bits(val, cat), cat);
                    });
            },
            [&](int rst) {
                bw.flush();
                put_marker(out, 0xD0 + (rst & 7));
                std::fill(pred.begin(), pred.end(), 0);
            });
        bw.flush();
    }
    put_marker(out, 0xD9);  // EOI
    st.entropy_ms = ms_since(t0);
    if (stats) *stats = st;
    return out;
}

}  // namespace jfs
