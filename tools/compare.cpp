// SPDX-License-Identifier: MIT
// Compares this encoder with libjpeg on a set of images (size and PSNR per quality) and measures
// how the encoder stages scale with OpenMP threads.
//
//   jfs_compare <image-dir-with-.ppm> [--out results] [--reps 9]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "jfs/jpeg.hpp"
#include "libjpeg_wrap.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;
using namespace jfs;
using Clock = std::chrono::steady_clock;

namespace {

std::string fmt(double v, int p) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(p) << v;
    return s.str();
}
std::string signed_pct(double v) { return (v >= 0 ? "+" : "") + fmt(v, 1) + " %"; }

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::string cpu_name() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0) return line.substr(line.find(':') + 2);
    return "unknown CPU";
}

struct Acc {
    double bytes = 0, psnr = 0, pixels = 0;
    int n = 0;
    void add(std::size_t b, double p, double px) { bytes += b; psnr += p; pixels += px; ++n; }
    double bpp() const { return 8 * bytes / pixels; }
    double mean_psnr() const { return psnr / n; }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: jfs_compare <dir-with-ppm-files> [--out DIR] [--reps N]\n";
        return 2;
    }
    fs::path in_dir = argv[1], out_dir = "results";
    int reps = 9;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
    }
    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(in_dir))
        if (e.path().extension() == ".ppm") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (files.empty()) { std::cerr << "no .ppm files in " << in_dir << "\n"; return 1; }
    fs::create_directories(out_dir / "samples");
    std::vector<Image> images;
    for (auto& f : files) images.push_back(read_pnm(f.string()));
    std::cerr << images.size() << " images\n";

    const std::vector<int> qualities = {10, 25, 50, 75, 90, 95};
    std::ofstream csv(out_dir / "rate_distortion.csv");
    csv << "image,quality,encoder,huffman,bytes,bpp,psnr_db\n";

    // ------------------------------------------------------------------ rate-distortion
    // key: (quality, config) ; all PSNRs measured after decoding with libjpeg, so the decoder is the same.
    std::map<std::pair<int, std::string>, Acc> acc;
    double dec_psnr_sum = 0, dec_psnr_min = 1e9;
    int dec_maxdiff = 0, dec_n = 0;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const Image& img = images[i];
        const double px = static_cast<double>(img.width) * img.height;
        const std::string name = files[i].stem().string();
        for (int q : qualities) {
            for (bool opt : {false, true}) {
                EncodeOptions o;
                o.quality = q;
                o.optimize_huffman = opt;
                const auto ours = encode_jpeg(img, o);
                ref::LibjpegOptions lo;
                lo.quality = q;
                lo.optimize_huffman = opt;
                const auto theirs = ref::libjpeg_encode(img, lo);
                const Image ours_dec = ref::libjpeg_decode(ours);
                const double p_ours = psnr(ours_dec, img), p_theirs = psnr(ref::libjpeg_decode(theirs), img);
                const std::string h = opt ? "optimized" : "standard";
                acc[{q, "jfs " + h}].add(ours.size(), p_ours, px);
                acc[{q, "libjpeg " + h}].add(theirs.size(), p_theirs, px);
                csv << name << ',' << q << ",jfs," << h << ',' << ours.size() << ',' << 8 * ours.size() / px << ',' << p_ours << '\n';
                csv << name << ',' << q << ",libjpeg," << h << ',' << theirs.size() << ',' << 8 * theirs.size() / px << ',' << p_theirs << '\n';
                if (!opt) {
                    // Our decoder vs libjpeg's decoder on the same (our) file.
                    const Image mine = decode_jpeg(ours);
                    const double pd = psnr(mine, ours_dec);
                    dec_psnr_sum += pd;
                    dec_psnr_min = std::min(dec_psnr_min, pd);
                    dec_maxdiff = std::max(dec_maxdiff, max_abs_diff(mine, ours_dec));
                    ++dec_n;
                }
                if (name == "kodim23" && !opt && (q == 10 || q == 75)) {
                    write_file((out_dir / "samples" / (name + "_q" + std::to_string(q) + "_jfs.jpg")).string(), ours);
                    write_file((out_dir / "samples" / (name + "_q" + std::to_string(q) + "_libjpeg.jpg")).string(), theirs);
                }
            }
        }
        std::cerr << "." << std::flush;
    }
    std::cerr << "\n";

    // ------------------------------------------------------------------ speed / OpenMP scaling
    // Large test image: all inputs tiled into a mosaic (4 x 6 Kodak images = 3072 x 3072). Tiles are
    // landscape; portrait inputs are rotated 90 degrees clockwise so every tile holds real image content.
    const int tiles_x = 4, tiles_y = (static_cast<int>(images.size()) + tiles_x - 1) / tiles_x;
    const int tw = std::max(images[0].width, images[0].height), th = std::min(images[0].width, images[0].height);
    Image big(tw * tiles_x, th * tiles_y, 3);
    for (int t = 0; t < tiles_x * tiles_y; ++t) {
        const Image& src = images[t % images.size()];
        std::uint8_t* tile = big.row((t / tiles_x) * th) + static_cast<std::size_t>(t % tiles_x) * tw * 3;
        const std::size_t stride = static_cast<std::size_t>(big.width) * 3;
        if (src.width == tw && src.height == th) {
            for (int y = 0; y < th; ++y) std::copy(src.row(y), src.row(y) + tw * 3, tile + y * stride);
        } else if (src.width == th && src.height == tw) {
            for (int y = 0; y < th; ++y)
                for (int x = 0; x < tw; ++x)  // clockwise: tile(x, y) = src(y, H-1-x)
                    std::copy_n(src.row(tw - 1 - x) + static_cast<std::size_t>(y) * 3, 3, tile + y * stride + x * 3);
        } else {
            std::cerr << "mosaic: image size " << src.width << "x" << src.height << " does not fit a " << tw << "x"
                      << th << " tile\n";
            return 1;
        }
    }
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    std::vector<int> thread_counts = {1, 2, 4, 8};
    for (int t : {14, max_threads})
        if (t > thread_counts.back() && t <= max_threads) thread_counts.push_back(t);

    struct Timing { std::string label; double color, dct, entropy, total; };
    std::vector<Timing> timings;
    auto run = [&](const std::string& label, bool parallel, int threads) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#else
        (void)threads;
#endif
        EncodeOptions o;
        o.quality = 75;
        o.parallel = parallel;
        std::vector<double> c, d, e, tot;
        encode_jpeg(big, o);  // warm-up
        for (int r = 0; r < reps; ++r) {
            EncodeStats st;
            encode_jpeg(big, o, &st);
            c.push_back(st.color_ms);
            d.push_back(st.dct_ms);
            e.push_back(st.entropy_ms);
            tot.push_back(st.total_ms());
        }
        timings.push_back({label, median(c), median(d), median(e), median(tot)});
        std::cerr << label << " done\n";
    };
    run("serial (OpenMP off)", false, 1);
    for (int t : thread_counts) run(std::to_string(t) + " thread" + (t > 1 ? "s" : ""), true, t);
    double libjpeg_ms;
    {
        ref::LibjpegOptions lo;
        lo.quality = 75;
        std::vector<double> v;
        ref::libjpeg_encode(big, lo);
        for (int r = 0; r < reps; ++r) {
            const auto t0 = Clock::now();
            ref::libjpeg_encode(big, lo);
            v.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        libjpeg_ms = median(v);
    }

    // ------------------------------------------------------------------ report
    std::ofstream md(out_dir / "results.md");
    md << "<!-- generated by jfs_compare -->\n";
    md << "### Size and quality vs libjpeg\n\n"
       << images.size() << " images (";
    {
        std::map<std::pair<int, int>, int> sizes;
        for (const auto& im : images) ++sizes[{im.width, im.height}];
        bool first = true;
        for (auto& [wh, cnt] : sizes) {
            md << (first ? "" : ", ") << cnt << " × " << wh.first << "×" << wh.second;
            first = false;
        }
    }
    md << "), 4:2:0 chroma subsampling, same quality setting (= identical quantisation tables). "
          "PSNR is RGB PSNR against the original, measured after decoding **both** files with libjpeg, "
          "averaged over the images; bpp = bits per pixel of the whole file.\n\n";
    for (std::string h : {"standard", "optimized"}) {
        md << "#### " << (h == "standard" ? "Standard (Annex K) Huffman tables" : "Optimised Huffman tables (`-optimize`)") << "\n\n"
           << "| Quality | jfs bpp | libjpeg bpp | size difference | jfs PSNR (dB) | libjpeg PSNR (dB) | PSNR difference |\n"
           << "|---:|---:|---:|---:|---:|---:|---:|\n";
        for (int q : qualities) {
            const Acc& a = acc[{q, "jfs " + h}];
            const Acc& b = acc[{q, "libjpeg " + h}];
            md << "| " << q << " | " << fmt(a.bpp(), 3) << " | " << fmt(b.bpp(), 3) << " | "
               << signed_pct(100.0 * (a.bytes / b.bytes - 1)) << " | " << fmt(a.mean_psnr(), 2) << " | "
               << fmt(b.mean_psnr(), 2) << " | " << (a.mean_psnr() >= b.mean_psnr() ? "+" : "")
               << fmt(a.mean_psnr() - b.mean_psnr(), 2) << " dB |\n";
        }
        md << "\n";
    }
    md << "**Decoder agreement:** decoding our files with our decoder vs. with libjpeg over " << dec_n
       << " files: mean PSNR between the two outputs " << fmt(dec_psnr_sum / dec_n, 1) << " dB (min "
       << fmt(dec_psnr_min, 1) << " dB), largest single-sample difference " << dec_maxdiff << ".\n\n";

    md << "### Encoder speed and OpenMP scaling\n\n"
       << "**CPU:** " << cpu_name() << ". Image: " << big.width << "×" << big.height
       << " mosaic of the test images, quality 75, 4:2:0, standard tables. Median of " << reps
       << " runs, milliseconds.\n\n"
       << "| Configuration | colour conv. | **DCT + quant** | DCT speed-up | entropy coding | total | total speed-up |\n"
       << "|---|---:|---:|---:|---:|---:|---:|\n";
    const Timing& base = timings[0];
    for (const auto& t : timings)
        md << "| " << t.label << " | " << fmt(t.color, 1) << " | **" << fmt(t.dct, 1) << "** | "
           << fmt(base.dct / t.dct, 1) << "× | " << fmt(t.entropy, 1) << " | " << fmt(t.total, 1) << " | "
           << fmt(base.total / t.total, 1) << "× |\n";
    md << "| libjpeg-turbo (`jpeg_set_quality(75)`, built without SIMD) | | | | | " << fmt(libjpeg_ms, 1) << " | |\n\n";
    std::cerr << "wrote " << (out_dir / "results.md") << "\n";
    return 0;
}
