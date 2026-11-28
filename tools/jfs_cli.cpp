// SPDX-License-Identifier: MIT
// Command-line front end:
//   jfs encode in.ppm|in.pgm out.jpg [-q 75] [--444|--422|--420] [--optimize] [--restart N] [--serial]
//   jfs decode in.jpg out.ppm|out.pgm
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

#include "jfs/jpeg.hpp"

using namespace jfs;

static int usage() {
    std::cerr << "usage:\n"
                 "  jfs encode <in.ppm|in.pgm> <out.jpg> [-q quality] [--444|--422|--420] [--optimize] [--restart N] [--serial]\n"
                 "  jfs decode <in.jpg> <out.ppm|out.pgm>\n";
    return 2;
}

int main(int argc, char** argv) {
    if (argc < 4) return usage();
    const std::string cmd = argv[1];
    try {
        if (cmd == "encode") {
            EncodeOptions opt;
            for (int i = 4; i < argc; ++i) {
                const std::string a = argv[i];
                if (a == "-q" && i + 1 < argc) opt.quality = std::stoi(argv[++i]);
                else if (a == "--444") opt.subsampling = Subsampling::S444;
                else if (a == "--422") opt.subsampling = Subsampling::S422;
                else if (a == "--420") opt.subsampling = Subsampling::S420;
                else if (a == "--optimize") opt.optimize_huffman = true;
                else if (a == "--serial") opt.parallel = false;
                else if (a == "--restart" && i + 1 < argc) opt.restart_interval = std::stoi(argv[++i]);
                else return usage();
            }
            const Image img = read_pnm(argv[2]);
            EncodeStats st;
            const auto jpg = encode_jpeg(img, opt, &st);
            write_file(argv[3], jpg);
            std::cout << std::fixed << std::setprecision(3) << argv[3] << ": " << jpg.size() << " bytes, "
                      << 8.0 * jpg.size() / (static_cast<double>(img.width) * img.height) << " bpp, "
                      << std::setprecision(1) << st.total_ms() << " ms (colour " << st.color_ms << ", DCT "
                      << st.dct_ms << ", entropy " << st.entropy_ms << ")\n";
        } else if (cmd == "decode") {
            const Image img = decode_jpeg(read_file(argv[2]));
            write_pnm(argv[3], img);
            std::cout << argv[3] << ": " << img.width << "x" << img.height << ", " << img.channels << " channel(s)\n";
        } else {
            return usage();
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
