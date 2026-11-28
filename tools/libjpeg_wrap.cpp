// SPDX-License-Identifier: MIT
#include "libjpeg_wrap.hpp"

#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <jpeglib.h>

namespace jfs::ref {

namespace {
struct ErrorMgr {
    jpeg_error_mgr pub;
    std::jmp_buf jump;
    char msg[JMSG_LENGTH_MAX];
};
void on_error(j_common_ptr cinfo) {
    auto* e = reinterpret_cast<ErrorMgr*>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, e->msg);
    std::longjmp(e->jump, 1);
}
}  // namespace

std::vector<std::uint8_t> libjpeg_encode(const Image& img, const LibjpegOptions& opt) {
    jpeg_compress_struct c;
    ErrorMgr err;
    c.err = jpeg_std_error(&err.pub);
    err.pub.error_exit = on_error;
    unsigned char* buf = nullptr;
    unsigned long size = 0;
    if (setjmp(err.jump)) {
        jpeg_destroy_compress(&c);
        std::free(buf);
        throw std::runtime_error(std::string("libjpeg encode: ") + err.msg);
    }
    jpeg_create_compress(&c);
    jpeg_mem_dest(&c, &buf, &size);
    c.image_width = static_cast<JDIMENSION>(img.width);
    c.image_height = static_cast<JDIMENSION>(img.height);
    c.input_components = img.channels;
    c.in_color_space = img.channels == 3 ? JCS_RGB : JCS_GRAYSCALE;
    jpeg_set_defaults(&c);
    jpeg_set_quality(&c, opt.quality, TRUE);
    if (img.channels == 3) {
        c.comp_info[0].h_samp_factor = opt.subsampling == Subsampling::S444 ? 1 : 2;
        c.comp_info[0].v_samp_factor = opt.subsampling == Subsampling::S420 ? 2 : 1;
        c.comp_info[1].h_samp_factor = c.comp_info[1].v_samp_factor = 1;
        c.comp_info[2].h_samp_factor = c.comp_info[2].v_samp_factor = 1;
    }
    c.optimize_coding = opt.optimize_huffman ? TRUE : FALSE;
    c.dct_method = opt.float_dct ? JDCT_FLOAT : JDCT_ISLOW;
    c.restart_interval = static_cast<unsigned>(opt.restart_interval);
    jpeg_start_compress(&c, TRUE);
    while (c.next_scanline < c.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(img.row(static_cast<int>(c.next_scanline)));
        jpeg_write_scanlines(&c, &row, 1);
    }
    jpeg_finish_compress(&c);
    jpeg_destroy_compress(&c);
    std::vector<std::uint8_t> out(buf, buf + size);
    std::free(buf);
    return out;
}

Image libjpeg_decode(const std::vector<std::uint8_t>& jpg) {
    jpeg_decompress_struct d;
    ErrorMgr err;
    d.err = jpeg_std_error(&err.pub);
    err.pub.error_exit = on_error;
    Image* volatile result = nullptr;
    if (setjmp(err.jump)) {
        jpeg_destroy_decompress(&d);
        delete result;
        throw std::runtime_error(std::string("libjpeg decode: ") + err.msg);
    }
    jpeg_create_decompress(&d);
    jpeg_mem_src(&d, jpg.data(), static_cast<unsigned long>(jpg.size()));
    jpeg_read_header(&d, TRUE);
    d.out_color_space = d.num_components == 1 ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_start_decompress(&d);
    result = new Image(static_cast<int>(d.output_width), static_cast<int>(d.output_height),
                       static_cast<int>(d.output_components));
    while (d.output_scanline < d.output_height) {
        JSAMPROW row = result->row(static_cast<int>(d.output_scanline));
        jpeg_read_scanlines(&d, &row, 1);
    }
    // Corrupt-data warnings are not fatal in libjpeg; treat them as errors so tests catch them.
    const long warnings = err.pub.num_warnings;
    jpeg_finish_decompress(&d);
    jpeg_destroy_decompress(&d);
    Image out = std::move(*result);
    delete result;
    if (warnings > 0) throw std::runtime_error("libjpeg decode: stream produced " + std::to_string(warnings) + " warning(s)");
    return out;
}

}  // namespace jfs::ref
