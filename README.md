# jpeg-from-scratch

A baseline JPEG **encoder and decoder written from scratch in C++17**, with no image libraries. It covers
every stage of the JFIF pipeline: RGB→YCbCr, chroma subsampling, the 8×8 DCT, quantisation, zig-zag
ordering, DC prediction, run-length coding and Huffman coding (standard *and* image-optimised tables),
written out as a real `.jpg`. The DCT and colour stages are parallelised with **OpenMP**.

[![CI](https://github.com/Otheneus/jpeg-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/Otheneus/jpeg-from-scratch/actions/workflows/ci.yml)

**Headline results** on the 24-image Kodak set:
* At equal quality, files are **0.1–1.0 % smaller** than libjpeg's, with **equal or slightly higher PSNR** (up to +0.08 dB).
* The output opens in libjpeg-turbo, Pillow and Chromium with **zero warnings**.
* The DCT stage is **10.8× faster** on 20 threads.

```
$ jfs encode kodim23.ppm kodim23.jpg -q 75
kodim23.jpg: 41573 bytes, 0.846 bpp, 45.5 ms (colour 35.3, DCT 7.0, entropy 3.2)
$ jfs decode kodim23.jpg out.ppm
out.ppm: 768x512, 3 channel(s)
```
(Timings from a single CLI run include starting the OpenMP thread pool. The benchmark below uses warmed-up medians.)

<p align="center"><img src="results/samples/kodim23_q75_jfs.jpg" width="480" alt="Kodak image 23 encoded by this encoder at quality 75"><br>
<sub>kodim23 encoded by this project at quality 75 (41.6 kB, 0.85 bpp). GitHub is decoding our file here.</sub></p>

---

## The pipeline

| Stage | Where | What it does |
|---|---|---|
| Colour conversion | `encoder.cpp` | RGB → YCbCr (JFIF / BT.601 full range), kept in `float` (no intermediate 8-bit rounding) |
| Chroma subsampling | `encoder.cpp` | 4:4:4, 4:2:2 or 4:2:0 (default), box-filter average; fused into the colour pass. Edges padded to whole MCUs by replicating the last row/column |
| 8×8 DCT | `stages.cpp` | Separable row/column matrix DCT-II with JPEG scaling, `F = M·f·Mᵀ`. Checked against the direct O(N⁴) formula in tests |
| Quantisation | `stages.cpp` | Annex K tables scaled with libjpeg's quality formula (q 50 = the standard table, q 100 = all 1s), so `-q` means the same thing as in `cjpeg`. Round-to-nearest |
| Zig-zag | `stages.cpp` | 64-entry zig-zag → natural-order table |
| Entropy coding | `encoder.cpp`, `stages.cpp` | DC differences + magnitude categories, AC (run, size) symbols with ZRL/EOB, canonical Huffman codes. Either the four "typical" Annex K tables, or **optimal per-image tables** (Annex K.2 algorithm with the 16-bit length limit), built in a statistics pass like `cjpeg -optimize` |
| Bitstream | `stages.cpp` | MSB-first bit writer with `0xFF 0x00` byte stuffing and 1-bit padding |
| File format | `encoder.cpp` | `SOI`, `APP0` (JFIF 1.01), `DQT`, `SOF0`, `DHT`, optional `DRI` + `RSTn` restart markers, `SOS`, `EOI` |
| **Decoder** | `decoder.cpp` | Marker parser, Huffman decoding (9-bit lookup + canonical slow path), restart markers, dequantisation, inverse DCT, centred bilinear chroma upsampling (= libjpeg's "fancy" 3:1 triangle filter for 2×), YCbCr → RGB. Handles any sampling factors, grayscale, multi-scan sequential files and 16-bit DQTs. Progressive / arithmetic files are rejected with a clear error |

## Results

### Size and quality vs libjpeg

24 Kodak images (18 landscape 768×512, 6 portrait 512×768), 4:2:0, the same quality setting as libjpeg-turbo 3.0.4 (`jpeg_set_quality`). A
test asserts that this produces **byte-identical quantisation tables**. PSNR is RGB PSNR against the
original, measured after decoding **both** files with libjpeg so the decoder is the same, then averaged over
the images. bpp = bits per pixel of the whole file.

#### Standard (Annex K) Huffman tables

| Quality | jfs bpp | libjpeg bpp | size difference | jfs PSNR (dB) | libjpeg PSNR (dB) | PSNR difference |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.326 | 0.327 | -0.1 % | 26.67 | 26.67 | +0.00 dB |
| 25 | 0.587 | 0.588 | -0.2 % | 29.90 | 29.89 | +0.00 dB |
| 50 | 0.903 | 0.906 | -0.3 % | 32.18 | 32.17 | +0.01 dB |
| 75 | 1.362 | 1.368 | -0.4 % | 34.54 | 34.52 | +0.01 dB |
| 90 | 2.330 | 2.346 | -0.7 % | 38.07 | 38.03 | +0.04 dB |
| 95 | 3.361 | 3.392 | -0.9 % | 40.64 | 40.56 | +0.08 dB |

#### Optimised Huffman tables (`--optimize` vs `cjpeg -optimize`)

| Quality | jfs bpp | libjpeg bpp | size difference | jfs PSNR (dB) | libjpeg PSNR (dB) | PSNR difference |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.255 | 0.256 | -0.1 % | 26.67 | 26.67 | +0.00 dB |
| 25 | 0.532 | 0.533 | -0.2 % | 29.90 | 29.89 | +0.00 dB |
| 50 | 0.867 | 0.869 | -0.3 % | 32.18 | 32.17 | +0.01 dB |
| 75 | 1.338 | 1.344 | -0.4 % | 34.54 | 34.52 | +0.01 dB |
| 90 | 2.299 | 2.315 | -0.7 % | 38.07 | 38.03 | +0.04 dB |
| 95 | 3.274 | 3.306 | -1.0 % | 40.64 | 40.56 | +0.08 dB |

**Decoder agreement:** our decoder and libjpeg's decoder were both run on all 144 of our standard-table
files. Their outputs agree to a mean of 56.3 dB PSNR (minimum 52.9 dB), and no sample differs by more than 4
grey levels.

Per-image numbers: [`results/rate_distortion.csv`](results/rate_distortion.csv). Samples at quality 10 and 75
from both encoders are in [`results/samples/`](results/samples).

**Reading the numbers**

* **Same quantisation tables, so nearly the same result.** At equal quality the two encoders quantise with
  identical step sizes, so they keep almost exactly the same information. The small, consistent advantage
  comes from arithmetic precision. libjpeg rounds YCbCr to 8-bit integers before the DCT and uses a
  fixed-point integer DCT (`JDCT_ISLOW`). This encoder keeps the whole path in `float` up to quantisation.
  The more accurate coefficients round to zero slightly more often, which makes the file smaller, and land
  slightly closer to the true value, which raises PSNR. The effect grows with quality because the
  quantisation steps get smaller relative to the rounding error.
* **Optimised Huffman tables help most at low quality:** −22 % at quality 10, but only −1.8 % at quality 75.
  At low quality almost every block is "DC + EOB", and the generic Annex K table codes that symbol
  distribution poorly.
* **Huffman optimisation is lossless.** The PSNR columns are identical in both tables, and a unit test
  asserts bit-identical pixels.

### Encoder speed and OpenMP scaling

**CPU:** Intel Core i9-13900H (6 P-cores with Hyper-Threading + 8 E-cores = 20 threads), WSL2 Ubuntu 24.04,
GCC 13.3 `-O3`. **Image:** a 3072×3072 mosaic of all 24 Kodak images (portrait ones rotated to fit the landscape tiles), quality 75, 4:2:0, standard tables.
Median of 15 runs, in milliseconds.

| Configuration | colour conv. | **DCT + quant** | DCT speed-up | entropy coding | total | total speed-up |
|---|---:|---:|---:|---:|---:|---:|
| serial (OpenMP off) | 66.3 | **92.5** | 1.0× | 59.4 | 219.4 | 1.0× |
| 1 thread | 66.6 | **92.1** | 1.0× | 58.2 | 216.7 | 1.0× |
| 2 threads | 34.1 | **46.8** | 2.0× | 59.0 | 140.3 | 1.6× |
| 4 threads | 17.4 | **23.3** | 4.0× | 58.4 | 99.0 | 2.2× |
| 8 threads | 10.9 | **14.2** | 6.5× | 61.1 | 86.6 | 2.5× |
| 14 threads | 6.4 | **10.5** | 8.8× | 58.8 | 75.5 | 2.9× |
| 20 threads | 5.5 | **8.6** | 10.8× | 61.2 | 77.9 | 2.8× |
| libjpeg-turbo 3.0.4 (built without SIMD) | | | | | 141.0 | |

* **The DCT is embarrassingly parallel.** Every 8×8 block is independent, so the loop over blocks scales
  almost linearly up to the 6 P-cores (6.5× at 8 threads). After that, E-cores and Hyper-Threads add less
  per thread, reaching 10.8× at 20 threads. `schedule(dynamic, 64)` matters on this hybrid CPU: static
  scheduling made 8 threads *slower* than 4, because P-cores sat idle waiting for the E-cores' share.
* **Amdahl's law caps the total at ~3×.** Huffman coding is inherently sequential: each code's bit position
  depends on every code before it, and DC prediction chains across blocks. Once the parallel stages fall
  below 15 ms, the ~60 ms entropy stage is ~80 % of the runtime. The standard way around this is to split the
  image into **restart intervals** and encode them on separate threads, since each `RSTn` segment
  byte-aligns and resets the DC predictor. The encoder already writes restart markers, so that is the
  natural next step.
* **Memory first-touch matters.** The first version allocated the planes with `std::vector`, which
  zero-fills them on one thread, and built full-resolution chroma planes before downsampling. Colour
  conversion then scaled only 1.6×. Fusing conversion with downsampling, and leaving the buffers for the
  parallel loop to touch first, raised that to 12×.
* **Parallel output is byte-identical to serial output** (unit test), because each block's coefficients
  don't depend on the schedule.

## Building

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Requirements: CMake ≥ 3.16 and a C++17 compiler. OpenMP is optional. libjpeg is also optional (on
Debian/Ubuntu: `libjpeg-turbo8-dev`, or point `CMAKE_PREFIX_PATH` at your own build). If it is found, the
build adds the cross-tests and the `jfs_compare` tool. GoogleTest is fetched automatically.

```bash
./build/jfs encode in.ppm out.jpg [-q 1..100] [--444|--422|--420] [--optimize] [--restart N] [--serial]
./build/jfs decode in.jpg out.ppm
./build/jfs_compare path/to/ppm-images --out results     # regenerates the tables above
```

Input and output are binary PPM (P6) and PGM (P5, grayscale). The Kodak images were downloaded from
<https://r0k.us/graphics/kodak/> and converted to PPM. They are not included in the repository.

### Library use

```cpp
#include <jfs/jpeg.hpp>

jfs::Image img = jfs::read_pnm("photo.ppm");
jfs::EncodeOptions opt;
opt.quality = 85;
opt.subsampling = jfs::Subsampling::S420;
opt.optimize_huffman = true;
jfs::EncodeStats stats;
std::vector<uint8_t> jpg = jfs::encode_jpeg(img, opt, &stats);
jfs::Image back = jfs::decode_jpeg(jpg);
double quality_db = jfs::psnr(back, img);
```

## Tests

There are 33 GoogleTest cases (`tests/`):

* **Stages:**
  * **DCT:** the separable DCT matches the direct formula; it has an exact inverse; it preserves energy
    (Parseval); a constant block has only a DC term; a cosine basis image maps to a single coefficient.
  * **Colour:** a round trip and the known primaries.
  * **Quantisation:** libjpeg's quality scaling at q 10/50/75/100 and baseline clamping.
  * **Zig-zag:** it is a permutation that moves only between neighbouring cells.
  * **Huffman:** the Annex K tables are prefix-free with Kraft sum < 1; optimal tables are valid, put the
    shortest code on the most frequent symbol, respect the 16-bit limit on a Fibonacci (worst-case)
    distribution and handle a single symbol.
  * **Bit writer:** byte stuffing and padding.
* **Codec:**
  * **Format and size:** the marker layout; 1×1 to 100×1 and odd sizes in every subsampling mode; grayscale.
  * **Quality:** PSNR rises and file size grows monotonically with quality.
  * **Huffman:** optimised tables give smaller files with identical pixels.
  * **Restart markers:** lossless with respect to the stream without them.
  * **Parallel:** output is byte-identical to serial output.
  * **Error handling:** garbage, truncated and progressive files are rejected.
* **libjpeg cross-checks:**
  * **libjpeg reads our files:** it decodes them *with zero warnings* in every combination of size, 1 or 3
    channels, subsampling, optimised tables and restart interval.
  * **We read libjpeg's files:** our decoder reads libjpeg-encoded files, including restart intervals and
    optimised tables.
  * **Same tables, same results:** our DQT segments are byte-identical to libjpeg's, and rate–distortion
    stays within 0.5 dB and 5 %.

Beyond the tests, all 72 files produced from the Kodak set (q 75 / 4:2:0, q 90 / 4:4:4 optimised,
q 30 / 4:2:2 with restart markers) were decoded with **Pillow** (`-W error`) and opened in **Chromium**.

## Layout

```
include/jfs/  image.hpp   jpeg.hpp (encode/decode API)   stages.hpp (individual stages)
src/          stages.cpp  colour, DCT, quant tables, zig-zag, Huffman tables + optimiser, bit writer
              encoder.cpp pipeline + JFIF writer          decoder.cpp
              image.cpp   PPM/PGM I/O, PSNR, test images
tools/        jfs_cli.cpp (jfs encode/decode)  compare.cpp (vs libjpeg + OpenMP scaling)  libjpeg_wrap.*
tests/        test_stages.cpp  test_codec.cpp  test_libjpeg.cpp
results/      generated tables, per-image CSV, sample images
```

## References

* ITU-T T.81 | ISO/IEC 10918-1, *Digital compression and coding of continuous-tone still images* (the JPEG standard), in particular Annex A (DCT), C (Huffman tables), F (sequential coding) and K (example tables, optimal Huffman procedure).
* E. Hamilton, *JPEG File Interchange Format, Version 1.02* (1992).
* Independent JPEG Group / libjpeg-turbo, used only as the reference to compare against.

## License

MIT
