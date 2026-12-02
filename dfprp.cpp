// dfprp: GPU Fermat PRP (base 3) for N = 2^n - c, with a weighted real FFT (IBDWT) where each transform is done
// twice in one pass: in plain FP32 (approximate) and exactly over GF(p^2), p = 2^31 - 1 (M31). The exact
// convolution value is rebuilt from the M31 residue and the FP32 approximation, so ~16-18 bits per word fit.
// FFT length L = 2^k. Gerbicz error check; checkpoint/resume.
// usage: dfprp n [c=25] [-L log2L] [-iters k] [-report k] [-prof] [-B gec_block] [-nogec] [-fresh] [-dev i]
//              [--fused]   (chain squarings with the carryFused kernel: two kernels per squaring instead of three)
//              [-diag k]   (timing diagnosis with -iters, results meaningless: 1 no line FFT, 2 no column FFT,
//                           4 no weights/rounding/carries, 8 no twist, 16 no pair squaring; add them up)
//              [-wg k] [-wgt k] [-tg k]   (tuning: work-items per group of the line kernels and of the tail
//                                          kernels, tail columns per group; defaults 128, 128, 2)
//        dfprp -bench [-dev i] [-quick] [-out file.json]
// env:   DFPRP_BACKEND=opencl (use OpenCL even on NVIDIA when built with DFPRP_CUDA)
// build: OpenCL only, or add -DDFPRP_CUDA and link -lcuda -lnvrtc to run on NVIDIA GPUs through CUDA
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <memory>

#include "gpu_backend.h"

struct cplx { double x, y; };
static const double PI = 3.14159265358979323846;

// exp(-2 pi i j / P), using octant symmetry for accuracy
static cplx root(uint64_t j, uint64_t P) {
    j %= P;
    // reduce to angle in [0, 2pi): use symmetry on j/P
    // compute with quarter-turn reduction
    uint64_t q = (j * 4) / P;          // quadrant
    uint64_t r = j * 4 - q * P;        // remainder, angle within quadrant = (pi/2) * r / P
    double c, s;
    if (2 * r <= P) {
        double a = (PI / 2) * (double)r / (double)P;
        c = std::cos(a); s = std::sin(a);
    } else {
        double a = (PI / 2) * (double)(P - r) / (double)P;
        c = std::sin(a); s = std::cos(a);
    }
    // angle = q*pi/2 + theta ; (c, s) = (cos theta, sin theta)
    double C, S;
    switch (q) {
        case 0: C = c; S = s; break;
        case 1: C = -s; S = c; break;
        case 2: C = -c; S = -s; break;
        default: C = s; S = -c; break;
    }
    return {C, -S};
}

// ---- GF(p) and GF(p^2), p = 2^31 - 1
static const uint64_t P31 = 2147483647ull;
static uint64_t mmod(uint64_t a, uint64_t b) { return (a % P31) * (b % P31) % P31; }
static uint64_t mpow(uint64_t a, uint64_t e) {
    uint64_t r = 1;
    a %= P31;
    while (e) { if (e & 1) r = mmod(r, a); a = mmod(a, a); e >>= 1; }
    return r;
}
struct G2 { uint64_t re, im; };
static G2 gmul(G2 a, G2 b) {
    return G2{(mmod(a.re, b.re) + P31 - mmod(a.im, b.im)) % P31, (mmod(a.re, b.im) + mmod(a.im, b.re)) % P31};
}
static G2 gpow(G2 a, uint64_t e) {
    G2 r{1, 0};
    while (e) { if (e & 1) r = gmul(r, a); a = gmul(a, a); e >>= 1; }
    return r;
}
static bool geq(G2 a, G2 b) { return a.re == b.re && a.im == b.im; }
// primitive 2^K-th root of unity g in GF(p^2) with g^(2^(K-3)) = (1 - i)/sqrt2 = (1 - i) 2^15 (so that the
// radix-4/8 butterflies, written for w^(P/4) = -i, match the tables)
static G2 m31root(uint32_t K) {
    const G2 one{1, 0}, t8{32768, P31 - 32768};
    for (uint64_t a = 2;; ++a) {
        G2 y = gpow(G2{a, 1}, 1073741823ull);  // (p^2 - 1) / 2^32
        G2 z = y;
        for (int i = 0; i < 31; ++i) z = gmul(z, z);
        if (geq(z, one)) continue;  // y must have order exactly 2^32
        G2 g = gpow(y, 1ull << (32 - K));
        G2 w8 = gpow(g, 1ull << (K - 3));
        for (uint64_t e = 1; e < 8; e += 2)
            if (geq(gpow(w8, e), t8)) return gpow(g, e);
    }
}
static int64_t invmod(int64_t a, int64_t m) {  // a^-1 mod m, gcd(a, m) = 1
    int64_t g = m, x = 0, x1 = 1, b = a % m;
    if (b < 0) b += m;
    while (b) { int64_t qq = g / b, t = g - qq * b; g = b; b = t; t = x - qq * x1; x = x1; x1 = t; }
    return ((x % m) + m) % m;
}

static uint32_t ilog2(uint64_t v) { uint32_t l = 0; while ((1ull << l) < v) ++l; return l; }

// largest bits/word for FFT length 2^k (see the length choice in main); 0 = length not supported.
// FP64 mode: from round-off surveys on a Radeon 780M (OpenCL), worst maxerr about 0.27 at each cutoff as in the
// default mode. With c = 25 the DWT weights c^(j/L) span a factor 25, which costs FP64 about 2 bits/word, so it holds
// 0.7-1 bit/word less than FP32 + M31 at the same length.
static double maxBitsFor(uint32_t k, bool fp64) {
    if (fp64)
        return k <= 14 ? 17.5 : k == 15 ? 17.25 : k == 16 ? 17.0 : k == 17 ? 16.75 : k == 18 ? 16.4 : k == 19 ? 16.15
             : k == 20 ? 15.8 : k == 21 ? 15.5 : 0;
    return k <= 17 ? 17.7 : k == 18 ? 17.45 : k == 19 ? 17.2 : k == 20 ? 16.95 : k == 21 ? 16.5 : 0;
}
// largest bits/word for FFT length L; 0 = not supported. Besides the powers of two, FP64 mode has 9/8, 5/4 and 3/2
// times a power of two from 64K up (radix-3 and radix-5 column stages; the default mode needs L-th roots of c in
// GF(2^31 - 1), which exist only for powers of two). Their limit is interpolated between the neighbouring powers of
// two, less a margin: round-off checked on a Radeon 780M at the cutoffs.
static double maxBitsL(uint64_t L, bool fp64) {
    if (L < 64 || L > (1u << 21)) return 0;
    if (!(L & (L - 1))) return maxBitsFor(ilog2(L), fp64);
    if (!fp64 || L < 65536) return 0;
    uint64_t p = 1;
    while (2 * p < L) p *= 2;  // p < L < 2 p
    if (L * 8 != p * 9 && L * 4 != p * 5 && L * 2 != p * 3) return 0;
    const double lo = maxBitsFor(ilog2(p), true), hi = maxBitsFor(ilog2(p) + 1, true);
    return lo + (hi - lo) * std::log2((double)L / (double)p) - 0.1;
}
// the FFT lengths of a mode, increasing
static std::vector<uint64_t> fftLengths(bool fp64) {
    std::vector<uint64_t> v;
    for (uint64_t p = 64; p <= (1u << 21); p *= 2) {
        v.push_back(p);
        for (uint64_t q : {p / 8 * 9, p / 4 * 5, p / 2 * 3})
            if (maxBitsL(q, fp64) > 0) v.push_back(q);
    }
    return v;
}
// n within 32 of a multiple of L/4: more round-off, the next length is used
static bool nearFraction(uint64_t n, uint64_t L) {
    if (L < 4096) return false;
    const uint64_t q = L / 4, r = n % q;
    return r < 32 || q - r < 32;
}

// ---- benchmark: dfprp -bench [-dev i] [-quick] [-out file]
// Measures this GPU for every FFT length 16K..2048K. Within one length the time per iteration depends on how digits
// are stored, which depends on n:
//   mode 0: 16-bit digits   n <= 16 L
//   mode 1: 32-bit digits   16 L < n <= the length's cutoff
// so each (length, mode) is measured at an n inside its range, by running this program with -L k, two rounds, taking
// the faster ms/iter of the last quarter of each run (steady state). Prints a table, the speed relative to a Tesla T4
// and the T4-Hours a test costs, and writes JSON. Lengths below 16K are not measured: their tests take seconds, and
// the time per iteration there is close to the 16K time. Works on any GPU dfprp runs on (CUDA or OpenCL).
// Unit of work: 1 T4-Hour = what one Tesla T4 card (running alone) computes in one hour. A test of n costs
// n * T4_REF[length][mode] / 3.6e6 T4-Hours; a GPU's speed in T4-Hours per hour is its "x T4" score.
// T4 reference ms/iter for 2^14 .. 2^21 words, modes 0..1: Kaggle Tesla T4 (CUDA backend, driver 580.178.04),
// mean of the two T4s of one session, each running alone, 2026-11-25 (dfprp -bench).
static const double T4_REF[8][2] = {{0.0226, 0.02275}, {0.0254, 0.0253}, {0.0345, 0.03495}, {0.0591, 0.0592},
                                    {0.1115, 0.1129},  {0.26245, 0.2671}, {0.6413, 0.64455}, {1.32285, 1.3281}};
static const char* const BENCH_MODE[2] = {"16-bit digits", "32-bit digits"};

static int runBench(int argc, char** argv) {
    int dev = 0;
    bool quick = false;
    int fp64Arg = -1;  // -1: as the GPU suggests (FP64 on full-rate FP64 GPUs)
    bool fusedArg = false;
    std::string out;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-dev" && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (a == "-quick") quick = true;
        else if (a == "-out" && i + 1 < argc) out = argv[++i];
        else if (a == "--fp64" || a == "-fp64") fp64Arg = 1;
        else if (a == "--fp32" || a == "-fp32") fp64Arg = 0;
        else if (a == "--fused" || a == "-fused") fusedArg = true;
        else { logFatal("bad arg %s", a.c_str()); return 1; }
    }
    if (fp64Arg < 0) fp64Arg = makeGpu(dev, false)->fp64Fast ? 1 : 0;
    const bool fp64 = fp64Arg == 1;
    const char* const modeArg = fp64 ? (fusedArg ? "--fp64 --fused" : "--fp64") : (fusedArg ? "--fp32 --fused" : "--fp32");
    logInfo("benchmark of the %s mode%s", fp64 ? "FP64" : "FP32+M31", fusedArg ? ", carryFused" : "");
    if (out.empty()) out = "dfprp_bench_dev" + std::to_string(dev) + ".json";
    const double scale = quick ? 0.25 : 1.0;
    const uint32_t K0 = 14, K1 = 21;
    const long long baseIters[8] = {24000, 18000, 12000, 9000, 6000, 3000, 1600, 800};
    struct Row { uint32_t k, mode; uint64_t L, n, nFrom, nTo; double ms[2]; double best; double maxerr; std::string opts; };
    std::vector<Row> rows;
    for (uint32_t k = K0; k <= K1; ++k) {
        const uint64_t L = 1ull << k;
        const uint64_t top = (uint64_t)((double)L * maxBitsFor(k, fp64));
        const uint64_t lo = (k > 6) ? (uint64_t)((double)(L / 2) * maxBitsFor(k - 1, fp64)) + 1 : 1;  // smallest n using L
        const uint64_t edges[3] = {lo, 16 * L + 1, top + 1};
        for (uint32_t mode = 0; mode < 2; ++mode) {
            const uint64_t from = std::max(edges[mode], lo), to = std::min(edges[mode + 1] - 1, top);
            if (from > to) continue;
            uint64_t n = mode == 1 ? to : from + (to - from) * 3 / 4;  // inside the range, away from its edges
            if (n % 2 == 0) --n;
            while (nearFraction(n, L) || n > to) n -= 2;
            rows.push_back(Row{k, mode, L, n, from, to, {0, 0}, 0, 0, ""});
        }
    }
    std::string device = "?";
    std::string exe = argv[0];
    for (int round = 0; round < 2; ++round) {
        for (auto& r : rows) {
            const long long it = std::max<long long>(200, (long long)(baseIters[r.k - K0] * scale)) / 4 * 4;
            char cmd[2048];
#ifdef _WIN32
            std::snprintf(cmd, sizeof(cmd), "\"\"%s\" %llu -L %u -iters %lld -report %lld -dev %d %s 2>&1\"", exe.c_str(),
                          (unsigned long long)r.n, r.k, it, it / 4, dev, modeArg);
            FILE* f = _popen(cmd, "r");
#else
            std::snprintf(cmd, sizeof(cmd), "\"%s\" %llu -L %u -iters %lld -report %lld -dev %d %s 2>&1", exe.c_str(),
                          (unsigned long long)r.n, r.k, it, it / 4, dev, modeArg);
            FILE* f = popen(cmd, "r");
#endif
            if (!f) { logFatal("cannot start %s", exe.c_str()); return 1; }
            char line[4096];
            double last = 0, err = 0;
            std::string log;
            while (std::fgets(line, sizeof(line), f)) {
                log += line;
                std::string s = logMessage(line);  // without the time stamp
                while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
                if (s.rfind("device:", 0) == 0) device = s.substr(8);
                if (s.rfind("options:", 0) == 0) r.opts = s.substr(9);
                double ms, e;
                long long a, b;
                if (std::sscanf(s.c_str(), "plain iter %lld/%lld %lf ms/iter maxerr %lf", &a, &b, &ms, &e) == 4) {
                    last = ms;
                    err = std::max(err, e);
                }
            }
#ifdef _WIN32
            _pclose(f);
#else
            pclose(f);
#endif
            if (last <= 0) {
                logFatal("FFT %lluK n=%llu failed:", (unsigned long long)(r.L >> 10), (unsigned long long)r.n);
                std::fputs(log.c_str(), stderr);
                return 1;
            }
            r.ms[round] = last;
            r.maxerr = std::max(r.maxerr, err);
            logInfo("round %d  FFT %5lluK  n=%-9llu %9.4f ms/iter  [%s]", round + 1, (unsigned long long)(r.L >> 10),
                    (unsigned long long)r.n, last, r.opts.c_str());
        }
    }
    for (auto& r : rows) r.best = std::min(r.ms[0], r.ms[1]);
    bool haveRef = true;
    for (auto& r : rows) haveRef = haveRef && T4_REF[r.k - K0][r.mode] > 0;
    logInfo("dfprp benchmark  device: %s", device.c_str());
    logInfo("  FFT    n range                 test n      ms/iter (2 rounds)   best     %s mode",
            haveRef ? " x T4  T4-Hours/test " : "");
    double lsum = 0;
    for (auto& r : rows) {
        char row[256], ref4[64] = "";
        if (haveRef) {
            const double ref = T4_REF[r.k - K0][r.mode], rel = ref / r.best;
            lsum += std::log(rel);
            std::snprintf(ref4, sizeof(ref4), "  %5.2f  %10.4f", rel, (double)r.n * ref / 3.6e6);
        }
        std::snprintf(row, sizeof(row), "  %5lluK %9llu..%-9llu  %9llu  %8.4f %8.4f  %8.4f%s   %s",
                      (unsigned long long)(r.L >> 10), (unsigned long long)r.nFrom, (unsigned long long)r.nTo,
                      (unsigned long long)r.n, r.ms[0], r.ms[1], r.best, ref4, BENCH_MODE[r.mode]);
        logInfo("%s", row);
    }
    const double score = haveRef ? std::exp(lsum / rows.size()) : 0;
    if (haveRef)
        logInfo("overall: %.3f x Tesla T4 (geometric mean over all lengths and modes) = %.3f T4-Hours per hour on this GPU",
                score, score);
    else logInfo("overall: T4 reference not set yet (these numbers become it when measured on a T4)");
    FILE* j = std::fopen(out.c_str(), "w");
    if (j) {
        std::string dv;
        for (char ch : device) { if (ch == '"' || ch == '\\') dv += '\\'; dv += ch; }
        std::fprintf(j, "{\n  \"program\": \"dfprp\",\n  \"c\": 25,\n  \"arithmetic\": \"%s\",\n  \"device\": \"%s\",\n"
                        "  \"t4_relative\": %.4f,\n", fp64 ? "FP64" : "FP32+M31", dv.c_str(), score);
        std::fprintf(j, "  \"modes\": [\"%s\", \"%s\"],\n", BENCH_MODE[0], BENCH_MODE[1]);
        std::fprintf(j, "  \"points\": [\n");
        for (size_t i = 0; i < rows.size(); ++i) {
            const Row& r = rows[i];
            const double ref = T4_REF[r.k - K0][r.mode];
            std::fprintf(j,
                         "    {\"fft\": %llu, \"mode\": %u, \"n_from\": %llu, \"n_to\": %llu, \"test_n\": %llu, "
                         "\"ms_per_iter\": %.5f, \"rounds\": [%.5f, %.5f], \"maxerr\": %.4f, \"t4_ms_per_iter\": %.5f}%s\n",
                         (unsigned long long)r.L, r.mode, (unsigned long long)r.nFrom, (unsigned long long)r.nTo,
                         (unsigned long long)r.n, r.best, r.ms[0], r.ms[1], r.maxerr, ref, i + 1 < rows.size() ? "," : "");
        }
        std::fprintf(j, "  ]\n}\n");
        std::fclose(j);
        logInfo("wrote %s", out.c_str());
    }
    return 0;
}

static const char* const VERSION = "1.0";
static const char* const DEVELOPED = "2026.11.25";

// CRC-32 as zlib computes it (polynomial 0xEDB88320, initial and final XOR 0xFFFFFFFF)
static uint32_t crc32Text(const std::string& s) {
    uint32_t c = 0xFFFFFFFFu;
    for (unsigned char ch : s) {
        c ^= ch;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return c ^ 0xFFFFFFFFu;
}

int main(int argc, char** argv) {
    logInfo("Starting dfprp v%s, Developed on %s", VERSION, DEVELOPED);
    logInfo("All Purpose k*b^n+c PRP tester on GPU");
    if (argc >= 2 && std::string(argv[1]) == "-bench") return runBench(argc, argv);
    if (argc < 2) {
        std::printf("usage: dfprp n [c=25] [-L log2L] [-iters k] [-report k] [-prof] [-B gec_block] [-nogec] [-fresh] [-dev i]\n"
                    "             [--fp64 | --fp32] [--fused] [-wg k] [-wgt k] [-tg k]\n"
                    "       dfprp -bench [-dev i] [-quick] [-out file.json] [--fp64 | --fp32] [--fused]\n");
        return 1;
    }
    const uint32_t n = (uint32_t)std::atoi(argv[1]);
    int ai = 2;
    long long cc = 25;
    if (argc > 2 && argv[2][0] != '-') { cc = std::atoll(argv[2]); ai = 3; }
    int logL = 0;
    long long lenArg = 0;  // -len: the FFT length itself
    long long iters_limit = 0;
    bool prof = false;
    int devIdx = 0;
    long long report = 100000;
    int GB = 1000;  // Gerbicz block size (check every GB^2 iterations)
    bool gec = true, resume = true;
    int fp64Arg = -1;  // -1: FP64 on GPUs with full-rate FP64, FP32+M31 elsewhere; --fp64 / --fp32 force one
    bool fused = false;  // --fused: chain squarings with carryFused
    int wgArg = 0, wgtArg = 0, tgArg = 0;  // -wg, -wgt, -tg: 0 = default
    int diag = 0;  // -diag: parts of the kernels switched off, to see where the time goes
    for (; ai < argc; ++ai) {
        std::string a = argv[ai];
        if (a == "--fp64" || a == "-fp64") fp64Arg = 1;
        else if (a == "--fp32" || a == "-fp32") fp64Arg = 0;
        else if (a == "-L" && ai + 1 < argc) logL = std::atoi(argv[++ai]);
        else if (a == "-len" && ai + 1 < argc) lenArg = std::atoll(argv[++ai]);
        else if (a == "-iters" && ai + 1 < argc) iters_limit = std::atoll(argv[++ai]);
        else if (a == "-prof") prof = true;
        else if (a == "-dev" && ai + 1 < argc) devIdx = std::atoi(argv[++ai]);
        else if (a == "-report" && ai + 1 < argc) report = std::atoll(argv[++ai]);
        else if (a == "-B" && ai + 1 < argc) GB = std::atoi(argv[++ai]);
        else if (a == "-nogec") gec = false;
        else if (a == "-fresh") resume = false;
        else if (a == "--fused" || a == "-fused") fused = true;
        else if (a == "-wg" && ai + 1 < argc) wgArg = std::atoi(argv[++ai]);
        else if (a == "-wgt" && ai + 1 < argc) wgtArg = std::atoi(argv[++ai]);
        else if (a == "-tg" && ai + 1 < argc) tgArg = std::atoi(argv[++ai]);
        else if (a == "-diag" && ai + 1 < argc) diag = std::atoi(argv[++ai]);
        else { logFatal("bad arg %s", a.c_str()); return 1; }
    }
    if (diag && (diag < 0 || diag > 31 || iters_limit <= 0)) {
        logFatal("-diag takes 1..31 and needs -iters: it only times the kernels, the results are meaningless");
        return 1;
    }
    // ---- GPU: CUDA on NVIDIA (when built with DFPRP_CUDA), OpenCL otherwise. The arithmetic mode: FP64 on GPUs with
    // full-rate FP64 (or --fp64), FP32 + M31 elsewhere (or --fp32).
    std::unique_ptr<Gpu> gpu = makeGpu(devIdx, prof);
    const bool fp64 = fp64Arg >= 0 ? fp64Arg == 1 : gpu->fp64Fast;

    // FFT length L = 2^k (M31 has only power-of-two roots here). Largest bits/word for each length (maxBitsFor).
    // FP32 + M31, from round-off surveys on Kaggle T4 (CUDA) and a Radeon 780M (OpenCL), 2-3 n per point, chosen so
    // that the worst maxerr at every cutoff is about the same (~0.27): 128K and shorter 17.7, 256K 17.45
    // (n <= 4,574,412), 512K 17.2 (9,017,753), 1024K 16.95 (17,773,363), 2048K 16.5 (34,603,008).
    // Longer lengths were not measured, so larger n are refused.
    // n just below L * q / 4 (q integer) has an almost periodic digit-width pattern and ~0.05-0.15 more round-off at
    // the same bits/word, so within 32 of such a point the next length is used. -L k forces L = 2^k (the benchmark),
    // -len L any length of the mode. FP64 mode has lengths between the powers of two (maxBitsL).
    uint64_t L = 0;
    if (lenArg) {
        if (maxBitsL((uint64_t)lenArg, fp64) <= 0) {
            logFatal("-len %lld: not an FFT length of %s mode", lenArg, fp64 ? "FP64" : "FP32+M31");
            return 1;
        }
        L = (uint64_t)lenArg;
    } else if (logL) {
        L = 1ull << logL;
    } else {
        const std::vector<uint64_t> cands = fftLengths(fp64);
        L = 1ull << 22;  // refused below when no length fits
        for (size_t i = 0; i < cands.size(); ++i)
            if ((double)n / (double)cands[i] <= maxBitsL(cands[i], fp64)) {
                L = nearFraction(n, cands[i]) && i + 1 < cands.size() ? cands[i + 1] : cands[i];
                break;
            }
    }
    if (L > (1u << 21)) {  // longer lengths have not been measured
        logFatal("n = %u is too large: the longest FFT length measured is 2048K (n up to %llu in this mode)", n,
                 (unsigned long long)((double)(1u << 21) * maxBitsFor(21, fp64)));
        return 2;
    }
    // A checkpoint keeps the digits of the FFT length it was written with. Resuming on a GPU that would pick another
    // length (the other arithmetic mode), keep the checkpoint's length when it is a longer one or within this mode's
    // bits/word limit; otherwise the checkpoint cannot be used here.
    char ckname[128];
    std::snprintf(ckname, sizeof(ckname), "dfprp_%u_%lld.ckpt", n, cc);
    if (gec && iters_limit == 0 && resume && !logL && !lenArg) {
        if (FILE* f = std::fopen(ckname, "rb")) {
            uint64_t hdr[4];
            if (std::fread(hdr, 8, 4, f) == 4 && hdr[0] == n && hdr[1] == (uint64_t)cc && hdr[2] != L) {
                const uint64_t Lc = hdr[2];
                const double lim = maxBitsL(Lc, fp64);  // 0: not a length of this mode
                if (lim > 0 && (Lc > L || (double)n / (double)Lc <= lim)) {
                    logInfo("using the checkpoint's FFT length %llu (this mode would pick %llu)",
                            (unsigned long long)Lc, (unsigned long long)L);
                    L = Lc;
                } else {
                    logWarn("the checkpoint %s is for FFT length %llu, which %s mode cannot use here: starting over", ckname,
                            (unsigned long long)Lc, fp64 ? "FP64" : "FP32+M31");
                }
            }
            std::fclose(f);
        }
    }
    // four-step layout: W x H complex elements (W = 512 lines, wider when H would pass 1024), TG tail columns per
    // work-group, WG work-items; W=512 TG=2 WG=128 was the fastest on Kaggle T4. -wg / -wgt / -tg override them:
    // a big card (V100) runs a 256K test far below its capacity, so the time of a kernel is the time of one
    // work-group, and more work-items per group shorten that.
    const uint64_t NC = L / 2;
    uint32_t W = 512;
    while (W > 2 && (NC % W != 0 || NC / W < 2)) W >>= 1;
    while (NC / W > 1024 && NC % (2 * W) == 0) W *= 2;  // tail LDS: 32*TG*H bytes
    const uint32_t H = (uint32_t)(NC / W);
    uint32_t TGc = 2;
    while (TGc > 1 && (2 * TGc * H > 2048 || (W / 2) % TGc)) TGc >>= 1;  // tail LDS = 32 * TG * H bytes
    if (tgArg) {
        if (tgArg < 1 || (tgArg & (tgArg - 1)) || (W / 2) % (uint32_t)tgArg || 2ull * tgArg * H > 2048) {
            logFatal("-tg %d: must be a power of two dividing W/2 = %u with 2*tg*H <= 2048 (H = %u)", tgArg, W / 2, H);
            return 1;
        }
        TGc = (uint32_t)tgArg;
    }
    const uint32_t WGc = wgArg ? (uint32_t)wgArg : 128, WGTc = wgtArg ? (uint32_t)wgtArg : WGc;
    for (uint32_t v : {WGc, WGTc})
        if (v < 16 || (v & (v - 1)) || v > gpu->maxWG) {
            logFatal("-wg / -wgt %u: must be a power of two from 16 to %u on this device", v, (unsigned)gpu->maxWG);
            return 1;
        }
    char wgt[32] = "";
    if (WGTc != WGc) std::snprintf(wgt, sizeof(wgt), " WGT=%u", WGTc);
    logInfo("n=%u c=%lld  L=%llu (%.3f bits/word)  W=%u H=%u TG=%u WG=%u%s  [%s]", n, cc, (unsigned long long)L,
            (double)n / L, W, H, TGc, WGc, wgt, fp64 ? "FP64" : "FP32+M31");
    // Stockham stages of a line FFT (radix 3 and 5 first, then 8, 4, 2), as STW(R, PS) / STH(R, PS) items for dfprp.cl
    auto stages = [](uint32_t P, const char* tag) {
        std::string out;
        uint32_t ps = 1, rest = P;
        auto add = [&](uint32_t R) { char b[64]; std::snprintf(b, sizeof(b), "%s(%u,%u) ", tag, R, ps); out += b; ps *= R; rest /= R; };
        while (rest % 3 == 0) add(3);  // FP64 lengths 9/8 and 3/2 times a power of two
        while (rest % 5 == 0) add(5);  // 5/4 times a power of two
        uint32_t e = 0;
        while ((1u << e) < rest) ++e;
        uint32_t n8 = e / 3, n4 = 0, n2 = 0;
        if (e % 3 == 2) n4 = 1;
        else if (e % 3 == 1) { if (n8) { --n8; n4 = 2; } else n2 = 1; }  // prefer 8^k*4*4 over 8^k*2
        while (n8--) add(8);
        while (n4--) add(4);
        while (n2--) add(2);
        if (rest != 1) { logFatal("unsupported length %u", P); std::exit(1); }
        return out;
    };

    // ---- kernels
    std::string exe_dir = argv[0];
    auto pos = exe_dir.find_last_of("\\/");
    exe_dir = pos == std::string::npos ? "" : exe_dir.substr(0, pos + 1);
    std::ifstream kf(exe_dir + "dfprp.cl");
    if (!kf) { logFatal("cannot open dfprp.cl"); return 1; }
    std::stringstream ss;
    ss << kf.rdbuf();
    const uint32_t NH = (uint32_t)(L / 512 + 2);
    // digits are stored as 16-bit pairs when every (balanced) digit fits in int16, i.e. n <= 16 L
    const bool dig16 = (n + L - 1) / L <= 16;
    const size_t DB = dig16 ? 4 : 8;  // bytes per element of the digit array
    logInfo("options: digits %s, %s%s", dig16 ? "16-bit" : "32-bit", fp64 ? "FP64" : "FP32+M31",
            fused ? ", carryFused" : "");
    uint32_t MUc = 0;
    for (uint32_t u = 1; u < 31; ++u) if ((L % 31) * u % 31 == 1) MUc = u;
    {
        char b[512];
        std::snprintf(b, sizeof(b),
                      "#define W %uu\n#define H %uu\n#define NEXP %uu\n#define CC %lldL\n#define TG %uu\n#define NH %uu\n"
                      "#define WGW %u\n#define WGT %u\n#define MU %uu\n#define LOGN %uu\n",
                      W, H, n, cc, TGc, NH, WGc, WGTc, MUc, ilog2(NC));
        std::string src = b;
        if (dig16) src += "#define DIG16 1\n";
        if (fp64) src += "#define FP64 1\n";
        if (diag) {
            logWarn("-diag %d: parts of the kernels are switched off, the residue below is meaningless", diag);
            src += "#define DIAG " + std::to_string(diag) + "\n";
        }
        src += "#define WSTAGES " + (diag & 1 ? std::string() : stages(W, "STW")) + "\n";
        src += "#define HSTAGES " + (diag & 2 ? std::string() : stages(H, "STH")) + "\n";
        src += ss.str();
        std::string log;
        if (!gpu->build(src, log)) {
            if (gpu->backend == "OpenCL") {
                logFatal("kernel build failed (OpenCL):");
                std::fputs(log.c_str(), stderr);
                return 1;
            }
            // e.g. a GPU the installed CUDA toolkit no longer compiles for: the OpenCL driver may still run it
            logWarn("kernel build failed (%s), falling back to OpenCL:", gpu->backend.c_str());
            std::fputs(log.c_str(), stdout);
            gpu.reset(new GpuCL(devIdx, prof));
            log.clear();
            if (!gpu->build(src, log)) {
                logFatal("kernel build failed (OpenCL):");
                std::fputs(log.c_str(), stderr);
                return 1;
            }
        }
    }
    GpuKernel kF = gpu->kernel("fwdW"), kT = gpu->kernel("tail"), kTF = gpu->kernel("tailFwd");
    GpuKernel kTM = gpu->kernel("tailMul"), kI = gpu->kernel("invW"), kCF = gpu->kernel("carryFused");

    // ---- tables: twiddles as (FP32 complex, GF(p^2) element) or, in FP64 mode, double complex; weights as (FP32
    // factor, GF(p) factor) or a double. Both kinds of entry take the same room (16 and 8 bytes).
    if (!fp64 && mpow((uint64_t)cc % P31, (P31 - 1) / 2) != 1) {
        logFatal("c = %lld is not a square mod 2^31-1: its L-th root does not exist (try --fp64)", cc);
        return 1;
    }
    struct hc { float a, b; uint32_t c, d; };
    struct dc { double x, y; };
    static_assert(sizeof(hc) == 16 && sizeof(dc) == 16, "a twiddle entry is 16 bytes in both modes");
    std::vector<hc> twW(W), twH(H), twN1(W), twN2(H);
    if (fp64) {
        auto tod = [](cplx v) { hc h; dc d{v.x, v.y}; std::memcpy(&h, &d, 16); return h; };
        for (uint32_t i = 0; i < W; ++i) { twW[i] = tod(root(i, W)); twN1[i] = tod(root(i, NC)); }
        for (uint32_t i = 0; i < H; ++i) { twH[i] = tod(root(i, H)); twN2[i] = tod(root((uint64_t)W * i, NC)); }
    } else {
        const G2 gN = m31root(ilog2(NC));
        auto toh = [](cplx v, G2 m) { return hc{(float)v.x, (float)v.y, (uint32_t)m.re, (uint32_t)m.im}; };
        for (uint32_t i = 0; i < W; ++i) {
            twW[i] = toh(root(i, W), gpow(gN, (NC / W) * (uint64_t)i));
            twN1[i] = toh(root(i, NC), gpow(gN, i));
        }
        for (uint32_t i = 0; i < H; ++i) {
            twH[i] = toh(root(i, H), gpow(gN, (NC / H) * (uint64_t)i));
            twN2[i] = toh(root((uint64_t)W * i, NC), gpow(gN, (uint64_t)W * i));
        }
    }
    const uint32_t WSn = 512;
    std::vector<float> WTAB(2 * (2 * NH + 2 * WSn), 0.f);
    std::vector<uint32_t> ITAB(2 * NH + 2 * WSn, 0);
    {
        const double log2c = std::log2((double)cc);
        uint64_t kappa = 1, ikappa = 1;
        if (!fp64) {
            const int64_t half = (int64_t)(P31 - 1) / 2;  // odd; the order of c divides it
            kappa = mpow((uint64_t)cc, (uint64_t)invmod((int64_t)(L % half), half));  // c^(1/L)
            if (mpow(kappa, L) != (uint64_t)cc % P31) { logFatal("c^(1/L) failed"); return 1; }
            ikappa = mpow(kappa, P31 - 2);
        }
        auto put = [&](size_t idx, double v, uint64_t m) {
            if (fp64) { std::memcpy(&WTAB[2 * idx], &v, 8); return; }
            WTAB[2 * idx] = (float)v;
            uint32_t mb = (uint32_t)m;
            std::memcpy(&WTAB[2 * idx + 1], &mb, 4);
        };
        for (uint32_t jh = 0; jh < NH; ++jh) {
            uint64_t x = (uint64_t)n * jh * WSn;
            uint64_t r = x % L, f = x / L;
            ITAB[jh] = (uint32_t)r;
            ITAB[NH + WSn + jh] = (uint32_t)f;
            double wv = std::exp2(-(double)r / (double)L + (double)jh * WSn * log2c / (double)L);
            put(jh, wv, mpow(kappa, (uint64_t)jh * WSn));
            put(NH + WSn + jh, 1.0 / (wv * (double)NC), mpow(ikappa, (uint64_t)jh * WSn));
        }
        for (uint32_t jl = 0; jl < WSn; ++jl) {
            uint64_t x = (uint64_t)n * jl;
            uint64_t r = x % L, f = x / L;
            ITAB[NH + jl] = (uint32_t)r;
            ITAB[2 * NH + WSn + jl] = (uint32_t)f;
            double wv = std::exp2(-(double)r / (double)L + (double)jl * log2c / (double)L);
            put(NH + jl, wv, mpow(kappa, jl));
            put(2 * NH + WSn + jl, 1.0 / wv, mpow(ikappa, jl));
        }
    }

    auto mk = [&](size_t bytes, const void* init) { return gpu->alloc(bytes, init); };
    GpuBuf bTwW = mk(16 * W, twW.data()), bTwH = mk(16 * H, twH.data());
    GpuBuf bTwN1 = mk(16 * W, twN1.data()), bTwN2 = mk(16 * H, twN2.data());
    GpuBuf bWT = mk(4 * WTAB.size(), WTAB.data()), bIWT = bWT;
    // Per element (position h W + w, element m = h + H w): digit widths, weight exponents and GF(p) weight rotations
    // packed in one word (layout in dfprp.cl), from the same tables and rules the weights are built with, so that
    // the kernels do no position arithmetic.
    std::vector<uint32_t> PTAB(NC);
    {
        auto bpos = [&](uint64_t j, uint32_t& ce, uint32_t& rs) {
            const uint64_t jh = j / WSn, jl = j % WSn;
            rs = ITAB[jh] + ITAB[NH + jl];
            ce = rs == 0 ? 0u : (rs <= L ? 1u : 2u);
            return ITAB[NH + WSn + jh] + ITAB[2 * NH + WSn + jl] + ce;
        };
        auto wrot = [&](uint32_t ce, uint32_t rs) {  // the GF(p) weight 2^((ce L - rs)/L) as a rotation
            return fp64 ? 0u : ((ce * (uint32_t)(L % 31) + 62u - rs % 31u) % 31u * MUc) % 31u;
        };
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t w = 0; w < W; ++w) {
                const uint64_t m = h + (uint64_t)H * w;
                uint32_t ce0, ce1, ce2, ce4, rs0, rs1, rs2, rs4;
                const uint32_t B0 = bpos(2 * m, ce0, rs0), B1 = bpos(2 * m + 1, ce1, rs1);
                const uint32_t B2 = bpos(2 * m + 2, ce2, rs2), B4 = bpos(2 * m + 4, ce4, rs4);
                const uint32_t w0 = B1 - B0, w1 = B2 - B1, e = B4 - B2;
                if (w0 > 63 || w1 > 63 || e > 63 || e == 0) { logFatal("digit widths out of range"); return 1; }
                PTAB[(size_t)h * W + w] =
                    ce0 | ce1 << 2 | wrot(ce0, rs0) << 4 | wrot(ce1, rs1) << 9 | w0 << 14 | w1 << 20 | e << 26;
            }
    }
    GpuBuf bIT = mk(4 * PTAB.size(), PTAB.data());
    GpuBuf bA = mk(16 * NC, nullptr), bA2 = mk(16 * NC, nullptr);
    uint32_t zero = 0;
    GpuBuf bErr = mk(4, &zero);
    // carryFused: the carries in transit (one packed word per element) and one flag per line + a failure flag
    std::vector<uint32_t> flagsH(H + 1, 0);
    GpuBuf bSh = mk(8 * NC, nullptr), bFlags = mk(4 * (H + 1), flagsH.data());
    std::function<void()> flush = [] {};  // writes back the digits of a number whose squarings are chained

    struct Num { GpuBuf D, CY; };
    std::vector<int32_t> Dh(2 * NC, 0);
    std::vector<int64_t> CYh(2 * NC, 0);  // host copy of the carries: (low, high) per element, always 64-bit
    // on the GPU each element's carry is one 64-bit word: lo in bits 24..63, q2 in bits 0..23
    std::vector<int64_t> CYp(NC);
    auto readCY = [&](GpuBuf b) {
        gpu->read(b, 8 * NC, CYp.data());
        for (size_t i = 0; i < NC; ++i) {
            CYh[2 * i] = CYp[i] >> 24;
            CYh[2 * i + 1] = (int64_t)((uint64_t)CYp[i] << 40) >> 40;
        }
    };
    auto writeCY = [&](GpuBuf b, const int64_t* src) {
        for (size_t i = 0; i < NC; ++i)
            CYp[i] = (int64_t)(((uint64_t)src[2 * i] << 24) | ((uint64_t)src[2 * i + 1] & 0xFFFFFFull));
        gpu->write(b, 0, 8 * NC, CYp.data());
    };
    // digits on the GPU are int32 or int16 pairs (DB bytes per element); the host always keeps int32 (Dh)
    std::vector<int16_t> D16(dig16 ? 2 * NC : 0);
    auto readD = [&](GpuBuf b) {
        if (!dig16) { gpu->read(b, 8 * NC, Dh.data()); return; }
        gpu->read(b, 4 * NC, D16.data());
        for (size_t i = 0; i < 2 * NC; ++i) Dh[i] = D16[i];
    };
    auto writeD = [&](GpuBuf b, const int32_t* src) {
        if (!dig16) { gpu->write(b, 0, 8 * NC, src); return; }
        for (size_t i = 0; i < 2 * NC; ++i) D16[i] = (int16_t)src[i];
        gpu->write(b, 0, 4 * NC, D16.data());
    };
    auto mkNum = [&]() { return Num{mk(DB * NC, nullptr), mk(8 * NC, nullptr)}; };
    auto setSmall = [&](Num a, int v) {  // a = v (small)
        flush();
        std::vector<int32_t> d(2 * NC, 0);
        std::vector<int64_t> cy(2 * NC, 0);
        d[0] = v;
        writeD(a.D, d.data());
        writeCY(a.CY, cy.data());
    };
    auto copyNum = [&](Num dst, Num src) {
        flush();
        gpu->copy(dst.D, src.D, DB * NC);
        gpu->copy(dst.CY, src.CY, 8 * NC);
    };
    Num X = mkNum(), Dg = mkNum(), Xs = mkNum(), Tg = mkNum();

    for (GpuKernel k : {kT, kTF, kTM}) {
        gpu->setArg(k, 1, bTwH);
        gpu->setArg(k, 2, bTwN1);
        gpu->setArg(k, 3, bTwN2);
    }
    gpu->setArg(kT, 0, bA);
    gpu->setArg(kTF, 0, bA2);
    gpu->setArg(kTM, 0, bA);
    gpu->setArg(kTM, 4, bA2);
    gpu->setArg(kF, 2, bWT);
    gpu->setArg(kF, 4, bTwW);
    gpu->setArg(kF, 5, bTwN1);
    gpu->setArg(kF, 6, bTwN2);
    gpu->setArg(kI, 0, bA);
    gpu->setArg(kI, 3, bIWT);
    gpu->setArg(kI, 4, bTwW);
    gpu->setArg(kI, 5, bTwN1);
    gpu->setArg(kI, 6, bTwN2);
    gpu->setArg(kI, 8, bErr);
    gpu->setArg(kI, 9, bIT);
    gpu->setArg(kF, 7, bIT);
    gpu->setArg(kCF, 0, bA);
    gpu->setArg(kCF, 1, bSh);
    gpu->setArg(kCF, 2, bWT);
    gpu->setArg(kCF, 3, bTwW);
    gpu->setArg(kCF, 4, bTwN1);
    gpu->setArg(kCF, 5, bTwN2);
    gpu->setArg(kCF, 7, bErr);
    gpu->setArg(kCF, 8, bIT);
    gpu->setArg(kCF, 9, bFlags);

    const size_t WGS = WGc, WGTS = WGTc;
    const size_t gF = H, gT = W / (2 * TGc), gI = H;  // work-groups per kernel
    GpuBuf curF, curFout, curI;
    int curMul = -1;
    bool profNow = false;
    double tF = 0, tT = 0, tI = 0, tCF = 0;
    long long nprof = 0;
    auto enq = [&](GpuKernel k, size_t groups, double* acc) {
        const bool tailK = k.id == kT.id || k.id == kTF.id || k.id == kTM.id;
        gpu->launch(k, groups, tailK ? WGTS : WGS, profNow ? acc : nullptr);
    };
    auto fwd = [&](Num a, GpuBuf out) {
        if (!(curF == a.D)) {
            gpu->setArg(kF, 0, a.D);
            gpu->setArg(kF, 1, a.CY);
            curF = a.D;
        }
        if (!(curFout == out)) { gpu->setArg(kF, 3, out); curFout = out; }
        enq(kF, gF, &tF);
    };
    auto inv = [&](Num a, int mulc) {
        if (!(curI == a.D)) {
            gpu->setArg(kI, 1, a.D);
            gpu->setArg(kI, 2, a.CY);
            curI = a.D;
        }
        if (mulc != curMul) { gpu->setArg(kI, 7, (int32_t)mulc); curMul = mulc; }
        enq(kI, gI, &tI);
    };
    // --fused: consecutive squarings of one number are chained. After the tail kernel the number stays in bA; the
    // next squaring of it starts with carryFused (inverse line FFT + carries of the previous squaring, forward line
    // FFT of this one) instead of invW + fwdW. flush() ends a chain with invW, which writes the digits back; every
    // other use of a number calls it first.
    bool chain = false;
    Num chainNum{};
    int chainMul = 1, curMulCF = -1;
    uint32_t epoch = 0;
    const size_t gCF = (size_t)H + 2;
    flush = [&]() {
        if (chain) {
            chain = false;
            inv(chainNum, chainMul);
        }
    };
    auto sqr = [&](Num a, int mulc) {  // a = a^2 * mulc
        if (chain && chainNum.D == a.D) {
            if (chainMul != curMulCF) { gpu->setArg(kCF, 6, (int32_t)chainMul); curMulCF = chainMul; }
            gpu->setArg(kCF, 10, ++epoch);
            enq(kCF, gCF, &tCF);
        } else {
            flush();
            fwd(a, bA);
        }
        enq(kT, gT, &tT);
        if (fused) {
            chain = true;
            chainNum = a;
            chainMul = mulc;
        } else {
            inv(a, mulc);
        }
    };
    // true when a carryFused work-group gave up waiting for its neighbours' carries (work-groups not started in
    // order on this driver): everything since the last check is void, and carryFused is not used any more
    auto fusedFailed = [&]() {
        if (!fused) return false;
        gpu->read(bFlags, 4 * (H + 1), flagsH.data());
        if (!flagsH[H]) return false;
        logWarn("carryFused: a work-group waited too long for its neighbours' carries; going on without --fused");
        fused = chain = false;
        return true;
    };
    auto mul = [&](Num a, Num b, int mulc) {  // a = a * b * mulc
        flush();
        fwd(b, bA2);
        enq(kTF, gT, &tT);
        fwd(a, bA);
        enq(kTM, gT, &tT);
        inv(a, mulc);
    };
    auto throttle = [&]() { gpu->throttle(); };

    // ---- canonical residue (host): X = sum d_j 2^B_j + sum CY_m 2^B_(2m+2), reduced into [0, N)
    const size_t K = (n + 31) / 32 + 1;
    auto Bj = [&](uint64_t j) { return ((uint64_t)n * j + L - 1) / L; };
    auto canon = [&](Num a) {
        flush();
        readD(a.D);
        readCY(a.CY);
        std::vector<int64_t> acc(K + 3, 0);
        auto addAt = [&](uint64_t off, int64_t v) {
            size_t i = off >> 5;
            int sh = off & 31;
            int64_t lo = v & 0xFFFFFFFFll, hi = v >> 32;
            uint64_t los = (uint64_t)lo << sh;
            acc[i] += (int64_t)(los & 0xFFFFFFFFull);
            acc[i + 1] += (int64_t)(los >> 32);
            int64_t hs = hi * (1ll << sh);
            acc[i + 1] += hs & 0xFFFFFFFFll;
            acc[i + 2] += hs >> 32;
        };
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t w = 0; w < W; ++w) {
                uint64_t m = h + (uint64_t)H * w, p = (uint64_t)h * W + w;
                addAt(Bj(2 * m), Dh[2 * p]);
                addAt(Bj(2 * m + 1), Dh[2 * p + 1]);
                addAt(Bj(2 * m + 2), CYh[2 * p]);
                addAt(Bj(2 * m + 4), CYh[2 * p + 1]);
            }
        std::vector<uint32_t> limb(K, 0);
        int64_t top = 0;
        auto normalize = [&]() {
            int64_t carry = 0;
            for (size_t i = 0; i < K; ++i) {
                int64_t t = acc[i] + carry;
                limb[i] = (uint32_t)(t & 0xFFFFFFFFll);
                carry = t >> 32;
            }
            for (size_t i = K; i < acc.size(); ++i) carry += acc[i] * (1ll << (32 * (i - K)));
            top = carry;
        };
        normalize();
        const uint32_t nl = n / 32, nb = n % 32;
        for (int round = 0; round < 8; ++round) {
            int64_t hi = (int64_t)(limb[nl] >> nb);
            int sh = 32 - nb;
            for (size_t i = nl + 1; i < K; ++i) { hi += (int64_t)limb[i] << sh; sh += 32; }
            hi += top * (1ll << sh);
            if (hi == 0) break;
            limb[nl] &= (nb ? ((1u << nb) - 1) : 0u);
            for (size_t i = nl + 1; i < K; ++i) limb[i] = 0;
            std::fill(acc.begin(), acc.end(), 0);
            for (size_t i = 0; i < K; ++i) acc[i] = limb[i];
            int64_t add = hi * cc;
            acc[0] += add & 0xFFFFFFFFll;
            acc[1] += add >> 32;
            normalize();
        }
        std::vector<uint32_t> t(limb);
        uint64_t carry = (uint64_t)cc;
        for (size_t i = 0; i < K && carry; ++i) {
            uint64_t v = (uint64_t)t[i] + carry;
            t[i] = (uint32_t)v;
            carry = v >> 32;
        }
        if ((t[nl] >> nb) & 1) { t[nl] &= (nb ? ((1u << nb) - 1) : 0u); limb = t; }
        return limb;
    };

    // exponent E = 2^n - c - 1, MSB first, start from x = 3 (top bit)
    auto ebit = [&](uint32_t i) -> int {
        if (i >= 40) return 1;
        unsigned long long low = ((1ULL << 40) - (unsigned long long)cc - 1ULL);
        return (int)((low >> i) & 1ULL);
    };
    const long long total = (long long)n - 1;
    auto mulcOf = [&](long long it) { return ebit((uint32_t)(n - 2 - it)) ? 3 : 1; };

    auto t0 = std::chrono::steady_clock::now();
    auto tl = t0;
    long long itl = 0, itStart = 0;
    long long todo = total;
    bool inGec = false, suspect = false;  // round-off above 0.42 inside a Gerbicz block forces that block to be redone
    auto progress = [&](long long done, const char* tag) {
        flush();
        if (fusedFailed()) {
            if (!inGec) {
                logFatal("carryFused failed on this GPU/driver: run without --fused");
                std::exit(6);
            }
            suspect = true;
        }
        uint32_t e2 = 0;
        gpu->read(bErr, 4, &e2);
        gpu->write(bErr, 0, 4, &zero);
        auto now = std::chrono::steady_clock::now();
        double el = std::chrono::duration<double>(now - t0).count();
        double seg = std::chrono::duration<double>(now - tl).count();
        double msit = done > itl ? 1000.0 * seg / (done - itl) : 0;
        logInfo("%s iter %lld/%lld  %.4f ms/iter  maxerr %.4f  ETA %.1f min  (elapsed %.1f s)", tag, done, todo, msit,
                e2 / 4294967295.0, msit * (todo - done) / 60000.0, el);
        tl = now; itl = done;
        if (e2 / 4294967295.0 > 0.42 && !diag) {
            if (inGec) {  // a digit may have been rounded the wrong way: redo the block from the last Gerbicz check
                logWarn("round-off %.4f too large: the current Gerbicz block will be redone", e2 / 4294967295.0);
                suspect = true;
            } else {
                logFatal("round-off too large");
                std::exit(3);
            }
        }
    };
    auto printRes = [&](const std::vector<uint32_t>& limb, bool full) {
        bool isone = limb[0] == 1;
        for (size_t i = 1; i < K && isone; ++i) isone = limb[i] == 0;
        unsigned long long res64 = (unsigned long long)limb[0] | ((unsigned long long)limb[1] << 32);
        logInfo("RES64 %016llX", res64);
        std::string r2048;
        for (int i = 63; i >= 0; --i) {
            char b[9];
            std::snprintf(b, sizeof(b), "%08X", i < (int)K ? limb[i] : 0u);
            r2048 += b;
        }
        logInfo("RES2048 %s", r2048.c_str());
        if (full) {
            logInfo("2^%u-%lld is %s", n, cc, isone ? "a probable prime!" : "composite");
            // checksum of the result, so that a result copied or typed by hand can be checked (it guards against slips,
            // not against forgery): CRC-32 (zlib / IEEE 802.3) of "dfprp,<version>,1,2,<n>,<-c>,<P|C>,<RES64>,<RES2048>"
            char head[96];
            std::snprintf(head, sizeof(head), "dfprp,%s,1,2,%u,%lld,%c,%016llX,", VERSION, n, -cc, isone ? 'P' : 'C', res64);
            logInfo("checksum %08X", crc32Text(std::string(head) + r2048));
        }
    };

    setSmall(X, 3);
    if (!gec || iters_limit > 0) {
        // plain run (benchmark / partial residue check)
        todo = iters_limit > 0 ? std::min<long long>(iters_limit, total) : total;
        for (long long it = 0; it < todo; ++it) {
            profNow = prof && it >= 200 && nprof < 3000;
            sqr(X, mulcOf(it));
            if (profNow) ++nprof;
            throttle();
            if ((it + 1) % report == 0 || it + 1 == todo) progress(it + 1, "plain");
        }
        gpu->finish();
        gpu->flushProf();
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        logInfo("done %lld iterations in %.2f s  (%.4f ms/iter)", todo, el, 1000.0 * el / todo);
        if (nprof)
            logInfo("kernel ms (avg of %lld): fwdW %.4f  tail %.4f  invW %.4f  carryFused %.4f  sum %.4f", nprof,
                    tF / nprof, tT / nprof, tI / nprof, tCF / nprof, (tF + tT + tI + tCF) / nprof);
        printRes(canon(X), todo == total);
        return 0;
    }

    // ---- full test with Gerbicz check.
    // Iterations 0 .. G-1 all have mulc = 3 (exponent bits >= 40). y = 3x then satisfies y -> y^2,
    // so with d_s = prod_{u<=s} y_u (one y every B iterations): d_s == y_0 * d_(s-1)^(2^B).
    const long long G = (long long)n - 41;
    long long it = 0;
    auto saveCk = [&](long long iter) {
        flush();
        readD(X.D);
        readCY(X.CY);
        std::string tmp = std::string(ckname) + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        uint64_t hdr[4] = {n, (uint64_t)cc, (uint64_t)L, (uint64_t)iter};
        std::fwrite(hdr, 8, 4, f);
        std::fwrite(Dh.data(), 4, Dh.size(), f);
        std::fwrite(CYh.data(), 8, CYh.size(), f);
        std::fclose(f);
        std::remove(ckname);
        if (std::rename(tmp.c_str(), ckname) != 0) logWarn("could not save the checkpoint %s", ckname);
    };
    if (resume) {
        FILE* f = std::fopen(ckname, "rb");
        if (f) {
            uint64_t hdr[4];
            if (std::fread(hdr, 8, 4, f) == 4 && hdr[0] == n && hdr[1] == (uint64_t)cc &&
                hdr[2] == (uint64_t)L && std::fread(Dh.data(), 4, Dh.size(), f) == Dh.size() &&
                std::fread(CYh.data(), 8, CYh.size(), f) == CYh.size()) {
                writeD(X.D, Dh.data());
                writeCY(X.CY, CYh.data());
                it = (long long)hdr[3];
                logInfo("resumed from %s at iteration %lld", ckname, it);
            }
            std::fclose(f);
        }
    }
    itl = itStart = it;
    int fails = 0;
    const long long S = (long long)GB * GB;
    inGec = true;
    while (G - it >= GB) {
        const long long blocks = std::min<long long>(S, G - it) / GB;
        copyNum(Xs, X);
        setSmall(Dg, 1);
        mul(Dg, X, 3);  // d_0 = y_0 = 3 x_0
        long long j = it;
        for (long long b = 0; b < blocks; ++b) {
            for (int k = 0; k < GB; ++k, ++j) {
                sqr(X, 3);
                throttle();
                if ((j + 1) % report == 0) progress(j + 1, "gec");
            }
            if (b == blocks - 1) copyNum(Tg, Dg);  // d_(s-1)
            mul(Dg, X, 3);                          // d_s = d_(s-1) * y_s
            throttle();
        }
        for (int k = 0; k < GB; ++k) { sqr(Tg, 1); throttle(); }
        mul(Tg, Xs, 3);
        gpu->finish();
        {  // round-off since the last progress line (the reset makes the next progress line cover less)
            uint32_t e2 = 0;
            gpu->read(bErr, 4, &e2);
            gpu->write(bErr, 0, 4, &zero);
            if (e2 / 4294967295.0 > 0.42) {
                logWarn("round-off %.4f too large before the Gerbicz check: block redone", e2 / 4294967295.0);
                suspect = true;
            }
        }
        if (fusedFailed()) suspect = true;
        bool ok = !suspect && canon(Tg) == canon(Dg);
        suspect = false;
        if (ok) {
            it = j;
            saveCk(it);
            logInfo("Gerbicz check OK at iteration %lld", it);
        } else {
            ++fails;
            logWarn("Gerbicz check FAILED at iteration %lld (fail #%d), rolling back to %lld", j, fails, it);
            if (fails >= 5) { logFatal("too many errors"); return 4; }
            copyNum(X, Xs);
        }
    }
    // The remaining R iterations (< B left over, plus the 40 low exponent bits, where mulc is not always 3). From the
    // same start, a chain with mulc = 3 throughout gives V = 3^(2^n - 1) after R iterations; it runs on to a block
    // boundary and is verified by a Gerbicz check of its own. The result is 3^(2^n - 1 - c), so result * 3^c must be V
    // (computed exactly on the CPU): this ties the result to the verified chain.
    inGec = false;
    const long long R = total - it;
    const bool viaChain = cc >= 0 && cc <= 20000;
    auto times3pow = [&](std::vector<uint32_t> v, long long e) {  // v * 3^e mod 2^n - c
        const size_t nl = n / 32;
        const uint32_t nb = n % 32;
        v.resize(std::max<size_t>(K, nl + 1) + 2, 0);
        auto reduce = [&]() {  // 2^n = c: fold the bits from n on back in until there are none
            for (;;) {
                uint64_t hi = v[nl] >> nb;
                for (size_t i = nl + 1; i < v.size() && i <= nl + 1; ++i)
                    if (v[i]) hi |= (uint64_t)v[i] << (32 * (i - nl) - nb);
                if (!hi) break;
                v[nl] &= nb ? (1u << nb) - 1 : 0u;
                for (size_t i = nl + 1; i < v.size(); ++i) v[i] = 0;
                uint64_t carry = hi * (uint64_t)cc;  // hi < 2^31, c <= 20000
                for (size_t i = 0; i < v.size() && carry; ++i) {
                    carry += v[i];
                    v[i] = (uint32_t)carry;
                    carry >>= 32;
                }
            }
        };
        while (e > 0) {
            uint32_t m = 1;
            for (int i = 0; i < 19 && e > 0; ++i, --e) m *= 3;  // 3^19 < 2^31
            uint64_t carry = 0;
            for (auto& x : v) {
                carry += (uint64_t)x * m;
                x = (uint32_t)carry;
                carry >>= 32;
            }
            reduce();
        }
        // v < 2^n now; subtract 2^n - c once if v is not below it
        std::vector<uint32_t> t(v);
        uint64_t carry = (uint64_t)cc;
        for (size_t i = 0; i < t.size() && carry; ++i) {
            carry += t[i];
            t[i] = (uint32_t)carry;
            carry >>= 32;
        }
        if ((t[nl] >> nb) & 1) { t[nl] &= nb ? (1u << nb) - 1 : 0u; v = t; }
        v.resize(K, 0);
        return v;
    };
    std::vector<uint32_t> r1, r2;
    copyNum(Xs, X);
    bool agreed = false;
    for (int attempt = 0; attempt < 6 && !agreed; ++attempt) {
        if (attempt) copyNum(X, Xs);
        for (long long j = it; j < total; ++j) { sqr(X, mulcOf(j)); throttle(); }
        gpu->finish();
        auto r = canon(X);
        if (fusedFailed()) continue;  // this attempt is void; the next one runs without carryFused
        if (!viaChain) {  // a large c: run twice and compare
            if ((!r1.empty() && r == r1) || (!r2.empty() && r == r2)) { r1 = r; agreed = true; }
            else if (r1.empty()) r1 = r;
            else r2 = r;
            continue;
        }
        long long B2 = 1;
        while (B2 * B2 < R) ++B2;
        const long long blocks = (R + B2 - 1) / B2;
        std::vector<uint32_t> V;
        copyNum(X, Xs);
        setSmall(Dg, 1);
        mul(Dg, X, 3);
        long long done = 0;
        for (long long b = 0; b < blocks; ++b) {
            for (long long k = 0; k < B2; ++k) {
                sqr(X, 3);
                throttle();
                if (++done == R) V = canon(X);
            }
            if (b == blocks - 1) copyNum(Tg, Dg);
            mul(Dg, X, 3);
            throttle();
        }
        for (long long k = 0; k < B2; ++k) { sqr(Tg, 1); throttle(); }
        mul(Tg, Xs, 3);
        gpu->finish();
        uint32_t e2 = 0;
        gpu->read(bErr, 4, &e2);
        const double err = e2 / 4294967295.0;
        const bool chainOk = canon(Tg) == canon(Dg), resOk = times3pow(r, cc) == V;
        if (!fusedFailed() && err <= 0.42 && chainOk && resOk) {
            r1 = r;
            agreed = true;
            logInfo("Gerbicz check OK at iteration %lld", total);
        } else {
            gpu->write(bErr, 0, 4, &zero);
            logWarn("Gerbicz check FAILED on the final %lld iterations (chain %s, result %s, round-off %.4f): redone", R,
                    chainOk ? "ok" : "wrong", resOk ? "ok" : "wrong", err);
        }
    }
    if (!agreed) { logFatal("final iterations not reproducible"); return 5; }
    progress(total, "final");
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    logInfo("done %lld iterations in %.2f s (%.4f ms/iter incl. checks)", total - itStart, el,
            1000.0 * el / std::max<long long>(1, total - itStart));
    printRes(r1, true);
    std::remove(ckname);
    return 0;
}
