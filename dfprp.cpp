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
// ===================================================================================================================
// 【中文导读】这个文件是 dfprp 的主机端（在 CPU 上运行）：读参数、选 FFT 长度、建表、编译 GPU 代码、
// 安排每一次平方、做 Gerbicz 检查、存检查点、输出结果。真正的大数运算在 dfprp.cl（GPU 上运行）里。
//
// 1. 要算什么
//    Fermat 可能素数（PRP）测试，底数 3：如果 N = 2^n - c 是素数，那么 3^(N-1) ≡ 1 (mod N)（费马小定理）。
//    所以只要算出 3^(N-1) mod N：等于 1 就报告 "probable prime"，不等于 1 就一定是合数。
//    指数 E = N - 1 = 2^n - c - 1，用"从高位到低位"的二进制快速幂：x 从 3 开始（用掉最高位），
//    之后每一步 x = x^2，如果 E 的这一位是 1，再乘 3（代码里叫 mulc，取 1 或 3）。
//    一共 n - 1 步，n = 400 万时就是约 400 万次"几百万位的大数平方再模 N"，程序的时间几乎全花在这里。
//    2^n - 1 的二进制是 n 个 1，再减去小的 c 只会改动最低的几十位，所以 E 从第 40 位往上全是 1：
//    绝大多数步都是"平方再乘 3"。
//
// 2. 大数怎么存："不等宽数字"
//    把 n 位的数切成 L 段（L 就是 FFT 长度，例如 262144 = 256K）。第 j 段从第 B(j) = ceil(n*j/L) 位开始，
//    宽度是 floor(n/L) 或 ceil(n/L) 位（n = 420 万、L = 256K 时约 16 位），每段叫一个"数字"(digit)。
//    数字用"平衡"表示，范围是 [-2^(b-1), 2^(b-1))，正负抵消，卷积值更小，舍入误差也更小。
//    于是 x = sum_j d_j * 2^B(j)。
//
// 3. 平方怎么算：FFT 卷积 + IBDWT 加权
//    两串数字相乘就是做卷积，直接算要 L^2 次乘法；用 FFT 只要 O(L log L)：
//    正变换 -> 每个频率点平方 -> 逆变换，得到卷积（每个位置是一个很大的整数，要四舍五入）。
//    "模 2^n - c"用 IBDWT（无理底离散加权变换，Crandall 和 Fagin 提出）：每个数字先乘权重
//        a_j = 2^(B(j) - n*j/L) * c^(j/L)
//    第一个因子把不等宽的数字变成整齐的 (2^(n/L))^j，于是 x 就像一个关于 t = 2^(n/L) 的多项式；
//    因为 t^L = 2^n ≡ c (mod N)，卷积里超出 L 的项要乘 c 再绕回开头；第二个因子 c^(j/L) 正好把
//    "乘 c 绕回"变成普通的"循环绕回"，FFT 就能直接算。逆变换之后再除以权重、四舍五入，得到新的数字。
//    实数序列长度 L 的 FFT 当作长度 NC = L/2 的复数 FFT 来做（第 m 个复数 = 数字 2m 和 2m+1），
//    平方时用 sqpair 把频率 k 和 NC-k 配成一对还原（dfprp.cl 里有说明）。
//
// 4. GPU 上的"四步法"FFT
//    NC 个复数排成 H 行、W 列（W 一般是 512）。第 m 个元素（m = h + H*w）存在位置 h*W + w。
//    一次平方 = 三个 kernel（在 GPU 上并行运行的函数）：
//      fwdW : 每行一个 work-group：加上次留下的进位、乘权重、做长度 W 的行 FFT、乘"扭转因子"，写回显存；
//      tail : 每个 work-group 取几列：长度 H 的列 FFT -> 逐点平方 -> 逆列 FFT，写回显存；
//      invW : 每行：去掉扭转因子、逆行 FFT、除以权重、四舍五入，得到新的数字和进位。
//    用 --fused 时，invW 和下一次平方的 fwdW 合成一个 carryFused，每次平方少读写一遍显存。
//
// 5. 两种算术模式
//    FP64：普通双精度复数 FFT。只有 P100、V100、A100、H100、B200 这种"全速 FP64"的卡划算。
//    FP32 + M31（默认）：普通显卡的 FP64 速度只有 FP32 的 1/32 到 1/64，只能用 FP32。可 FP32 只有 24 位
//      有效数字，卷积值却有 40 多位，直接算误差太大。办法是同一个变换同时做两遍：
//        (a) FP32 复数 FFT，得到近似值 zf，它的误差只要小于 p/2（约 10 亿）就够了；
//        (b) 在有限域 GF(p^2) 上做一模一样的"数论变换"（p = 2^31 - 1，叫 M31），得到精确的 r = z mod p。
//      然后 z = r + p * round((zf - r) / p) 就是精确的整数。这样每个数字能放 16 到 18 位。
//      为什么用 GF(p^2) 而不是 GF(p)：p ≡ 3 (mod 4)，GF(p) 里没有 -1 的平方根，而复数 FFT 要用到 i；
//      GF(p^2) 里的元素 a + b i 用起来和复数一模一样，而且有 2^32 次单位根，长度到 2^32 的 FFT 都能做。
//      M31 好算：2^31 ≡ 1，所以乘以 2 的幂只是 31 位循环移位，取模只要一次加法。
//
// 6. 出错了怎么办
//    - maxerr：四舍五入之前，数值离最近整数的距离。超过 0.42 就认为可能舍错了。
//    - Gerbicz 检查：每 B^2 = 100 万步做一次数学校验，几乎任何计算错误都会被发现，
//      发现了就回到上一个检查点重算（原理见下面 "full test with Gerbicz check" 那一段）。
//    - 检查点文件 dfprp_<n>_<c>.ckpt：每次检查通过后保存，进程被中断后可以接着算。
//
// 7. 结果
//    RES64 = 3^(N-1) mod N 的最低 64 位（16 进制）；是 PRP 时等于 0000000000000001。
//    RES2048 = 最低 2048 位；checksum = 结果文字的 CRC-32，用来发现抄错、复制错。
// ===================================================================================================================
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

// 主机端用的复数（双精度），只用来建表
struct cplx { double x, y; };
static const double PI = 3.14159265358979323846;

// exp(-2 pi i j / P), using octant symmetry for accuracy
// 单位根 exp(-2 pi i j / P)：先按象限把角度化到 [0, pi/2)，再按对称把 cos/sin 换到 [0, pi/4] 里算，
// 小角度时 cos、sin 最准。表的误差会直接变成 FFT 的舍入误差，所以要尽量准。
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

// GF(p) 与 GF(p^2) 在 CPU 上的运算（p = 2^31 - 1）。只用来建表（单位根、权重），慢一点没关系。
// GF(p^2) 的元素是 re + im * i，其中 i^2 = -1，乘法规则和复数完全一样，只是每一步都 mod p。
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
// 找 GF(p^2) 里的 2^K 次本原单位根 g：
//   p^2 - 1 = 2^32 * (2^30 - 1)，所以 y = (a + i)^(2^30 - 1) 的阶一定是 2^32 的因子；
//   y 自乘 31 次（即 y^(2^31)）不是 1，说明 y 的阶正好是 2^32，于是 g = y^(2^(32-K)) 的阶是 2^K。
//   再从 g 的奇数次幂里挑一个，使 g^(2^(K-3)) = (1 - i)/sqrt2，这样 GF(p^2) 的单位根和复数的
//   exp(-2 pi i / 2^K) "方向一致"，dft4 / dft8 里写死的 -i 和 (1 - i)/sqrt2 在两边都成立。
//   1/sqrt2 在 GF(p) 里是 2^15，因为 (2^15)^2 = 2^30 = 1/2（2^31 ≡ 1）。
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
// 扩展欧几里得算法求 a 模 m 的逆元
static int64_t invmod(int64_t a, int64_t m) {  // a^-1 mod m, gcd(a, m) = 1
    int64_t g = m, x = 0, x1 = 1, b = a % m;
    if (b < 0) b += m;
    while (b) { int64_t qq = g / b, t = g - qq * b; g = b; b = t; t = x - qq * x1; x = x1; x1 = t; }
    return ((x % m) + m) % m;
}

// log2 向上取整：满足 2^l >= v 的最小 l
static uint32_t ilog2(uint64_t v) { uint32_t l = 0; while ((1ull << l) < v) ++l; return l; }

// largest bits/word for FFT length 2^k (see the length choice in main); 0 = length not supported.
// FP64 mode: from round-off surveys on a Radeon 780M (OpenCL). With c = 25 the DWT weights c^(j/L) span a factor 25,
// which costs FP64 about 2 bits/word, so it holds 0.7-1 bit/word less than FP32 + M31 at the same length.
// A short survey understates the worst round-off badly: over 200k iterations it is 0.04-0.06 higher than over 8k, and
// two n at the same bits/word differ by as much as 0.05 bits/word would. So each point here is three n of 200k
// iterations, and the worst maxerr at a cutoff is about 0.31, not the 0.27 that shorter runs suggested.
// 256K was re-measured on 2026-12-17 and raised from 16.4 to 16.5: worst 0.30 against 0.31 at the old limit, so the
// margin is unchanged. 16.55 gives 0.34 and 16.6 gives 0.39, which leaves too little - above 0.42 the Gerbicz check
// fails the block and up to B*B iterations are redone, which costs far more than the shorter length saves.
// 每种 FFT 长度每个数字最多能放多少位。位数越多，卷积值越大，舍入误差越大。
// 这些数都是实测出来的：每个分界点跑三个不同的 n、每个 20 万次迭代，最坏的 maxerr 大约 0.31，
// 离危险线 0.42 还留着余量（短跑会低估：同一个 n 跑 8 千次和跑 20 万次，误差差 0.04~0.06）。
// 2026-12-17 重新实测了 256K，从 16.4 提到 16.5（最坏 0.30，老上限是 0.31，余量没变）；16.6 会到 0.39，
// 太靠近危险线：超过 0.42 这一块 Gerbicz 检查就不过，要重算最多 B*B 步，比用短长度省下来的多得多。
// 长度每翻一倍，能放的位数会少一点（要累加的项更多），所以 bits/word 随长度递减。
static double maxBitsFor(uint32_t k, bool fp64) {
    if (fp64)
        return k <= 14 ? 17.5 : k == 15 ? 17.25 : k == 16 ? 17.0 : k == 17 ? 16.75 : k == 18 ? 16.5 : k == 19 ? 16.15
             : k == 20 ? 15.8 : k == 21 ? 15.5 : 0;
    return k <= 17 ? 17.7 : k == 18 ? 17.45 : k == 19 ? 17.2 : k == 20 ? 16.95 : k == 21 ? 16.5 : 0;
}
// The lengths between powers of two (FP64 mode only): L = p * N / D for a power of two p from 64K up. N has only the
// factors 3 and 5, which the column FFT handles (H = NC / W takes them).
// A length that is not a power of two needs an extra column pass, and that pass costs more than the shorter length
// saves. Measured on a Radeon 780M at n = 4,325,303, FP64 --fused, ms/iter: 256K 0.5746, 270K 0.6862, 288K 0.6852,
// 300K 0.7226, 320K 0.7605. So 270K (H = 270 = 2*3^3*5, five column passes) is no cheaper than 288K (H = 288, four
// passes) although it is 6.3% shorter, and 135/128 was dropped again on 2026-12-28. 75/64 is kept: 300K is 5% below
// 320K. The lesson for any new fraction: measure it, do not assume the length ratio.
// 两个 2 的幂之间的长度（只在 FP64 模式）：L = p * N / D，N 只含因子 3 和 5（列方向的 FFT 支持这两种基）。
// 不是 2 的幂的长度要多做一级列方向的 FFT，这一级的代价比缩短长度省下的还多。
// 2026-12-28 在 780M 上实测（n=4,325,303，FP64 --fused，毫秒/次）：256K 0.5746、270K 0.6862、288K 0.6852、
// 300K 0.7226、320K 0.7605。270K 比 288K 短 6.3%，却一点不快，所以 135/128 又去掉了；75/64 留着，
// 300K 比 320K 便宜 5%。以后再加新分数一定要实测，不能按长度比例拍脑袋。
static const uint32_t FRAC[][2] = {{9, 8}, {75, 64}, {5, 4}, {3, 2}};  // increasing

// largest bits/word for FFT length L; 0 = not supported. Besides the powers of two, FP64 mode has the FRAC multiples
// of a power of two from 64K up (radix-3 and radix-5 column stages; the default mode needs L-th roots of c in
// GF(2^31 - 1), which exist only for powers of two). Their limit is interpolated between the neighbouring powers of
// two, less a margin: round-off checked on a Radeon 780M at the cutoffs. Only shapes with W = 512 and an even H are
// offered (L/2 a multiple of 1024), the shapes the kernels have been run with; 135/128 and 75/64 of 64K would give
// an odd H.
// 非 2 的幂的长度（只在 FP64 模式）：上限按 log2(L) 在相邻两个 2 的幂之间线性插值，再减 0.1 留余量。
// 只接受 W = 512、H 为偶数的形状（L/2 是 1024 的倍数），这是核函数跑过的形状。
static double maxBitsL(uint64_t L, bool fp64) {
    if (L < 64 || L > (1u << 21)) return 0;
    if (!(L & (L - 1))) return maxBitsFor(ilog2(L), fp64);
    if (!fp64 || L < 65536) return 0;
    uint64_t p = 1;
    while (2 * p < L) p *= 2;  // p < L < 2 p
    bool frac = false;
    for (const auto& f : FRAC) frac = frac || L * f[1] == p * f[0];
    if (!frac || (L / 2) % 1024) return 0;
    const double lo = maxBitsFor(ilog2(p), true), hi = maxBitsFor(ilog2(p) + 1, true);
    return lo + (hi - lo) * std::log2((double)L / (double)p) - 0.1;
}
// the FFT lengths of a mode, increasing
// 按从短到长列出这个模式能用的所有 FFT 长度
static std::vector<uint64_t> fftLengths(bool fp64) {
    std::vector<uint64_t> v;
    for (uint64_t p = 64; p <= (1u << 21); p *= 2) {
        v.push_back(p);
        for (const auto& f : FRAC)
            if (p % f[1] == 0 && maxBitsL(p / f[1] * f[0], fp64) > 0) v.push_back(p / f[1] * f[0]);
    }
    return v;
}
// n within 32 of a multiple of L/4: more round-off, the next length is used
// n 刚好在 L/4 的整数倍附近时，数字宽度的排列几乎是周期性的，舍入误差会偏大，所以改用下一个长度
static bool nearFraction(uint64_t n, uint64_t L) {
    if (L < 4096) return false;
    const uint64_t q = L / 4, r = n % q;
    return r < 32 || q - r < 32;
}

// 【中文】-bench：对每种 FFT 长度各跑一小段，量出 ms/iter，换算成"相当于几块 Tesla T4"。
// 它是通过启动自己（子进程，带 -L 和 -iters 参数）来测的，读子进程打印的 "plain iter ..." 行。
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
// CRC-32（和 zlib、Python 的 zlib.crc32 结果相同），逐位计算，结果只算一次，速度无所谓
static uint32_t crc32Text(const std::string& s) {
    uint32_t c = 0xFFFFFFFFu;
    for (unsigned char ch : s) {
        c ^= ch;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return c ^ 0xFFFFFFFFu;
}

// ==== 主程序：dfprp n [c] [选项] ====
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
    // 读参数。常用的：-iters k 只跑 k 步（测速用，不做检查）；-report k 每 k 步打印一行进度；
    // -B k Gerbicz 块大小（默认 1000，即每 100 万步检查一次）；-fresh 不读检查点；-dev i 第几块 GPU；
    // --fp64 / --fp32 强制算术模式；--fused 用 carryFused；-L / -len 强制 FFT 长度。
    const uint32_t n = (uint32_t)std::atoi(argv[1]);
    int ai = 2;
    long long cc = 25;
    if (argc > 2 && argv[2][0] != '-') { cc = std::atoll(argv[2]); ai = 3; }
    // N = 2^n - c with 1 <= c < 2^40 and N > 1. The exponent bits (ebit) and the Gerbicz section (the first n - 41
    // iterations all multiply by 3) both rely on bits 40 and up of E = 2^n - c - 1 being 1, i.e. on c < 2^40, and the
    // weights c^(j/L) need c > 0. Before 2026-12-29 nothing checked this: a c of 2^40 or more ran with a wrong exponent.
    // 【中文】c 必须满足 1 <= c < 2^40，且 N = 2^n - c > 1：指数位 ebit 和 Gerbicz 段都假设 E 的第 40 位以上全是 1，
    // 权重 c^(j/L) 要求 c > 0。以前没有检查，c >= 2^40 会用错的指数算下去。
    if (cc < 1 || cc >= (1ll << 40) || (n < 41 && (unsigned long long)cc + 1 >= (1ull << n))) {
        logFatal("c = %lld: dfprp tests N = 2^n - c with 1 <= c < 2^40 and N > 1 (n = %u)", cc, n);
        return 1;
    }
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
    // 选 GPU 和算术模式：全速 FP64 的卡默认用 FP64，其他卡用 FP32 + M31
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
    // 【中文】选 FFT 长度：从短到长找第一个满足 n / L <= 上限 的长度。长度越短越快（时间约和 L log L 成正比），
    // 但每个数字要放的位数越多，误差越大，所以就选"刚好放得下"的最短长度。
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
    // 【中文】检查点里的数字是按写入时的 FFT 长度切的。如果换了一块卡（可能换了算术模式，挑的长度不同），
    // 只要检查点的长度在这个模式下也能用，就沿用它的长度；否则只能从头算。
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
    // 【中文】四步法的形状：NC = L/2 个复数排成 H 行 W 列。W 默认 512；H 太大（超过 1024）时把 W 加宽。
    // TG = tail kernel 每个 work-group 处理几对列；一个 tail work-group 要在 LDS（片上共享内存）里放下
    // 2*TG 列，每列 H 个 16 字节的复数，所以限制 2*TG*H <= 2048。
    // WG = 每个 work-group 的线程数（work-item 数），-wg / -wgt / -tg 可以改，用来在不同的卡上调优。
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
    // 【中文】把长度 P 的 FFT 拆成若干"级"(stage)：先基 3、基 5（只有 FP64 的非 2 的幂长度会有），
    // 再尽量用基 8，剩下的用基 4 或基 2。生成的文字（如 "STW(8,1) STW(8,8) STW(8,64)"）作为宏
    // WSTAGES / HSTAGES 交给 GPU 编译器，在 dfprp.cl 里展开成完全展开、没有循环的代码。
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
    // 【中文】读入 dfprp.cl（和 exe 放在同一个文件夹），在前面拼上一串 #define（W、H、n、c、TG 等），
    // 运行时交给 OpenCL 或 NVRTC 编译。所有尺寸都是编译期常量，编译器能把循环完全展开、算好下标。
    std::string exe_dir = argv[0];
    auto pos = exe_dir.find_last_of("\\/");
    exe_dir = pos == std::string::npos ? "" : exe_dir.substr(0, pos + 1);
    std::ifstream kf(exe_dir + "dfprp.cl");
    if (!kf) { logFatal("cannot open dfprp.cl"); return 1; }
    std::stringstream ss;
    ss << kf.rdbuf();
    const uint32_t NH = (uint32_t)(L / 512 + 2);
    // digits are stored as 16-bit pairs when every (balanced) digit fits in int16, i.e. n <= 16 L
    // 每个数字不超过 16 位时用 int16 存，读写显存的量减半
    const bool dig16 = (n + L - 1) / L <= 16;
    const size_t DB = dig16 ? 4 : 8;  // bytes per element of the digit array
    logInfo("options: digits %s, %s%s", dig16 ? "16-bit" : "32-bit", fp64 ? "FP64" : "FP32+M31",
            fused ? ", carryFused" : "");
    // MU = L 模 31 的逆元。在 GF(p) 里 2^31 = 1，所以 2 的指数可以模 31：2^(x/L) = 2^(x * MU mod 31)，
    // 也就是说 GF(p) 里"2 的分数次幂"的权重只是一次循环移位。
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
    // 取出各个 kernel：fwdW / tail / invW 是一次平方的三步；tailFwd + tailMul 用于两个不同的数相乘；
    // carryFused 是 --fused 时 invW 与下一个 fwdW 的合体
    GpuKernel kF = gpu->kernel("fwdW"), kT = gpu->kernel("tail"), kTF = gpu->kernel("tailFwd");
    GpuKernel kTM = gpu->kernel("tailMul"), kI = gpu->kernel("invW"), kCF = gpu->kernel("carryFused");

    // ---- tables: twiddles as (FP32 complex, GF(p^2) element) or, in FP64 mode, double complex; weights as (FP32
    // factor, GF(p) factor) or a double. Both kinds of entry take the same room (16 and 8 bytes).
    // 【中文】建旋转因子表：twW（长度 W 的行 FFT 用）、twH（长度 H 的列 FFT 用）、twN1 / twN2（四步法的扭转因子
    // w_NC^e = twN1[e % W] * twN2[e / W]，拆成两张小表相乘，免得存 NC 项的大表）。
    // FP32 + M31 模式下每一项同时存 FP32 复数和对应的 GF(p^2) 元素。
    // c 必须是模 p 的二次剩余（欧拉判别法：c^((p-1)/2) = 1），否则 GF(p) 里没有 c^(1/L)，权重无法建立。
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
    // 【中文】权重表。L 个权重太占地方，所以把下标拆成 j = jh*512 + jl，权重 ≈ WH[jh] * WL[jl] * 2^ce，
    // 两张小表一共只有 L/512 + 512 项，容易留在缓存里。逆权重表里顺便乘上了逆 FFT 需要的 1/NC。
    // FP32 + M31 模式下，GF(p) 的权重 c^(j/L) 用 kappa = c^(1/L) 的幂来建：c 的阶整除 (p-1)/2（一个奇数），
    // L 是 2 的幂，和它互素，所以 L 模 (p-1)/2 可逆，c^(1/L) = c^(L^-1 mod (p-1)/2)。
    // ITAB 记录每个下标的 n*j mod L（余数 r）和 n*j / L（商 f），下面用来算位位置 B(j) 和 ce。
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

    // 在 GPU 显存里分配并上传各张表
    auto mk = [&](size_t bytes, const void* init) { return gpu->alloc(bytes, init); };
    GpuBuf bTwW = mk(16 * W, twW.data()), bTwH = mk(16 * H, twH.data());
    GpuBuf bTwN1 = mk(16 * W, twN1.data()), bTwN2 = mk(16 * H, twN2.data());
    GpuBuf bWT = mk(4 * WTAB.size(), WTAB.data()), bIWT = bWT;
    // Per element (position h W + w, element m = h + H w): digit widths, weight exponents and GF(p) weight rotations
    // packed in one word (layout in dfprp.cl), from the same tables and rules the weights are built with, so that
    // the kernels do no position arithmetic.
    // 【中文】PT 表：每个元素一个 32 位字，把 kernel 需要的"位置信息"预先算好打包（各字段见 dfprp.cl 的 PT_*）：
    // 数字宽度、权重的 2^ce 部分、GF(p) 权重的循环移位量。这样 GPU 上不用再做除法和查好几张表。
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
                // the low carry |lo| < 2^(e-1) goes into a 40-bit field (packCY), so e <= 40; the bits/word limits keep
                // e <= 36, only a forced -len far too short can pass 40
                if (w0 > 63 || w1 > 63 || e > 40 || e == 0) { logFatal("digit widths out of range"); return 1; }
                PTAB[(size_t)h * W + w] =
                    ce0 | ce1 << 2 | wrot(ce0, rs0) << 4 | wrot(ce1, rs1) << 9 | w0 << 14 | w1 << 20 | e << 26;
            }
    }
    GpuBuf bIT = mk(4 * PTAB.size(), PTAB.data());
    // bA：FFT 的工作区（NC 个复数，每个 16 字节）；bA2：两数相乘时放第二个数的频谱；bErr：本段最大舍入误差
    GpuBuf bA = mk(16 * NC, nullptr), bA2 = mk(16 * NC, nullptr);
    uint32_t zero = 0;
    GpuBuf bErr = mk(4, &zero);
    // carryFused: the carries in transit (one packed word per element) and one flag per line + a failure flag
    std::vector<uint32_t> flagsH(H + 1, 0);
    GpuBuf bSh = mk(8 * NC, nullptr), bFlags = mk(4 * (H + 1), flagsH.data());
    std::function<void()> flush = [] {};  // writes back the digits of a number whose squarings are chained

    // 【中文】一个大数在 GPU 上的形态 Num = 数字 D + 还没进完的进位 CY。
    // 逆变换后不做从低到高的完整进位传递（那是串行的，GPU 上很慢），而是每个元素只把进位交给后面
    // 一两个元素，存在 CY 里，下一次 fwdW 读数字时再加进去。所以数字可能略微超出平衡范围，这没关系，
    // 只要误差还小。canon() 在 CPU 上把 D + CY 还原成标准的整数。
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

    // 把固定不变的 kernel 参数（表、缓冲区）先设好，之后每次启动只改会变的那几个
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
    // enq：启动一个 kernel（groups 个 work-group）。fwd：对数 a 做 fwdW，输出到 out。inv：对 a 做 invW，
    // 结果乘 mulc（1 或 3）。这些调用只是把任务排进 GPU 队列，不等它算完，CPU 立刻返回。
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
    // 【中文】--fused 的"链"：同一个数连续平方时，tail 之后先不做 invW，数留在 bA 里（处于频域）；
    // 下一次平方直接用 carryFused 一步做完"上次的逆行 FFT + 进位 + 这次的正行 FFT"。
    // 任何别的操作（读数、拷贝、相乘）之前都要先 flush()，用 invW 把数字写回 D、CY。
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
    // 一次平方：fwdW（或 carryFused）-> tail -> invW（--fused 时 invW 推迟到下一次）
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
    // 两个不同的数相乘（Gerbicz 检查用）：b 做正变换存进 bA2（tailFwd 只做列 FFT 不平方），
    // a 做正变换，tailMul 把两者的频谱逐点相乘再逆列 FFT，最后 invW。比平方多一次正变换。
    auto mul = [&](Num a, Num b, int mulc) {  // a = a * b * mulc
        flush();
        fwd(b, bA2);
        enq(kTF, gT, &tT);
        fwd(a, bA);
        enq(kTM, gT, &tT);
        inv(a, mulc);
    };
    // throttle：大约每 256 次平方等一下前面的任务，免得 CPU 一口气往 GPU 队列里塞几百万个 kernel
    auto throttle = [&]() { gpu->throttle(); };

    // 【中文】canon：把 GPU 上的 数字 + 进位 还原成标准的大整数 0 <= x < N（在 CPU 上做，32 位一个"limb"）。
    // 做法：每个数字 / 进位按它的位位置 B(j) 加到对应的 limb 上，再进位整理（normalize）；
    // 第 n 位以上的部分 hi 代表 hi * 2^n ≡ hi * c，所以把它乘 c 加回最低位，重复到没有为止；
    // 最后如果 x >= N，再减一次 N（实现上是看 x + c 是否 >= 2^n）。
    // 这比较慢，但只在检查、存档、输出结果时调用。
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
            // acc[K..K+2] lie above bit 32K. Carry through them limb by limb as well, then read the part above
            // bit 32K back as one int64. Even with every digit and carry at the limit of its type, |X| < 2^(n + 61)
            // (the largest term is a 24-bit q2 at bit n + 36 or lower), and 32K >= n + 32, so the part above bit 32K
            // is below 2^30; a value that does not fit means the data read from the GPU is corrupt.
            // This used to be carry += acc[i] * (1ll << 32 * (i - K)): for i = K + 2 that shifts by 64, undefined
            // behaviour in C++, and on x86 the shift count wraps, so it computed acc[K+2] * 1, not acc[K+2] * 2^64.
            // acc[K+2] is non-zero only when the top element's second carry q2 is negative, which needs a carry
            // beyond 2^32 and was never seen (and both Gerbicz comparisons and the final result check go through
            // canon twice), so no result was affected, but the code must not depend on that. Review of 2026-12-29.
            // 【中文】以前这里对 i = K+2 会算 1ll << 64，C++ 未定义；x86 上移位数取模 64，等于乘 1 而不是 2^64。
            // 只有最后一个元素的二级进位 q2 为负时 acc[K+2] 才非零，实测从未出现，所以没有结果受影响；
            // 现在改成逐 limb 进位，最后检查高位能装进 int64，装不下就报错退出，而不是悄悄算错。
            uint32_t ext[3];
            for (size_t i = K; i < K + 3; ++i) {
                int64_t t = acc[i] + carry;
                ext[i - K] = (uint32_t)(t & 0xFFFFFFFFll);
                carry = t >> 32;
            }
            const uint64_t t64 = ((uint64_t)ext[1] << 32) | ext[0];
            const bool neg = (t64 >> 63) != 0;
            if (ext[2] != (neg ? 0xFFFFFFFFu : 0u) || carry != (neg ? -1 : 0)) {
                logFatal("canon: the value above bit %llu does not fit in 64 bits: the GPU data is corrupt",
                         (unsigned long long)(32 * K));
                std::exit(1);
            }
            top = (int64_t)t64;
        };
        normalize();
        const uint32_t nl = n / 32, nb = n % 32;
        for (int round = 0; round < 8; ++round) {
            // hi = the part above bit n (below 2^61 by the same bound, in practice 0 or a few units). It is summed modulo
            // 2^64 in unsigned arithmetic (well defined in C++17, unlike signed overflow or 1ll << 63) and read back as
            // signed. sh stays below 64: K = n/32 + 1 + (n%32 != 0), so the loop runs at most once and sh <= 64 - n%32.
            uint64_t hu = limb[nl] >> nb;
            int sh = 32 - nb;
            for (size_t i = nl + 1; i < K; ++i) { hu += (uint64_t)limb[i] << sh; sh += 32; }
            hu += (uint64_t)top << sh;
            const int64_t hi = (int64_t)hu;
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
    // 【中文】E = 2^n - c - 1 的第 i 位：i >= 40 时都是 1；低 40 位就是 2^40 - c - 1 的对应位。
    // 第 it 步处理第 n-2-it 位（最高位 n-1 已经用在初值 x = 3 上），所以一共 total = n-1 步。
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
    // 【中文】打印进度并检查舍入误差：读出 GPU 上记录的最大 maxerr（存成 0..2^32-1 的整数），清零。
    // 在 Gerbicz 块里 maxerr > 0.42 只把这一块标为可疑（suspect），检查时整块重算；块外直接报错退出。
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
    // 【中文】输出结果：RES64 = 最低 64 位，RES2048 = 最低 2048 位；结果正好是 1 就是 PRP。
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

    // 【中文】x = 3。如果用了 -iters 或 -nogec，就不做 Gerbicz 检查，直接按顺序跑（测速、对残差用）。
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
        if (todo == total && !gec)  // added 2026-12-29: such a result looks like a checked one otherwise
            logWarn("this result was computed with -nogec: no Gerbicz check, do not submit it");
        printRes(canon(X), todo == total);
        return 0;
    }

    // ---- full test with Gerbicz check.
    // Iterations 0 .. G-1 all have mulc = 3 (exponent bits >= 40). y = 3x then satisfies y -> y^2,
    // so with d_s = prod_{u<=s} y_u (one y every B iterations): d_s == y_0 * d_(s-1)^(2^B).
    // 【中文】Gerbicz 检查的原理：
    //   前 G = n - 41 步（处理 E 的第 n-2 位到第 40 位）全都是"平方再乘 3"：x -> 3 x^2。
    //   令 y = 3x，则 3 * (3 x^2) = (3x)^2，即 y -> y^2：每一步 y 都只是平方。
    //   每 B 步记一次 y：y_0, y_1, ...，于是 y_s = y_(s-1)^(2^B)。
    //   维护累乘 d_s = y_0 * y_1 * ... * y_s（每 B 步只多一次乘法，开销 1/B = 0.1%）。则
    //       d_s = y_0 * (y_0 * ... * y_(s-1))^(2^B) = y_0 * d_(s-1)^(2^B)
    //   每 B^2 步验证一次这个等式：把 d_(s-1) 平方 B 次再乘 y_0，看是否等于 d_s（又多 B 次平方，开销 0.1%）。
    //   只要 x 或 d 在这期间出了任何错，等式几乎不可能还成立；不成立就回到这一段开头（Xs）重算。
    //   代码里：Xs = 本段开头的 x（y_0 = 3 * Xs），Dg = d，Tg = d_(s-1) 的拷贝。
    const long long G = (long long)n - 41;
    long long it = 0;
    // Checkpoint file: header (n, c, L, iteration; 4 x 8 bytes), the digits (int32 per digit), the carries (int64, two
    // per element), and since 2026-12-30 a trailer of 16 bytes: CK_MAGIC and the FNV-1a 64-bit hash of everything
    // before it. A resumed x is trusted by the Gerbicz check (the check starts from it), so a damaged checkpoint used
    // to give a wrong result without any warning; now it is refused. Files without the trailer (older dfprp) are still
    // read, and older dfprp reads the new files (it stops after the carries). The header is unchanged: the cloud
    // workers read only those 32 bytes.
    // 【中文】检查点文件：头（n、c、L、迭代数）+ 数字 + 进位，2026-12-30 起末尾再加 16 字节：标记 + 前面所有字节的
    // FNV-1a 64 位哈希。Gerbicz 检查是从恢复出来的 x 开始验的，所以检查点坏了以前会悄悄算出错误结果；现在会拒绝它。
    // 没有尾巴的旧文件照样能读，旧程序也能读新文件（读完进位就停，不管尾巴）。
    // 存检查点：先写到 .tmp 文件，写完、确认没出错再改名，这样写到一半断电或磁盘满都不会毁掉原来的检查点。
    const uint64_t CK_MAGIC = 0x3148534148504644ull;  // "DFPHASH1" read as little-endian bytes
    auto ckHash = [](uint64_t h, const void* p, size_t bytes) {
        const unsigned char* b = (const unsigned char*)p;
        for (size_t i = 0; i < bytes; ++i) h = (h ^ b[i]) * 0x100000001B3ull;
        return h;
    };
    const uint64_t FNV0 = 0xCBF29CE484222325ull;
    auto saveCk = [&](long long iter) {
        flush();
        readD(X.D);
        readCY(X.CY);
        std::string tmp = std::string(ckname) + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) { logWarn("could not write the checkpoint %s", tmp.c_str()); return; }
        uint64_t hdr[4] = {n, (uint64_t)cc, (uint64_t)L, (uint64_t)iter};
        uint64_t h = ckHash(FNV0, hdr, sizeof(hdr));
        h = ckHash(h, Dh.data(), 4 * Dh.size());
        h = ckHash(h, CYh.data(), 8 * CYh.size());
        const uint64_t tail[2] = {CK_MAGIC, h};
        bool ok = std::fwrite(hdr, 8, 4, f) == 4 && std::fwrite(Dh.data(), 4, Dh.size(), f) == Dh.size() &&
                  std::fwrite(CYh.data(), 8, CYh.size(), f) == CYh.size() && std::fwrite(tail, 8, 2, f) == 2;
        ok = std::fclose(f) == 0 && ok;
        if (!ok) {  // keep the previous checkpoint rather than replace it by a cut-off file
            std::remove(tmp.c_str());
            logWarn("could not write the checkpoint %s (disk full?): the previous one is kept", tmp.c_str());
            return;
        }
        std::remove(ckname);
        if (std::rename(tmp.c_str(), ckname) != 0) logWarn("could not save the checkpoint %s", ckname);
    };
    // 有检查点就从那里接着算（n、c、FFT 长度都要对得上，哈希要对）。主文件不能用时，再试一次完整的 .tmp
    // （改名前一刻被打断时只剩它）。
    // readCk: x and the iteration from a checkpoint that matches n, c and L and is intact; false otherwise. The .tmp
    // is used only when it is complete with a matching hash, and is passed over without a word otherwise.
    bool ckRefused = false;
    auto readCk = [&](const std::string& name, bool isTmp) {
        FILE* f = std::fopen(name.c_str(), "rb");
        if (!f) return false;
        uint64_t hdr[4], tail[2];
        const bool ours = std::fread(hdr, 8, 4, f) == 4 && hdr[0] == n && hdr[1] == (uint64_t)cc && hdr[2] == (uint64_t)L;
        const bool whole = ours && std::fread(Dh.data(), 4, Dh.size(), f) == Dh.size() &&
                           std::fread(CYh.data(), 8, CYh.size(), f) == CYh.size();
        const size_t ntail = whole ? std::fread(tail, 8, 2, f) : 0;
        const bool more = whole && std::fgetc(f) != EOF;
        std::fclose(f);
        if (!ours) return false;  // another test's file, or another FFT length (reported above)
        if (isTmp && (ntail != 2 || tail[0] != CK_MAGIC)) return false;
        if (!whole) {
            logWarn("the checkpoint %s is incomplete: not used", name.c_str());
            ckRefused = true;
            return false;
        }
        if (ntail == 0) {
            logInfo("the checkpoint %s has no hash (written by an older dfprp): used as it is", name.c_str());
        } else {
            uint64_t h = ckHash(FNV0, hdr, sizeof(hdr));
            h = ckHash(h, Dh.data(), 4 * Dh.size());
            h = ckHash(h, CYh.data(), 8 * CYh.size());
            if (ntail != 2 || tail[0] != CK_MAGIC || tail[1] != h || more) {
                if (isTmp) return false;
                logWarn("the checkpoint %s is DAMAGED (its hash does not match): not used", name.c_str());
                ckRefused = true;
                return false;
            }
        }
        writeD(X.D, Dh.data());
        writeCY(X.CY, CYh.data());
        it = (long long)hdr[3];
        logInfo("resumed from %s at iteration %lld", name.c_str(), it);
        return true;
    };
    if (resume && !readCk(ckname, false) && !readCk(std::string(ckname) + ".tmp", true) && ckRefused)
        logWarn("no usable checkpoint for 2^%u-%lld: starting from the beginning", n, cc);
    itl = itStart = it;
    int fails = 0;
    const long long S = (long long)GB * GB;
    inGec = true;
    // 主循环：每圈是一个 Gerbicz 段（最多 B^2 = 100 万步），段末检查，通过就存档，失败就回滚重算（累计失败 5 次就放弃）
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
    // 【中文】最后剩下的 R 步（不到 B 步的零头，加上 E 最低 40 位，这里 mulc 不全是 3），上面的检查管不到。
    // 办法：从同一个起点 Xs，另走一条"每步都乘 3"的链 R 步，得到 V；这条链本身用 Gerbicz 检查验证。
    // E 的最低 R 位是 (2^R - 1) - c，比"全是 1"正好少 c，所以真实结果 r 满足 r * 3^c = V (mod N)。
    // r * 3^c 在 CPU 上精确计算（times3pow），等于 V 就说明 r 是对的。c 很大时退化为"算两遍比对"。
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
