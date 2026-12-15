// dfprp: weighted real FFT mod 2^n - c (four-step W x H: fwdW, tail, invW; carryFused = invW + the next fwdW).
// Two arithmetic modes:
// - default (FP32 + M31): computed twice at once, in FP32 (approximate) and exactly in GF(p^2), p = M31 = 2^31 - 1
//   (a "complex" NTT; i^2 = -1);
// - FP64 (#define FP64): a plain double-precision complex FFT, for GPUs with full-rate FP64 (P100, V100, A100,
//   H100, B200); the description below of values, weights and rounding is that of the default mode.
// Every complex value is a float4: .x/.y = FP32 complex, .z/.w = the GF(p^2) element (bit pattern of two uints).
// The exact result z_j of the convolution is rebuilt as z = r + p * round((z_fp32 - r) / p) with r = z mod p
// from the NTT, so the FP32 part only has to be accurate to +-p/2 and words can be ~15-17 bits wide.
// GF(p) facts used: 2^31 == 1, so multiplying by a power of two is a 31-bit rotation; 1/2 = 2^30, 1/sqrt2 = 2^15;
// 2 and c = 25 have odd order, so the DWT weights 2^(k/L) and c^(j/L) exist in GF(p).
// The same source is compiled as OpenCL C or, with DFPRP_CUDA defined, as CUDA C++ (NVRTC); the macros below
// hide the differences, so the kernel code uses only scalar components and these helpers.
// Compile-time constants: W, H, NEXP, CC, TG, NH, WGW, WGT, WSTAGES, HSTAGES, MU (= L^-1 mod 31), LOGN (= log2 N).
// WG = work-items per work-group: WGW in the line kernels (fwdW, invW, carryFused), WGT in the tail kernels.
// DIG16 (set by the host when no digit is wider than 16 bits): digits are stored as 16-bit pairs.
// Carries: the carry out of element m is c1 ~ bits/word + log2(c) + 13 bits. It is split into lo (|lo| < 2^(e-1),
// e = width of digits 2m+2 and 2m+3, added at digit 2m+2 of element m+1) and q2 = round(c1 / 2^e) (added at digit
// 2m+4 of element m+2, almost always 0). Both are packed into one 64-bit word per element, lo in the upper 40 bits
// and q2 in the low 24 bits, so the carry array costs 8 bytes per element whatever the word size.

// ===================================================================================================================
// 【中文导读】这个文件在 GPU 上运行。主机（dfprp.cpp）在运行时把它和一串 #define 拼起来交给显卡驱动编译。
// 一次平方 = fwdW -> tail -> invW 三个 kernel（--fused 时 carryFused + tail 两个）：
//   fwdW       每行（W 个复数）一个 work-group：加进位、乘权重、行 FFT、乘扭转因子
//   tail       每个 work-group 几列：列 FFT、逐点平方（sqpair）、逆列 FFT
//   invW       每行：去扭转、逆行 FFT、除权重、四舍五入、拆成数字和进位
//   carryFused invW + 下一次的 fwdW 合成一个，进位通过显存在相邻行之间传递
// 默认模式里每个"复数"是一个 float4：.x .y 是 FP32 复数（近似值），.z .w 是 GF(p^2) 元素的两个分量
// （p = 2^31 - 1，按 uint 的位模式存在 float 里）。每一步运算两部分同时做，最后用精确的模 p 余数
// 和 FP32 近似值拼出精确的整数（见 hround）。FP64 模式里"复数"就是普通的 double2。
// -------------------------------------------------------------------------------------------------------------------
// 下面这些宏让同一份源码既能当 OpenCL C 编译（AMD、Intel、NVIDIA 的 OpenCL），
// 也能当 CUDA C++ 编译（NVIDIA 的 NVRTC，此时主机会先定义 DFPRP_CUDA）。
// ===================================================================================================================
#ifdef DFPRP_CUDA
typedef unsigned int uint;
typedef unsigned long long ulong;  // long is 64-bit on the LP64 Linux targets
#define KERNEL extern "C" __global__ void __launch_bounds__(WG)
#define GLOBAL
#define LOCAL
#define LDS __shared__
#define DEVFN static __device__ __forceinline__
#define BARRIER() __syncthreads()
#define GFENCE() __threadfence()
DEVFN uint group_id() { return blockIdx.x; }
DEVFN uint local_id() { return threadIdx.x; }
DEVFN float4 F4(float a, float b, float c, float d) { return make_float4(a, b, c, d); }
DEVFN double2 D2(double a, double b) { return make_double2(a, b); }
DEVFN int2 I2(int a, int b) { return make_int2(a, b); }
#ifdef DIG16
typedef short2 DT;
DEVFN DT MKD(int a, int b) { return make_short2((short)a, (short)b); }
#else
typedef int2 DT;
DEVFN DT MKD(int a, int b) { return make_int2(a, b); }
#endif
typedef long long CS;  // packed carry
DEVFN uint F2U(float f) { return __float_as_uint(f); }
DEVFN float U2F(uint u) { return __uint_as_float(u); }
#define FMAF fmaf
#define RINTF rintf
#define FABSF fabsf
#define FMAXF fmaxf
DEVFN uint atom_max(uint* p, uint v) { return atomicMax(p, v); }
DEVFN uint atom_xchg(volatile uint* p, uint v) { return atomicExch((uint*)p, v); }
DEVFN uint atom_or(volatile uint* p, uint v) { return atomicOr((uint*)p, v); }
#else
#ifdef FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define D2(a, b) ((double2)((a), (b)))
#endif
#define KERNEL __kernel __attribute__((reqd_work_group_size(WG, 1, 1))) void
#define GLOBAL __global
#define LOCAL __local
#define LDS __local
#define DEVFN inline __attribute__((always_inline))
#define BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
#define GFENCE() mem_fence(CLK_GLOBAL_MEM_FENCE)
#define group_id() ((uint)get_group_id(0))
#define local_id() ((uint)get_local_id(0))
#define F4(a, b, c, d) ((float4)((a), (b), (c), (d)))
#define I2(a, b) ((int2)((a), (b)))
#ifdef DIG16
typedef short2 DT;
#define MKD(a, b) ((short2)((short)(a), (short)(b)))
#else
typedef int2 DT;
#define MKD(a, b) ((int2)((a), (b)))
#endif
typedef long CS;  // packed carry
#define F2U(f) as_uint(f)
#define U2F(u) as_float(u)
#define FMAF fma
#define RINTF rint
#define FABSF fabs
#define FMAXF fmax
#define atom_max atomic_max
#define atom_xchg atomic_xchg
#define atom_or atomic_or
#endif

// NC = 复数元素个数 = W*H；LL = 实数长度 L = 2*NC；WS = 权重表的拆分大小
#define NC (W * H)
#define LL (2 * NC)
#define WG WGW
#define WS 512u  // weight table split: j = jh * WS + jl

// 进位打包：一个 64 位整数里放两个进位，高 40 位是 lo（加到下一个元素），低 24 位是 q2（加到下下个元素）
// ---- packed carries: lo in bits 24..63, q2 in bits 0..23 (two's complement)
DEVFN CS packCY(long lo, long q2) { return (CS)(((ulong)lo << 24) | ((ulong)q2 & 0xFFFFFFul)); }
DEVFN long cyLo(CS v) { return (long)(v >> 24); }
DEVFN long cyHi(CS v) { return (long)((CS)((ulong)v << 40) >> 40); }

// 【中文】复数基本运算：加、减、乘、共轭、乘 -i 或 +i（mulmi）、乘 i、除以 2、乘 1/sqrt2
#ifdef FP64
// ---- FP64 mode: double-precision complex values
typedef double df;     // weight table entry: the weight
typedef double2 C;
#define SQRT1_2D 0.70710678118654752440
DEVFN C cadd(C a, C b) { return D2(a.x + b.x, a.y + b.y); }
DEVFN C csub(C a, C b) { return D2(a.x - b.x, a.y - b.y); }
DEVFN C cmul(C a, C b) { return D2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x)); }
DEVFN C conjg(C a) { return D2(a.x, -a.y); }
DEVFN C mulmi(C a, int dir) { return dir > 0 ? D2(a.y, -a.x) : D2(-a.y, a.x); }  // * -i (forward) or * +i
DEVFN C muli(C a) { return D2(-a.y, a.x); }
DEVFN C chalf(C a) { return D2(a.x * 0.5, a.y * 0.5); }
DEVFN C csqrthalf(C a) { return D2(a.x * SQRT1_2D, a.y * SQRT1_2D); }
DEVFN C cscale(C a, double s) { return D2(a.x * s, a.y * s); }
#else
typedef float2 df;     // weight table entry: (FP32 weight, bits of the GF(p) weight factor)
typedef float4 C;
#define MP 0x7FFFFFFFu
#define SQRT1_2F 0.70710678118654752440f

// 【中文】GF(p) 运算，p = 2^31 - 1。关键是 2^31 ≡ 1 (mod p)：
//   mred：x = hi * 2^31 + lo ≡ hi + lo，所以把最高位加回低 31 位就完成取模（结果可能等于 p，也代表 0）
//   mmul：62 位乘积拆成低 31 位和高 31 位相加，再 mred 一次
//   mrot：乘 2^s 就是 31 位里循环左移 s 位
//   mhalf：除以 2：偶数直接右移；奇数 x 等于 (x + p)/2 = (x >> 1) + 2^30
// ---- GF(p) arithmetic on values in [0, p] (p itself also stands for 0)
DEVFN uint mred(uint x) { return (x & MP) + (x >> 31); }
DEVFN uint madd(uint a, uint b) { return mred(a + b); }
DEVFN uint msub(uint a, uint b) { return mred(a + (MP - b)); }
DEVFN uint mneg(uint a) { return MP - a; }
DEVFN uint mmul(uint a, uint b) {
    ulong t = (ulong)a * b;
    return mred((uint)(t & MP) + (uint)(t >> 31));
}
DEVFN uint mrot(uint x, uint s) { return s ? (((x << s) & MP) | (x >> (31 - s))) : x; }  // x * 2^s, s < 31
DEVFN uint mhalf(uint x) { return (x >> 1) | ((x & 1u) << 30); }                     // x / 2

// 【中文】混合复数：MKH 把 FP32 实部虚部 + GF(p^2) 实部虚部装进一个 float4；每个运算对两部分各做一遍
// ---- hybrid complex values
DEVFN C MKH(float fx, float fy, uint mx, uint my) { return F4(fx, fy, U2F(mx), U2F(my)); }
DEVFN uint MRE(C a) { return F2U(a.z); }
DEVFN uint MIM(C a) { return F2U(a.w); }
DEVFN C cadd(C a, C b) { return MKH(a.x + b.x, a.y + b.y, madd(MRE(a), MRE(b)), madd(MIM(a), MIM(b))); }
DEVFN C csub(C a, C b) { return MKH(a.x - b.x, a.y - b.y, msub(MRE(a), MRE(b)), msub(MIM(a), MIM(b))); }
DEVFN C cmul(C a, C b) {
    const uint ar = MRE(a), ai = MIM(a), br = MRE(b), bi = MIM(b);
    return MKH(FMAF(a.x, b.x, -a.y * b.y), FMAF(a.x, b.y, a.y * b.x),
               msub(mmul(ar, br), mmul(ai, bi)), madd(mmul(ar, bi), mmul(ai, br)));
}
DEVFN C conjg(C a) { return MKH(a.x, -a.y, MRE(a), mneg(MIM(a))); }
// multiply by -i (forward) or +i (inverse)
DEVFN C mulmi(C a, int dir) {
    return dir > 0 ? MKH(a.y, -a.x, MIM(a), mneg(MRE(a))) : MKH(-a.y, a.x, mneg(MIM(a)), MRE(a));
}
DEVFN C muli(C a) { return MKH(-a.y, a.x, mneg(MIM(a)), MRE(a)); }
DEVFN C chalf(C a) { return MKH(a.x * 0.5f, a.y * 0.5f, mhalf(MRE(a)), mhalf(MIM(a))); }
DEVFN C csqrthalf(C a) { return MKH(a.x * SQRT1_2F, a.y * SQRT1_2F, mrot(MRE(a), 15), mrot(MIM(a), 15)); }
#endif

// 【中文】小 DFT（"蝶形"）：dft2 / dft4 / dft8 直接写出长度 2、4、8 的 DFT。dir = 1 正变换，-1 逆变换。
// dft8 = 两个 dft4（偶数位、奇数位）+ 乘旋转因子 w8^1 = (1 - i)/sqrt2、w8^2 = -i、w8^3 + 合并
DEVFN void dft2(C* x) { C t = x[0]; x[0] = cadd(t, x[1]); x[1] = csub(t, x[1]); }
DEVFN void dft4(C* x, int dir) {
    C v0 = cadd(x[0], x[2]), v1 = csub(x[0], x[2]), v2 = cadd(x[1], x[3]), v3 = mulmi(csub(x[1], x[3]), dir);
    x[0] = cadd(v0, v2); x[2] = csub(v0, v2); x[1] = cadd(v1, v3); x[3] = csub(v1, v3);
}
// the GF(p^2) twiddle tables are built so that w_P^(P/4) = -i and w_P^(P/8) = (1 - i)/sqrt2, as in C
DEVFN void dft8(C* x, int dir) {
    C e[4], o[4];
    for (int q = 0; q < 4; ++q) { e[q] = x[2 * q]; o[q] = x[2 * q + 1]; }
    dft4(e, dir); dft4(o, dir);
    C a = o[1], b = o[3];
    o[1] = csqrthalf(cadd(a, mulmi(a, dir)));
    o[3] = csqrthalf(csub(mulmi(b, dir), b));
    o[2] = mulmi(o[2], dir);
    for (int q = 0; q < 4; ++q) { x[q] = cadd(e[q], o[q]); x[q + 4] = csub(e[q], o[q]); }
}

// 【中文】基 3、基 5 的 DFT（只在 FP64 模式、长度是 9/8、5/4、3/2 乘 2 的幂时用）。
// GF(p^2) 里不一定有 3 次、5 次单位根，所以 FP32 + M31 模式不支持这些长度。
// radix 3 and 5 (FP64 mode only: lengths 9/8, 5/4 and 3/2 times a power of two)
#ifdef FP64
#define SIN3 0.86602540378443864676   // sin(2 pi / 3)
#define COS5A 0.30901699437494742410  // cos(2 pi / 5)
#define COS5B -0.80901699437494742410 // cos(4 pi / 5)
#define SIN5A 0.95105651629515357212  // sin(2 pi / 5)
#define SIN5B 0.58778525229247312917  // sin(4 pi / 5)
DEVFN void dft3(C* x, int dir) {
    C t1 = cadd(x[1], x[2]);
    C t2 = csub(x[0], chalf(t1));
    C t3 = mulmi(cscale(csub(x[1], x[2]), SIN3), dir);
    x[0] = cadd(x[0], t1);
    x[1] = cadd(t2, t3);
    x[2] = csub(t2, t3);
}
DEVFN void dft5(C* x, int dir) {
    C a1 = cadd(x[1], x[4]), a2 = cadd(x[2], x[3]), b1 = csub(x[1], x[4]), b2 = csub(x[2], x[3]);
    C r1 = cadd(x[0], cadd(cscale(a1, COS5A), cscale(a2, COS5B)));
    C r2 = cadd(x[0], cadd(cscale(a1, COS5B), cscale(a2, COS5A)));
    C i1 = mulmi(cadd(cscale(b1, SIN5A), cscale(b2, SIN5B)), dir);
    C i2 = mulmi(csub(cscale(b1, SIN5B), cscale(b2, SIN5A)), dir);
    x[0] = cadd(x[0], cadd(a1, a2));
    x[1] = cadd(r1, i1);
    x[4] = csub(r1, i1);
    x[2] = cadd(r2, i2);
    x[3] = csub(r2, i2);
}
#define DFT_ODD(x, R, dir) { if ((R) == 3) dft3(x, dir); else dft5(x, dir); }
#else
#define DFT_ODD(x, R, dir) {}
#endif

// 【中文】Stockham 形式的 FFT 一级（宏，不能在中间插注释，所以说明写在这里）：
//   数据在 LDS（同一个 work-group 的线程共享的片上内存，比显存快得多）里，共 NB 个长度 P 的数组。
//   每个线程负责一个或几个蝶形：读入 R 个相距 P/R 的元素 -> BARRIER（等所有线程都读完，才能覆盖）->
//   乘旋转因子 tw -> 做基 R 的小 DFT -> 写到新位置 j = (i - k)*R + k 起、间隔 PS 的 R 个位置 -> BARRIER。
//   PS 是"已经完成的子长度"，每一级乘以 R；log_R(P) 级之后就是完整的 FFT，而且顺序已经是自然顺序，
//   不需要另外做位反转（bit reversal）。
// One Stockham stage, in place in local memory a (NB arrays of length P), radix R (8, 5, 4, 3 or 2), sub-length PS.
// tw[j] = exp(-2 pi i j / P).
#define FFT_STAGE(a, P, NB, R, PS, tw, dir)                                                          \
    {                                                                                                \
        const uint nbf = (P) / (R), tot = (NB) * nbf;                                                \
        C x[((NB) * ((P) / (R)) + WG - 1) / WG][8];                                                  \
        _Pragma("unroll") for (uint u = 0; u < ((NB) * ((P) / (R)) + WG - 1) / WG; ++u) {           \
            const uint g = t + u * WG;                                                               \
            if (g < tot) {                                                                           \
                const uint arr = g / nbf, i = g % nbf;                                               \
                _Pragma("unroll") for (uint r = 0; r < (R); ++r) x[u][r] = a[arr * (P) + i + r * nbf]; \
            }                                                                                        \
        }                                                                                            \
        BARRIER();                                                                                   \
        _Pragma("unroll") for (uint u = 0; u < ((NB) * ((P) / (R)) + WG - 1) / WG; ++u) {           \
            const uint g = t + u * WG;                                                               \
            if (g < tot) {                                                                           \
                const uint arr = g / nbf, i = g % nbf, k = i % (PS);                                 \
                if ((PS) > 1) {                                                                      \
                    const uint stepi = k * ((P) / ((R) * (PS)));                                     \
                    _Pragma("unroll") for (uint r = 1; r < (R); ++r) {                               \
                        C w = tw[r * stepi];                                                         \
                        if ((dir) < 0) w = conjg(w);                                                 \
                        x[u][r] = cmul(x[u][r], w);                                                  \
                    }                                                                                \
                }                                                                                    \
                if ((R) == 8) dft8(x[u], dir);                                                       \
                else if ((R) == 4) dft4(x[u], dir);                                                  \
                else if ((R) == 2) dft2(x[u]);                                                       \
                else DFT_ODD(x[u], R, dir)                                                           \
                const uint j = (i - k) * (R) + k;                                                    \
                _Pragma("unroll") for (uint r = 0; r < (R); ++r) a[arr * (P) + j + r * (PS)] = x[u][r]; \
            }                                                                                        \
        }                                                                                            \
        BARRIER();                                                                                   \
    }
// HSTAGES 由主机生成，例如 "STH(8,1) STH(8,8) STH(4,64)" 就是长度 256 = 8*8*4 的三级（列方向的 FFT 用）
// HSTAGES expands to a list of STH(R, PS) items (host generated); NB_ must be #defined to a literal around
// each use. The line FFT uses the passes below instead.
#define STH(R, PS) FFT_STAGE(a_, H, NB_, R, PS, tw_, dir_)
#define FFTH_RUN(a, tw, dir) { LOCAL C* a_ = (a); GLOBAL const C* tw_ = (tw); const int dir_ = (dir); HSTAGES }

// 【中文】行方向（长度 W）的 FFT 改写成"一级一级"(pass)的形式。每一级做的事和上面的 FFT_STAGE 完全一样
// （读 R 个值、乘旋转因子、做基 R 的小 DFT、写回去），但"从哪里读、写到哪里"变成了参数：
//   第一级直接从数据原本所在的地方读（刚算好的加权数字，或显存里的 A），最后一级直接写到目的地，
//   只有中间几级才经过 LDS。于是 LDS 的读写量减半，同步(barrier)次数从每级 2 次降到每次变换 3 次。
// RD(idx, u, r) 读第 idx 个输入，WR(idx, u, r, v) 写第 idx 个输出；PRE / POST 是写之前、写之后的同步。
// NXW = 每个线程最多负责几个蝶形。
// ---- the line FFT (length W) as passes. A pass does exactly what FFT_STAGE does, but where its values come from
// and go to is a parameter: the first pass of a transform takes them where they already are (the weighted digits,
// or the values in A) and the last pass writes them straight to their destination, so only the passes in between
// go through local memory. RD(idx, u, r) reads input idx, WR(idx, u, r, v) writes output idx; PRE / POST are the
// barriers around the writes. NXW = butterflies per work-item.
#define FFT_PASSW(R, PS, RD, WR, PRE, POST)                                                          \
    {                                                                                                \
        const uint nbf = W / (R);                                                                    \
        C x[NXW][8];                                                                                 \
        _Pragma("unroll") for (uint u = 0; u < NXW; ++u) {                                           \
            const uint i = t + u * WG;                                                               \
            if (i < nbf) {                                                                           \
                _Pragma("unroll") for (uint r = 0; r < (R); ++r) x[u][r] = RD(i + r * nbf, u, r);    \
            }                                                                                        \
        }                                                                                            \
        PRE                                                                                          \
        _Pragma("unroll") for (uint u = 0; u < NXW; ++u) {                                           \
            const uint i = t + u * WG;                                                               \
            if (i < nbf) {                                                                           \
                const uint k = i % (PS);                                                             \
                if ((PS) > 1) {                                                                      \
                    const uint stepi = k * (W / ((R) * (PS)));                                       \
                    _Pragma("unroll") for (uint r = 1; r < (R); ++r) {                               \
                        C w = twW_[r * stepi];                                                       \
                        if (dir_ < 0) w = conjg(w);                                                  \
                        x[u][r] = cmul(x[u][r], w);                                                  \
                    }                                                                                \
                }                                                                                    \
                if ((R) == 8) dft8(x[u], dir_);                                                      \
                else if ((R) == 4) dft4(x[u], dir_);                                                 \
                else if ((R) == 2) dft2(x[u]);                                                       \
                else DFT_ODD(x[u], R, dir_)                                                          \
                const uint j = (i - k) * (R) + k;                                                    \
                _Pragma("unroll") for (uint r = 0; r < (R); ++r) WR(j + r * (PS), u, r, x[u][r]);    \
            }                                                                                        \
        }                                                                                            \
        POST                                                                                         \
    }
// 第一级（PWF）、中间级（PWM）、最后一级（PWL）、只有一级时（PWFL）。每个 kernel 在用之前定义自己的
// RDW_FIRST / WRW_LAST。PWNOP 只给 -diag 用：不做 FFT，只把输入搬到输出，用来量别的部分花多少时间。
// WSTAGES is a list of PWF / PWM / PWL (PWFL when a transform is one pass) items, HSTAGES one of STH items, both
// host generated. Each kernel defines its own RDW_FIRST / WRW_LAST before using them. PWNOP (-diag only) moves the
// values without transforming them.
#define BAR BARRIER();
#define NOBAR
#define RDW_LDS(idx, u, r) s1[idx]
#define WRW_LDS(idx, u, r, v) s1[idx] = (v)
#define PWF(R, PS) FFT_PASSW(R, PS, RDW_FIRST, WRW_LDS, NOBAR, BAR)
#define PWM(R, PS) FFT_PASSW(R, PS, RDW_LDS, WRW_LDS, BAR, BAR)
#define PWL(R, PS) FFT_PASSW(R, PS, RDW_LDS, WRW_LAST, NOBAR, NOBAR)
#define PWFL(R, PS) FFT_PASSW(R, PS, RDW_FIRST, WRW_LAST, NOBAR, NOBAR)
#define PWNOP                                                                                        \
    {                                                                                                \
        for (uint w_ = t; w_ < W; w_ += WG) {                                                        \
            const uint u = 0, r = 0;                                                                 \
            C v_ = RDW_FIRST(w_, u, r);                                                              \
            WRW_LAST(w_, u, r, v_);                                                                  \
        }                                                                                            \
    }
#define FFTW_PASSES(tw, dir) { GLOBAL const C* twW_ = (tw); const int dir_ = (dir); WSTAGES }

// 【中文】数字位置与权重。PT 表每个元素一个 32 位字（由主机算好），字段见下面的 PT_* 宏。
// 权重 = 两张小表（WH[jh]、WL[jl]，j = jh*512 + jl）相乘，再乘 2^ce 补上整数部分。
// ---- digit positions and weights.  B(j) = ceil(n j / L) is the bit position of digit j. For element m (digits 2m
// and 2m+1) the host packs what the kernels need into one word, PT[h * W + w] with m = h + H w:
//   bits 0-1, 2-3      ce of digit 2m, 2m+1: the weight is the table product times 2^ce
//   bits 4-8, 9-13     the rotation that completes the GF(p) weight of digit 2m, 2m+1 (FP32 + M31 mode)
//   bits 14-19, 20-25  the widths of digits 2m and 2m+1: B(2m+1) - B(2m), B(2m+2) - B(2m+1)
//   bits 26-31         B(2m+4) - B(2m+2), the width of element m+1
// wtab = [WH(NH) | WL(WS) | iWH(NH) | iWL(WS)], each entry (FP32 factor, bits of the GF(p) factor c^(.../L))
#define PT_CE0(p) ((p) & 3u)
#define PT_CE1(p) (((p) >> 2) & 3u)
#define PT_ROT0(p) (((p) >> 4) & 31u)
#define PT_ROT1(p) (((p) >> 9) & 31u)
#define PT_W0(p) (((p) >> 14) & 63u)
#define PT_W1(p) (((p) >> 20) & 63u)
#define PT_E(p) ((p) >> 26)
#ifdef FP64
// wtab = [WH(NH) | WL(WS) | iWH(NH) | iWL(WS)] as doubles (the inverse weights include 1/N)
DEVFN double wgtF(GLOBAL const df* wt, uint j, uint ce) { return wt[j / WS] * wt[NH + j % WS] * (double)(1u << ce); }
DEVFN double iwgtF(GLOBAL const df* wt, uint j, uint ce) {
    return wt[NH + WS + j / WS] * wt[2 * NH + WS + j % WS] * (ce == 0 ? 1.0 : ce == 1 ? 0.5 : 0.25);
}
#else
// the GF(p) weight 2^((ce L - rs)/L) is a rotation by rot = MU (ce L - rs) mod 31, which the host puts in PT
DEVFN float wgtF(GLOBAL const df* wt, uint j, uint ce) { return wt[j / WS].x * wt[NH + j % WS].x * (float)(1u << ce); }
DEVFN float iwgtF(GLOBAL const df* wt, uint j, uint ce) {
    return wt[NH + WS + j / WS].x * wt[2 * NH + WS + j % WS].x * (ce == 0 ? 1.0f : ce == 1 ? 0.5f : 0.25f);
}
DEVFN uint wgtM(GLOBAL const df* wt, uint j, uint rot) {
    return mrot(mmul(F2U(wt[j / WS].y), F2U(wt[NH + j % WS].y)), rot);
}
DEVFN uint iwgtM(GLOBAL const df* wt, uint j, uint rot) {  // includes 1/N = 2^-LOGN
    return mrot(mmul(F2U(wt[NH + WS + j / WS].y), F2U(wt[2 * NH + WS + j % WS].y)), (62 - rot - (LOGN % 31)) % 31);
}
DEVFN uint tomod(long d) { return d < 0 ? (uint)(d + MP) : (uint)d; }  // |d| < p
#endif

// 【中文】平衡取余：把 v 拆成 d + carry * 2^b，其中 d 在 [-2^(b-1), 2^(b-1)) 里（"四舍五入"式的取余）
DEVFN long bal(long v, uint b, long* carry) {
    const long base = 1L << b, hb = base >> 1;
    long d = ((v + hb) & (base - 1)) - hb;
    *carry = (v - d) >> b;
    return d;
}

// 【中文】四步法的扭转因子 w_NC^e：e 可以到 NC-1，存整张表太大，所以拆成 e = (e / W)*W + e % W，
// 用两张小表相乘。
// twN1[i] = w_N^i for i < W ; twN2[i] = w_N^(W i) = w_H^i for i < H
DEVFN C twN(GLOBAL const C* twN1, GLOBAL const C* twN2, uint e) { return cmul(twN1[e % W], twN2[e / W]); }
#define TWN(e) twN(twN1, twN2, (e))
// DIAG (-diag k: timing diagnosis only, the results are meaningless) switches parts off: bit 0 / bit 1 = no line /
// column FFT stages (the host leaves WSTAGES / HSTAGES empty), bit 2 = no weights, rounding and carry arithmetic,
// bit 3 = no four-step twist, bit 4 = no pair squaring.
#ifndef DIAG
#define DIAG 0
#endif
#if DIAG & 8
#define TWIST(v, e) (v)
#define UNTWIST(v, e) (v)
#else
#define TWIST(v, e) cmul((v), TWN(e))
#define UNTWIST(v, e) cmul((v), conjg(TWN(e)))
#endif

// 【中文】正变换前：数字乘权重。FP32 部分乘实数权重；GF(p) 部分乘对应的 GF(p) 权重（负数先加 p 变成 [0, p)）。
// digits (d0, d1) of complex element m -> weighted value
#ifdef FP64
DEVFN C weighed(GLOBAL const df* WT, uint pt, uint m, long d0, long d1) {
#if DIAG & 4
    return D2((double)d0, (double)d1);
#endif
    return D2((double)d0 * wgtF(WT, 2 * m, PT_CE0(pt)), (double)d1 * wgtF(WT, 2 * m + 1, PT_CE1(pt)));
}
#else
DEVFN C weighed(GLOBAL const df* WT, uint pt, uint m, long d0, long d1) {
#if DIAG & 4
    return MKH((float)d0, (float)d1, tomod(d0), tomod(d1));
#endif
    return MKH((float)d0 * wgtF(WT, 2 * m, PT_CE0(pt)), (float)d1 * wgtF(WT, 2 * m + 1, PT_CE1(pt)),
               mmul(tomod(d0), wgtM(WT, 2 * m, PT_ROT0(pt))), mmul(tomod(d1), wgtM(WT, 2 * m + 1, PT_ROT1(pt))));
}
#endif

// 一个元素的加权值：数字 2m、2m+1 加上前面元素留下的进位
// one weighted element: digits 2m and 2m+1 with the carries of the elements before it added
DEVFN C fwdElem(GLOBAL const DT* D, GLOBAL const CS* CY, GLOBAL const df* WT, GLOBAL const uint* PT, uint h, uint w) {
    const uint pos = h * W + w;
    const uint m = h + H * w;
    // two-level carry: lo of element m-1 and q2 of element m-2 (both land at digit 2m)
    const uint m1 = m == 0 ? NC - 1 : m - 1;
    const uint m2 = m < 2 ? m + NC - 2 : m - 2;
    const long cin = cyLo(CY[(m1 % H) * W + m1 / H]) * (m == 0 ? CC : 1) +
                     cyHi(CY[(m2 % H) * W + m2 / H]) * (m < 2 ? CC : 1);
    const DT d = D[pos];
    const uint pt = PT[pos];
    long c0;
    long d0 = bal((long)d.x + cin, PT_W0(pt), &c0);
    long d1 = (long)d.y + c0;
    return weighed(WT, pt, m, d0, d1);
}

// 【中文】fwdW：一个 work-group 处理一行 h（W 个复数元素）。第一级直接从数字算出加权值（fwdElem），
// 中间几级经过 LDS，最后一级乘扭转因子 w_NC^(h * kw) 直接写进显存 A。
// fwdW: one work-group per line h. The first pass weighs the digits, the last multiplies by the four-step twiddle
// and writes to A; only the passes in between go through local memory.
#define RDW_FIRST(idx, u, r) fwdElem(D, CY, WT, PT, h, (idx))
#define WRW_LAST(idx, u, r, v) A[h * W + (idx)] = TWIST((v), h * (idx));
KERNEL fwdW(GLOBAL const DT* D, GLOBAL const CS* CY, GLOBAL const df* WT, GLOBAL C* A,
            GLOBAL const C* twW, GLOBAL const C* twN1, GLOBAL const C* twN2, GLOBAL const uint* PT) {
    LDS C s1[W];
    const uint h = group_id(), t = local_id();
    FFTW_PASSES(twW, 1)
}
#undef RDW_FIRST
#undef WRW_LAST

// 【中文】实数 FFT 的配对平方。长度 L 的实数序列 x 被打包成 NC = L/2 个复数 z_m = x_(2m) + i x_(2m+1)。
// 复数 FFT 得到 Z_k 后：偶数位部分的频谱 E_k = (Z_k + conj(Z_(NC-k)))/2，
//                      奇数位部分的频谱 O_k = (Z_k - conj(Z_(NC-k)))/(2i)。
// 平方后的序列，它的偶数位频谱是 E^2 + w_NC^k * O^2，奇数位频谱是 2 E O；再打包成 E' + i O'。
// 所以频率 k 和 NC-k 必须一起处理，结果写回这两个位置。t2 = w_NC^k。mulpair 是两个不同的数相乘的版本。
// square step for a pair (k, N-k): Vk, Vn in/out. t2 = w_N^k.
DEVFN void sqpair(C* Vk, C* Vn, C t2) {
    C a = *Vk, b = conjg(*Vn);
    C E = chalf(cadd(a, b));
    C O = mulmi(chalf(csub(a, b)), 1);  // (a - b) / (2i)
    C P = cadd(cmul(E, E), cmul(t2, cmul(O, O)));
    C Q = cmul(E, O);
    Q = cadd(Q, Q);
    *Vk = cadd(P, muli(Q));
    *Vn = cadd(conjg(P), muli(conjg(Q)));
}
DEVFN void mulpair(C* Vk, C* Vn, C Uk, C Un, C t2) {
    C a = *Vk, b = conjg(*Vn);
    C Ex = chalf(cadd(a, b)), Ox = mulmi(chalf(csub(a, b)), 1);
    C c = Uk, d = conjg(Un);
    C Ey = chalf(cadd(c, d)), Oy = mulmi(chalf(csub(c, d)), 1);
    C E = cadd(cmul(Ex, Ey), cmul(t2, cmul(Ox, Oy)));
    C O = cadd(cmul(Ex, Oy), cmul(Ox, Ey));
    *Vk = cadd(E, muli(O));
    *Vn = cadd(conjg(E), muli(conjg(O)));
}

#undef WG
#define WG WGT
// 【中文】tail 的 work-group g 取哪些列：TG 列 c = g*TG ... 加上它们的"镜像列" W - c
// （第 0 列的镜像是第 W/2 列）。因为频率 k = c + W*kh 的配对 NC-k 正好在列 W - c、行 H-1-kh。
DEVFN uint tcol(uint g, uint arr) {
    uint c = g * TG + (arr < TG ? arr : arr - TG);
    return arr < TG ? c : (c == 0 ? W / 2 : W - c);
}
// 【中文】tail 的主体：读 2*TG 列到 LDS -> 列 FFT -> （mode 0）配对平方 / （mode 2）配对相乘 / （mode 1）直接写回
// -> 逆列 FFT -> 写回显存。g = 0 那组还要处理第 0 列和第 W/2 列内部的配对（它们和自己配对）。
// mode 0: square, 1: forward column FFT only, 2: multiply by Bf (already forward)
DEVFN void tailImpl(LOCAL C* s1, GLOBAL C* A, GLOBAL const C* Bf, GLOBAL const C* twH, GLOBAL const C* twN1,
                    GLOBAL const C* twN2, const int mode) {
    const uint g = group_id(), t = local_id();
    for (uint idx = t; idx < 2 * TG * H; idx += WG) {
        uint arr = idx % (2 * TG), kh = idx / (2 * TG);
        s1[arr * H + kh] = A[kh * W + tcol(g, arr)];
    }
    BARRIER();
#define NB_ (2 * TG)
    FFTH_RUN(s1, twH, 1)
#undef NB_
    if (mode == 1) {
        for (uint idx = t; idx < 2 * TG * H; idx += WG) {
            uint arr = idx % (2 * TG), kh = idx / (2 * TG);
            A[kh * W + tcol(g, arr)] = s1[arr * H + kh];
        }
        return;
    }
    LOCAL C* r = s1;
    const uint ntask = TG * H + (g == 0 ? 1 : 0);
    for (uint u = t; u < ntask; u += WG) {
        uint ia, ib, colA, colB, kk;
        LOCAL C* pa;
        LOCAL C* pb;
        if (g == 0 && u <= H) {
            if (u <= H / 2) { ia = u; ib = (H - u) % H; pa = pb = r; colA = colB = 0; kk = W * u; }
            else { ia = u - (H / 2 + 1); ib = H - 1 - ia; pa = pb = r + TG * H; colA = colB = W / 2; kk = W / 2 + W * ia; }
        } else {
            uint uu = g == 0 ? u - 1 : u;
            uint i = uu / H, kh = uu % H;
            uint c = g * TG + i;
            ia = kh; ib = H - 1 - kh;
            pa = r + i * H; pb = r + (TG + i) * H;
            colA = c; colB = W - c; kk = c + W * kh;
        }
        C a = pa[ia], b = pb[ib];
#if !(DIAG & 16)
        C tw2 = TWN(kk);
        if (mode == 0) sqpair(&a, &b, tw2);
        else mulpair(&a, &b, Bf[ia * W + colA], Bf[ib * W + colB], tw2);
#endif
        pa[ia] = a;
        if (!(pa == pb && ia == ib)) pb[ib] = b;
    }
    BARRIER();
#define NB_ (2 * TG)
    FFTH_RUN(s1, twH, -1)
#undef NB_
    for (uint idx = t; idx < 2 * TG * H; idx += WG) {
        uint arr = idx % (2 * TG), kh = idx / (2 * TG);
        A[kh * W + tcol(g, arr)] = s1[arr * H + kh];
    }
}

// 三个入口：tail 平方；tailFwd 只做正向列 FFT（为相乘准备第二个数）；tailMul 乘以 Bf
KERNEL tail(GLOBAL C* A, GLOBAL const C* twH, GLOBAL const C* twN1, GLOBAL const C* twN2) {
    LDS C s1[2 * TG * H];
    tailImpl(s1, A, A, twH, twN1, twN2, 0);
}
KERNEL tailFwd(GLOBAL C* A, GLOBAL const C* twH, GLOBAL const C* twN1, GLOBAL const C* twN2) {
    LDS C s1[2 * TG * H];
    tailImpl(s1, A, A, twH, twN1, twN2, 1);
}
KERNEL tailMul(GLOBAL C* A, GLOBAL const C* twH, GLOBAL const C* twN1, GLOBAL const C* twN2, GLOBAL const C* Bf) {
    LDS C s1[2 * TG * H];
    tailImpl(s1, A, Bf, twH, twN1, twN2, 2);
}
#undef WG
#define WG WGW

#ifndef FP64
// 【中文】混合模式的核心：精确值 z = r + p * q，r = z mod p（来自 GF(p) 部分，精确），
// q = round((zf - r)/p)（来自 FP32 近似值）。只要 FP32 的误差小于 p/2，q 就是对的。
// err = (zf - r)/p 离最近整数的距离，就是 maxerr，必须远小于 0.5。
// exact value z from the FP32 approximation zf and the residue r = z mod p; err = distance of (zf - r)/p from an
// integer (must stay well below 0.5)
DEVFN long hround(float zf, uint r, float* err) {
    if (r == MP) r = 0;
    const float q = (zf - (float)r) * (1.0f / (float)MP);
    const float tq = RINTF(q);
    *err = FABSF(q - tq);
    return (long)r + (long)tq * (long)MP;
}
#endif

// 【中文】逆变换后：除以权重（逆权重表），四舍五入得到整数 r0、r1（数字 2m、2m+1 的卷积值，可能有四十多位），
// 乘 mulc（1 或 3），平衡成本位宽度的数字，进位 c1 拆成 lo（给元素 m+1）和 q2（给元素 m+2）。
// 返回这两个数字的舍入误差中较大的一个。
// inverse half for element m of value v: rounded digits (d0, d1) and the split carry; returns the round-off
DEVFN float unweigh(GLOBAL const df* WT, uint pt, uint m, C v, int mulc, int2* dig, long* cy) {
#if DIAG & 4
    *dig = I2((int)v.x & 7, (int)v.y & 7);
    cy[0] = 0;
    cy[1] = 0;
    return 0.0f;
#endif
    const uint ce0 = PT_CE0(pt), ce1 = PT_CE1(pt);
    float e0, e1;
#ifdef FP64
    const double x0 = v.x * iwgtF(WT, 2 * m, ce0), x1 = v.y * iwgtF(WT, 2 * m + 1, ce1);
    const double t0 = rint(x0), t1 = rint(x1);
    e0 = (float)fabs(x0 - t0);
    e1 = (float)fabs(x1 - t1);
    long r0 = (long)t0, r1 = (long)t1;
#else
    long r0 = hround(v.x * iwgtF(WT, 2 * m, ce0), mmul(MRE(v), iwgtM(WT, 2 * m, PT_ROT0(pt))), &e0);
    long r1 = hround(v.y * iwgtF(WT, 2 * m + 1, ce1), mmul(MIM(v), iwgtM(WT, 2 * m + 1, PT_ROT1(pt))), &e1);
#endif
    long c0, c1;
    long d0 = bal(r0 * mulc, PT_W0(pt), &c0);
    long d1 = bal(r1 * mulc + c0, PT_W1(pt), &c1);
    *dig = I2((int)d0, (int)d1);
    // split the carry: low part (one element's worth) for m+1, the rest for m+2
    const uint e = PT_E(pt);
    const long q2 = (c1 + (1L << (e - 1))) >> e;
    cy[0] = c1 - (q2 << e);
    cy[1] = q2;
    return FMAXF(e0, e1);
}

// 【中文】invW：每行一个 work-group：第一级直接从 A 读进来并去掉扭转因子，最后一级 unweigh
// （四舍五入、拆成数字和进位）后直接写回 D 和 CY；整个 work-group 的最大误差用原子操作合并到全局 maxerr。
// invW: one work-group per line: the first pass reads A and undoes the four-step twiddle, the last rounds the
// values into digits and carries and writes them to D and CY.
#define RDW_FIRST(idx, u, r) UNTWIST(A[h * W + (idx)], h * (idx))
#define WRW_LAST(idx, u, r, v)                                                      \
    {                                                                               \
        const uint pos_ = h * W + (idx);                                            \
        int2 dig_;                                                                  \
        long cy_[2];                                                                \
        emax = FMAXF(emax, unweigh(IWT, PT[pos_], h + H * (idx), (v), mulc, &dig_, cy_)); \
        D[pos_] = MKD(dig_.x, dig_.y);                                              \
        CY[pos_] = packCY(cy_[0], cy_[1]);                                          \
    }
KERNEL invW(GLOBAL const C* A, GLOBAL DT* D, GLOBAL CS* CY, GLOBAL const df* IWT, GLOBAL const C* twW,
            GLOBAL const C* twN1, GLOBAL const C* twN2, const int mulc, GLOBAL uint* maxerr, GLOBAL const uint* PT) {
    LDS C s1[W];
    LDS uint lerr;
    const uint h = group_id(), t = local_id();
    if (t == 0) lerr = 0;
    float emax = 0;
    BARRIER();
    FFTW_PASSES(twW, -1)
    atom_max(&lerr, (uint)(emax * 4294967295.0f));
    BARRIER();
    if (t == 0) atom_max(maxerr, lerr);
}
#undef RDW_FIRST
#undef WRW_LAST

// 【中文】carryFused：把一次平方的 invW 和下一次平方的 fwdW 合成一个 kernel。
// 难点是进位：第 h 行的元素需要第 h-1、h-2 行的进位，而这些行由别的 work-group 同时在算。
// 做法：每个 work-group 算完自己那行的进位后写到 SH，并把 flags[h] 设为本次的编号 epoch（"我好了"）；
// 然后等 flags[h-1]、flags[h-2] 也变成 epoch，再读它们的进位，继续做正变换。
// 第 0、1 行需要最后两行的进位，所以第 0、1 组只发布进位就结束，另外多开两个 work-group（H、H+1）重新算这两行，等到进位后再做正变换。
// 如果驱动没有按顺序启动 work-group，等待可能永远等不到，所以最多等 SPIN_MAX 次，
// 超时就设 flags[H] 报告失败，主机会不用这个 kernel 重算这一段。
// ---- carryFused: invW of one squaring and fwdW of the next in one launch. The digits stay in registers; only the
// carries pass through memory (SH, 8 bytes per element), because element m takes them from elements m-1 and m-2,
// which are in lines h-1 and h-2. One work-group per line, H + 2 groups:
//   group g < H     line g: inverse FFT, round, publish the carries, raise flags[g] = epoch;
//   groups 0 and 1  stop there (their lines need the carries of the last lines);
//   groups 2..H-1   then wait for flags[g-1] and flags[g-2], add those carries, forward FFT, store;
//   groups H, H+1   lines 0 and 1 again: recompute the digits, wait for the last two lines (and for the group that
//                   published this line, so that it has read the line before it is overwritten), forward FFT, store.
// A group only waits for lines that never wait themselves, so with work-groups started in increasing order nothing
// can block. The wait is bounded all the same: after SPIN_MAX polls a group gives up and raises flags[H]; the host
// then redoes the work without this kernel.
#define SPIN_MAX (1u << 20)
DEVFN uint waitLine(volatile GLOBAL uint* flags, uint line, uint epoch) {
    for (uint s = 0; s < SPIN_MAX; ++s) {
        if ((int)(atom_or(&flags[line], 0u) - epoch) >= 0) return 1u;
        if ((s & 1023u) == 1023u && atom_or(&flags[H], 0u) != 0u) break;  // another group gave up already
    }
    atom_xchg(&flags[H], 1u);
    return 0u;
}
// 一个元素的加权值，进位来自 SH（carryFused 的后半段用）
// one weighted element of the chained squaring, with the carries of the elements before it read from SH
DEVFN C fusedElem(volatile GLOBAL const CS* SH, GLOBAL const df* WT, uint h, uint w, int2 dgv, uint pt) {
    const uint m = h + H * w;
    const uint m1 = m == 0 ? NC - 1 : m - 1;
    const uint m2 = m < 2 ? m + NC - 2 : m - 2;
    const long cin = cyLo(SH[(m1 % H) * W + m1 / H]) * (m == 0 ? CC : 1) +
                     cyHi(SH[(m2 % H) * W + m2 / H]) * (m < 2 ? CC : 1);
    long c0;
    long d0 = bal((long)dgv.x + cin, PT_W0(pt), &c0);
    long d1 = (long)dgv.y + c0;
    return weighed(WT, pt, m, d0, d1);
}

// 逆变换的最后一级把数字留在寄存器 dg 里，正变换的第一级再从寄存器里取：两者的下标集合完全相同
// （都是 i + r * W/R），所以主机把行方向的第一级和最后一级安排成同样的基 R。
// The last pass of the inverse transform leaves the digits in registers and the first pass of the forward one picks
// them up there: both run over the same indices i + r * W/R, which is why the host gives the first and the last
// line pass the same radix.
#define RDW_FIRST(idx, u, r) UNTWIST(A[h * W + (idx)], h * (idx))
#define WRW_LAST(idx, u, r, v)                                                                     \
    {                                                                                              \
        long cy_[2];                                                                               \
        ptv[u][r] = PT[h * W + (idx)];                                                             \
        emax = FMAXF(emax, unweigh(WT, ptv[u][r], h + H * (idx), (v), mulc, &dg[u][r], cy_));      \
        if (g < H) SH[h * W + (idx)] = packCY(cy_[0], cy_[1]);                                     \
    }
KERNEL carryFused(GLOBAL C* A, volatile GLOBAL CS* SH, GLOBAL const df* WT, GLOBAL const C* twW,
                  GLOBAL const C* twN1, GLOBAL const C* twN2, const int mulc, GLOBAL uint* maxerr,
                  GLOBAL const uint* PT, volatile GLOBAL uint* flags, const uint epoch) {
    LDS C s1[W];
    LDS uint lerr;
    LDS uint lok;
    const uint g = group_id(), t = local_id();
    const uint h = g < H ? g : g - H;
    int2 dg[NXW][8];
    uint ptv[NXW][8];
    float emax = 0;
    if (t == 0) lerr = 0;
    BARRIER();
    FFTW_PASSES(twW, -1)
    if (g < H) {
        atom_max(&lerr, (uint)(emax * 4294967295.0f));
        GFENCE();
        BARRIER();
        if (t == 0) {
            atom_max(maxerr, lerr);
            atom_xchg(&flags[h], epoch);
        }
    }
    if (g < 2u) return;
    if (t == 0) {
        uint ok = waitLine(flags, (h + H - 1) % H, epoch);
        if (ok) ok = waitLine(flags, (h + H - 2) % H, epoch);
        if (ok && g >= H) ok = waitLine(flags, h, epoch);
        lok = ok;
    }
    BARRIER();
    GFENCE();
    if (!lok) return;
#undef RDW_FIRST
#undef WRW_LAST
#define RDW_FIRST(idx, u, r) fusedElem(SH, WT, h, (idx), dg[u][r], ptv[u][r])
#define WRW_LAST(idx, u, r, v) A[h * W + (idx)] = TWIST((v), h * (idx));
    FFTW_PASSES(twW, 1)
}
#undef RDW_FIRST
#undef WRW_LAST
