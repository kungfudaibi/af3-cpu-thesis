// SPDX-License-Identifier: Apache-2.0
//
// BW1101 / gfx938 device replay of the gfx936-inspired width hypothesis.
//
// Scope, deliberately narrow: this models the OUTPUT store of the deployed
// fused-add RMSNorm (aiter module_rmsnorm.so, FusedAddEnumE1, tile 1x4096) and
// nothing else.
//
// tools/store_guard.py checks four adjacent 8 B store pairs in that kernel. Only
// the two that write p_y pass every condition:
//
//   buffer_store_dwordx2 v[0:1], v9, s[16:19], 0 offen
//   buffer_store_dwordx2 v[2:3], v9, s[16:19], 8 offen      <- same v9, data v[0:3]
//   buffer_store_dwordx2 v[4:5], v0, s[16:19], 0 offen
//   buffer_store_dwordx2 v[6:7], v0, s[16:19], 8 offen      <- same v0, data v[4:7]
//
// The two pairs that write p_y_residual fail: their data registers are not
// consecutive (v[13:14] then v[31:32]) and 57 instructions separate them, so a
// merge there would need an epilogue restructure and is NOT claimed here.
//
//   BASELINE  two 8 B stores at +0 and +8   (what the shipped kernel emits)
//   CANDIDATE one 16 B store at +0          (same bytes, same address)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void chk(hipError_t e, const char* w = "call") {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP %s: %s\n", w, hipGetErrorString(e));
    std::exit(2);
  }
}

static constexpr int kBlock = 256;
static constexpr int kWave = 64;
static constexpr int kWaves = kBlock / kWave;
static constexpr int kVec = 8;    // halves per thread per pass = 16 B
static constexpr int kPasses = 2; // 256*8*2 = 4096 = one hidden row per block

__device__ __forceinline__ float wave_reduce(float v) {
#pragma unroll
  for (int off = kWave / 2; off > 0; off >>= 1) v += __shfl_down(v, off, kWave);
  return v;
}

__device__ __attribute__((noinline)) float block_sum(float v, float* smem) {
  const int lane = threadIdx.x & (kWave - 1);
  const int w = threadIdx.x / kWave;
  v = wave_reduce(v);
  if (lane == 0) smem[w] = v;
  __syncthreads();
  float total = (threadIdx.x < kWaves) ? smem[threadIdx.x] : 0.0f;
  if (threadIdx.x < kWave) total = wave_reduce(total);
  if (threadIdx.x == 0) smem[0] = total;
  __syncthreads();
  return smem[0];
}

// Baseline uses the same base pointer for offsets 0 and 8.
// The asm form cannot take a vector register as an input on this compiler
// ("Don't know how to handle indirect register inputs yet for constraint 'v'"),
// so the 128-bit store uses a typed store; the emitted opcode is still
// global_store_dwordx4, which is what the width comparison reads.
__device__ __forceinline__ void st64_at(void* p, uint2 v, int off) {
  if (off == 0)
    asm volatile("global_store_dwordx2 %0, %1, off offset:0" ::"v"(p), "v"(v) : "memory");
  else
    asm volatile("global_store_dwordx2 %0, %1, off offset:8" ::"v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ void st128(void* p, uint4 v) {
  *reinterpret_cast<uint4*>(p) = v;
}

template <bool MERGE>
__global__ __launch_bounds__(kBlock) void rmsnorm_store(
    const __half* __restrict__ x, const __half* __restrict__ residual,
    const __half* __restrict__ weight, __half* __restrict__ out, int hidden,
    float eps) {
  __shared__ float smem[kWaves];
  const long long base = static_cast<long long>(blockIdx.x) * hidden;
  float r[kPasses][kVec];
  float ss = 0.0f;
  // pass p covers columns [p*2048 + 8*t, +8): together one full 4096 row
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int col = p * (kBlock * kVec) + threadIdx.x * kVec;
    const __half2* px = reinterpret_cast<const __half2*>(x + base + col);
    const __half2* pr = reinterpret_cast<const __half2*>(residual + base + col);
#pragma unroll
    for (int k = 0; k < kVec / 2; ++k) {
      const float2 a = __half22float2(px[k]);
      const float2 b = __half22float2(pr[k]);
      r[p][2 * k] = a.x + b.x;
      r[p][2 * k + 1] = a.y + b.y;
    }
#pragma unroll
    for (int k = 0; k < kVec; ++k) ss = fmaf(r[p][k], r[p][k], ss);
  }
  const float total = block_sum(ss, smem);
  const float rstd = rsqrtf(total / static_cast<float>(hidden) + eps);

#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int col = p * (kBlock * kVec) + threadIdx.x * kVec;
    const __half2* pw = reinterpret_cast<const __half2*>(weight + col);
    __half2* po = reinterpret_cast<__half2*>(out + base + col);
    uint32_t w[kVec / 2];
#pragma unroll
    for (int k = 0; k < kVec / 2; ++k) {
      const float2 g = __half22float2(pw[k]);
      const __half2 o = __floats2half2_rn(r[p][2 * k] * rstd * g.x,
                                          r[p][2 * k + 1] * rstd * g.y);
      std::memcpy(&w[k], &o, 4);
    }
    if (MERGE) {
      uint4 v;
      uint32_t* q = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int k = 0; k < 4; ++k) q[k] = w[k];
      st128(po, v);
    } else {
      uint2 lo, hi;
      uint32_t* ql = reinterpret_cast<uint32_t*>(&lo);
      uint32_t* qh = reinterpret_cast<uint32_t*>(&hi);
      ql[0] = w[0]; ql[1] = w[1];
      qh[0] = w[2]; qh[1] = w[3];
      st64_at(po, lo, 0);
      st64_at(po, hi, 8);
    }
  }
}

// ------------------------------- host ---------------------------------------
static float wave_reduce_host(float* v) {
  for (int off = kWave / 2; off > 0; off >>= 1)
    for (int l = 0; l < kWave; ++l) {
      const int src = l + off;
      v[l] += (src < kWave) ? v[src] : 0.0f;
    }
  return v[0];
}

static void reference(const std::vector<__half>& x, const std::vector<__half>& res,
                      const std::vector<__half>& w, int hidden, float eps,
                      std::vector<__half>& out) {
  out.assign(hidden, __float2half_rn(0.f));
  double ss = 0.0;
  for (int j = 0; j < hidden; ++j) {
    const double v = static_cast<double>(__half2float(x[j])) +
                     static_cast<double>(__half2float(res[j]));
    ss += v * v;
  }
  const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(hidden) + eps);
  for (int j = 0; j < hidden; ++j)
    out[j] = __float2half_rn(static_cast<float>(
        static_cast<double>(__half2float(x[j]) + __half2float(res[j])) * rstd *
        static_cast<double>(__half2float(w[j]))));
}

static void emulate(const std::vector<__half>& x, const std::vector<__half>& res,
                    const std::vector<__half>& w, int hidden, float eps,
                    std::vector<__half>& out) {
  out.assign(hidden, __float2half_rn(0.f));
  std::vector<float> added(hidden, 0.0f);
  float warp[kWaves];
  for (int widx = 0; widx < kWaves; ++widx) {
    float lanes[kWave];
    for (int lane = 0; lane < kWave; ++lane) {
      const int t = widx * kWave + lane;
      float ss = 0.0f;
      for (int p = 0; p < kPasses; ++p) {
        for (int k = 0; k < kVec; ++k) {
          const int j = p * (kBlock * kVec) + t * kVec + k;
          const float v = __half2float(x[j]) + __half2float(res[j]);
          added[j] = v;
          ss = fmaf(v, v, ss);
        }
      }
      lanes[lane] = ss;
    }
    warp[widx] = wave_reduce_host(lanes);
  }
  float wl[kWave];
  for (int l = 0; l < kWave; ++l) wl[l] = (l < kWaves) ? warp[l] : 0.0f;
  const float total = wave_reduce_host(wl);
  const float rstd = std::sqrt(1.0f / (total / static_cast<float>(hidden) + eps));
  for (int j = 0; j < hidden; ++j)
    out[j] = __float2half_rn(added[j] * rstd * __half2float(w[j]));
}

static long long bad(const std::vector<__half>& a, const std::vector<__half>& b,
                     double atol, double rtol, double* worst) {
  long long n = 0;
  *worst = 0.0;
  for (size_t i = 0; i < b.size(); ++i) {
    const double d = std::fabs(__half2float(a[i]) - __half2float(b[i]));
    *worst = std::max(*worst, d);
    if (!std::isfinite(d) || d > atol + rtol * std::fabs(__half2float(b[i]))) ++n;
  }
  return n;
}

static int g_merge = 1;
static float time_kernel(const __half* x, const __half* r, const __half* w,
                         __half* o, int hidden, float eps, int blocks, int reps) {
  hipEvent_t s, e;
  chk(hipEventCreate(&s));
  chk(hipEventCreate(&e));
  chk(hipEventRecord(s));
  for (int i = 0; i < reps; ++i) {
    if (g_merge) rmsnorm_store<true><<<blocks, kBlock>>>(x, r, w, o, hidden, eps);
    else rmsnorm_store<false><<<blocks, kBlock>>>(x, r, w, o, hidden, eps);
  }
  chk(hipEventRecord(e));
  chk(hipEventSynchronize(e));
  float ms = 0.0f;
  chk(hipEventElapsedTime(&ms, s, e));
  chk(hipEventDestroy(s));
  chk(hipEventDestroy(e));
  return ms * 1000.0f / static_cast<float>(reps);
}

int main(int argc, char** argv) {
  int hidden = 4096, pairs = 15, reps = 100, warmup = 10, seeds = 4;
  float eps = 1e-6f;
  bool cpu_check = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--hidden")) hidden = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--pairs")) pairs = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--warmup")) warmup = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--seeds")) seeds = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--cpu-check")) cpu_check = true;
    else { std::fprintf(stderr, "bad arg %s\n", argv[i]); return 2; }
  }
  if (hidden != kBlock * kVec * kPasses) { std::fprintf(stderr, "bad hidden\n"); return 2; }
  const int blocks = hidden / (kBlock * kVec * kPasses);

  std::vector<__half> hx(hidden), hr(hidden), hw(hidden);
  std::mt19937 rng(20261119u);
  std::uniform_real_distribution<float> d(-3.0f, 3.0f);
  auto refill = [&](unsigned seed) {
    rng.seed(seed);
    for (auto& v : hx) v = __float2half_rn(d(rng));
    for (auto& v : hr) v = __float2half_rn(d(rng));
    for (auto& v : hw) v = __float2half_rn(0.5f + 0.5f * (d(rng) + 3.0f) / 6.0f);
  };

  if (cpu_check) {
    const double atol = 1e-2, rtol = 2e-3;
    std::printf("{\"mode\":\"cpu_emulation\",\"hidden\":%d,\"dtype\":\"float16\","
                "\"geometry\":{\"threads\":%d,\"waves\":%d,\"halves_per_thread\":%d,"
                "\"passes\":%d,"
                "\"bytes_per_thread\":%d,\"blocks_per_row\":%d,\"store_alignment\":16},"
                "\"atol\":%.6g,\"rtol\":%.6g,\"seeds\":[",
                hidden, kBlock, kWaves, kVec, kPasses, kVec * 2, blocks, atol, rtol);
    bool ok = true;
    double wo = 0.0;
    for (int s = 0; s < seeds; ++s) {
      const unsigned seed = 20261119u + 7919u * static_cast<unsigned>(s);
      refill(seed);
      std::vector<__half> ref, emu;
      reference(hx, hr, hw, hidden, eps, ref);
      emulate(hx, hr, hw, hidden, eps, emu);
      double d1;
      const long long b1 = bad(emu, ref, atol, rtol, &d1);
      wo = std::max(wo, d1);
      ok = ok && b1 == 0;
      std::printf("%s{\"seed\":%u,\"out_bad\":%lld}", s ? "," : "", seed, b1);
    }
    std::printf("],\"worst_max_abs\":%.9g,\"passed\":%s}\n", wo, ok ? "true" : "false");
    return ok ? 0 : 1;
  }

  int ndev = -1;
  const hipError_t ce = hipGetDeviceCount(&ndev);
  if (ce != hipSuccess || ndev != 1) {
    std::printf("{\"mode\":\"blocked\",\"hipGetDeviceCount\":\"%s\",\"count\":%d,"
                "\"pairs\":[],\"note\":\"no usable HIP device; nothing allocated, "
                "no timing attempted\"}\n", hipGetErrorString(ce), ndev);
    return 3;
  }
  chk(hipSetDevice(0));
  const size_t bytes = static_cast<size_t>(hidden) * sizeof(__half);
  __half *dx, *dr, *dw, *dp, *dq;
  chk(hipMalloc(&dx, bytes)); chk(hipMalloc(&dr, bytes)); chk(hipMalloc(&dw, bytes));
  chk(hipMalloc(&dp, bytes)); chk(hipMalloc(&dq, bytes));
  const uintptr_t bits = reinterpret_cast<uintptr_t>(dx) | reinterpret_cast<uintptr_t>(dr) |
                         reinterpret_cast<uintptr_t>(dw) | reinterpret_cast<uintptr_t>(dp) |
                         reinterpret_cast<uintptr_t>(dq);
  const bool align = (bits & 15u) == 0;
  if (!align) return 4;
  hipDeviceProp_t props;
  chk(hipGetDeviceProperties(&props,0));
  char pci[40];
  chk(hipDeviceGetPCIBusId(pci,sizeof(pci),0));
  if (std::strncmp(props.gcnArchName,"gfx938",6) || std::strcmp(pci,"0000:05:00.0")) {
    std::fprintf(stderr,"Unexpected device %s %s\n",props.gcnArchName,pci);
    return 3;
  }
  long long mismatches[2] = {}, different_bits = 0;
  double maximum[2] = {};
  for (int seed = 0; seed < seeds; ++seed) {
    refill(20261119u + 7919u * seed);
    chk(hipMemcpy(dx, hx.data(), bytes, hipMemcpyHostToDevice));
    chk(hipMemcpy(dr, hr.data(), bytes, hipMemcpyHostToDevice));
    chk(hipMemcpy(dw, hw.data(), bytes, hipMemcpyHostToDevice));
    std::vector<__half> ref, baseline(hidden), candidate(hidden);
    reference(hx, hr, hw, hidden, eps, ref);
    chk(hipMemset(dp,0xff,bytes));
    chk(hipMemset(dq,0xff,bytes));
    rmsnorm_store<false><<<blocks,kBlock>>>(dx,dr,dw,dp,hidden,eps);
    chk(hipGetLastError());
    rmsnorm_store<true><<<blocks,kBlock>>>(dx,dr,dw,dq,hidden,eps);
    chk(hipGetLastError());
    chk(hipDeviceSynchronize());
    chk(hipMemcpy(baseline.data(),dp,bytes,hipMemcpyDeviceToHost));
    chk(hipMemcpy(candidate.data(),dq,bytes,hipMemcpyDeviceToHost));
    for(int k=0;k<2;++k) {
      double worst;
      mismatches[k] += bad(k ? candidate : baseline, ref, 1e-2, 2e-3, &worst);
      maximum[k]=std::max(maximum[k],worst);
    }
    for(int j=0;j<hidden;++j)
      different_bits += std::memcmp(&baseline[j],&candidate[j],sizeof(__half)) != 0;
  }
  const bool passed = !mismatches[0] && !mismatches[1] && !different_bits;
  std::printf("{\"device_count\":%d,\"arch\":\"%s\",\"pci\":\"%s\",", ndev, props.gcnArchName,pci);
  std::printf("\"correctness\":{\"seeds\":%d,\"elements_per_seed\":%d,"
              "\"baseline_bad\":%lld,\"candidate_bad\":%lld,\"bit_differences\":%lld,"
              "\"baseline_max_abs\":%.8g,\"candidate_max_abs\":%.8g,\"passed\":%s},",
              seeds,hidden,mismatches[0],mismatches[1],different_bits,maximum[0],maximum[1],passed?"true":"false");
  if (!passed) {std::printf("\"pairs\":[]}\n");return 1;}
  for (int i = 0; i < warmup; ++i) {
    rmsnorm_store<false><<<blocks, kBlock>>>(dx, dr, dw, dp, hidden, eps);
    rmsnorm_store<true><<<blocks, kBlock>>>(dx, dr, dw, dq, hidden, eps);
  }
  chk(hipDeviceSynchronize());
  std::printf("\"timing\":{\"warmup\":%d,\"reps\":%d,\"interleaved\":true,"
              "\"synchronized\":true},\"pairs\":[\n", warmup, reps);
  for (int p = 0; p < pairs; ++p) {
    g_merge = (p & 1) ? 1 : 0;
    const float first = time_kernel(dx, dr, dw, dp, hidden, eps, blocks, reps);
    g_merge = (p & 1) ? 0 : 1;
    const float second = time_kernel(dx, dr, dw, dq, hidden, eps, blocks, reps);
    const float tb = (p & 1) ? second : first;
    const float tc = (p & 1) ? first : second;
    std::printf("{\"baseline_us\":%.6f,\"candidate_us\":%.6f}%s\n", tb, tc,
                p + 1 == pairs ? "" : ",");
  }
  std::printf("]}\n");
  return 0;
}
