#pragma once
// CLP-KV codec interface (aarch64 NEON). The cache types and layout are in s1-types.inc, s1-layout.inc, s1-bytes.inc.
#if !defined(__aarch64__)
#error "the CLP-KV kernels are aarch64 NEON code"
#endif
#include "s1-types.inc"
#include <arm_neon.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace pi_s1 {
using kv::Side;
using kv::Plan;
constexpr int width = 64;
inline float fp32(uint16_t h) {
    __fp16 v; std::memcpy(&v, &h, 2); return float(v);
}
inline uint16_t fp16(float v) {
    const __fp16 h = static_cast<__fp16>(v); uint16_t r; std::memcpy(&r, &h, 2); return r;
}
inline int div_up(int a, int b) { return (a+b-1)/b; }
inline void require(bool valid, const char *why) { if (!valid) throw std::runtime_error(why); }
Side allocate_side(int heads, int frames, bool value, const Plan &p);
// Input is the stock projection, token-major with an explicit row stride.
void encode_head(Side &s, int h, const float *src, size_t stride);
void read_head(const Side &k, const Side &v, int h, const float *query, float scale, bool lut, float *out,
               float *capture_scores=nullptr,int64_t *key_ns=nullptr);
void graph_head(const kv::Cache &cache,int h,const float *query,float scale,bool lut,float *out,int64_t &key_ns);
}
