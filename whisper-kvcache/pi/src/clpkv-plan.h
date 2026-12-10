#pragma once

// CLP-KV plan sidecar (.kvp): the per-layer, per-head cache parameters for one model file.
// The runner reads CLPKV_PLAN (file) and CLPKV_PLAN_SHA256 (its expected SHA-256) after the model's hparams.
// File layout, little endian: the 8-byte magic "WRQKVP01", u16 layers, u16 heads; then per decoder layer, K side then
// V side: u8 bits, f16 kappa, and per head f16 a (prediction coefficient), f16 c (error-feedback gain); nothing after.
// A side is either compressed (bits 1-4, |a| < 1, 0 <= c <= 1, kappa > 0) or uncompressed FP16 (bits 16, kappa 1, a 0,
// c 0). The ARM reader supports bits 2, 3, 4 and 16, with one width for all heads of a side.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace clpkv_plan {

constexpr char magic[8] = {'W', 'R', 'Q', 'K', 'V', 'P', '0', '1'};

// SHA-256 (FIPS 180-4), kept here so this header stands alone.
struct sha256 {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t * p) {
        static constexpr uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 | p[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], x = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = x + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            x = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += x;
    }
    std::string digest(const std::vector<uint8_t> & data) {
        std::vector<uint8_t> m(data);
        const uint64_t bits = uint64_t(data.size()) * 8;
        m.push_back(0x80);
        while (m.size() % 64 != 56) m.push_back(0);
        for (int i = 7; i >= 0; --i) m.push_back(uint8_t(bits >> (8 * i)));
        for (size_t i = 0; i < m.size(); i += 64) block(m.data() + i);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
        return std::string(out, 64);
    }
};

struct sidecar {
    std::vector<clpkv_schema::kv_layer_plan> layers;
    std::string sha256;
    size_t bytes = 0;
};

inline sidecar load(const char * path, const char * want, int layers, int heads) {
    if (!path || !*path || !want || !*want) {
        throw std::runtime_error("a K/V plan sidecar needs CLPKV_PLAN and CLPKV_PLAN_SHA256");
    }
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read the K/V plan sidecar");
    const std::vector<uint8_t> raw{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    sidecar result;
    result.bytes = raw.size();
    result.sha256 = sha256{}.digest(raw);
    if (result.sha256 != want) throw std::runtime_error("K/V plan sidecar SHA-256 differs from CLPKV_PLAN_SHA256");
    size_t at = 0;
    const auto take = [&](size_t n) {
        if (at + n > raw.size()) throw std::runtime_error("truncated K/V plan sidecar");
        const auto * p = raw.data() + at;
        at += n;
        return p;
    };
    const auto u16 = [&]() { const auto * p = take(2); return uint16_t(p[0] | (uint16_t(p[1]) << 8)); };
    if (!std::equal(magic, magic + sizeof(magic), reinterpret_cast<const char *>(take(sizeof(magic))))) {
        throw std::runtime_error("not a K/V plan sidecar (magic)");
    }
    const int file_layers = u16(), file_heads = u16();
    if (file_layers != layers || file_heads != heads) {
        throw std::runtime_error("K/V plan sidecar shape differs from the model");
    }
    result.layers.resize(layers);
    for (auto & layer : result.layers) {
        for (auto * side : {&layer.k, &layer.v}) {
            const int bits = *take(1);
            const float kappa = ggml_fp16_to_fp32(u16());
            side->resize(heads);
            for (auto & head : *side) {
                head.bits = bits;
                head.kappa = kappa;
                head.a = ggml_fp16_to_fp32(u16());
                head.c = ggml_fp16_to_fp32(u16());
                if (!head.valid(true) && !(bits == 16 && kappa == 1.0f && head.a == 0.0f && head.c == 0.0f)) {
                    throw std::runtime_error("invalid K/V plan sidecar head parameters");
                }
                head.reader = bits == 1 ? clpkv_schema::x_reader::scalar : clpkv_schema::x_reader::packed;
            }
        }
    }
    if (at != raw.size()) throw std::runtime_error("surplus K/V plan sidecar bytes");
    return result;
}

} // namespace clpkv_plan
