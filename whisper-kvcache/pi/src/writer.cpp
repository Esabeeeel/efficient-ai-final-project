#include "codec.h"
#include <limits>
namespace pi_s1 {
using kv::block;
using kv::Group;
// Use the original layout and allocation routines on the same Side/Group types.
inline float single(uint16_t v) {return fp32(v);}
inline uint16_t half(float v) {return fp16(v);}
#include "s1-layout.inc"

Side allocate_side(int heads, int frames, bool value, const Plan &p) {
    require(heads>0 && frames>0 && frames<=1500 && p.a.size()==size_t(heads) && p.c.size()==p.a.size()
            && p.bits.size()==size_t(heads*width), "invalid head plan shape");
    const int bits=p.bits.front();
    require((bits==2 || bits==3 || bits==4 || bits==16) &&
            std::all_of(p.bits.begin(),p.bits.end(),[&](int b){return b==bits;}),"unsupported S1 width");
    if (bits==16) {
        Side s; s.heads=heads; s.frames=frames; s.value=value; s.widths=p.bits;
        s.group_start.assign(heads+1,0); s.payload.resize(size_t(heads)*frames*width*2);
        return s;
    }
    return allocate(std::vector<float>(heads*width,0),std::vector<float>(heads*width,1),
                    heads,frames,value,p,false);
}

static inline uint16_t pack_plane(uint8x16_t codes, uint8_t bit) {
    static constexpr uint8_t masks[16]={1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    const auto selected=vandq_u8(vtstq_u8(codes,vdupq_n_u8(bit)),vld1q_u8(masks));
    return uint16_t(vaddv_u8(vget_low_u8(selected))) | uint16_t(vaddv_u8(vget_high_u8(selected)))<<8;
}

static inline void add64(float64x2_t *dst, float32x4_t x) {
    dst[0]=vaddq_f64(dst[0],vcvt_f64_f32(vget_low_f32(x)));
    dst[1]=vaddq_f64(dst[1],vcvt_high_f64_f32(x));
}

void encode_head(Side &s,int h,const float *src,size_t stride) {
    const int n=s.frames;
    if (s.f16()) {
        for (int t=0;t<n;++t) {
            auto *dst=reinterpret_cast<uint16_t*>(s.payload.data())+(size_t(h)*n+t)*width;
            for (int c=0;c<width;c+=4)
                vst1_u16(dst+c,vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src+t*stride+c))));
        }
        return;
    }
    const int bits=s.widths[h*width];
    const float a=fp32(s.coeff[2*h]),cf=fp32(s.coeff[2*h+1]),kappa=fp32(s.coeff.back());
    // One head of transient projection data, discarded before returning to the graph.
    std::vector<float> x(size_t(n)*width);
    float64x2_t sum[32]{},rs[32]{},ss[32]{};
    float32x4_t mu[16],prev[16]{};
    for (int t=0;t<n;++t) for (int i=0;i<16;++i) {
        const auto raw=vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(src+t*stride+4*i)));
        vst1q_f32(x.data()+t*width+4*i,raw);
        add64(sum+2*i,raw);
    }
    for (int i=0;i<16;++i)
        mu[i]=vcombine_f32(vcvt_f32_f64(vdivq_f64(sum[2*i],vdupq_n_f64(n))),
                          vcvt_f32_f64(vdivq_f64(sum[2*i+1],vdupq_n_f64(n))));
    for (int t=0;t<n;++t) for (int i=0;i<16;++i) {
        auto *v=x.data()+t*width+4*i;
        const auto z=vsubq_f32(vld1q_f32(v),mu[i]);
        vst1q_f32(v,z);
        const auto r=vsubq_f32(z,vmulq_n_f32(prev[i],a)); // non-fused, as in the x86 reference statistics
        prev[i]=z;
        const float64x2_t r64[]={vcvt_f64_f32(vget_low_f32(r)),vcvt_high_f64_f32(r)};
        for (int j=0;j<2;++j) {
            rs[2*i+j]=vaddq_f64(rs[2*i+j],r64[j]);
            ss[2*i+j]=vaddq_f64(ss[2*i+j],vmulq_f64(r64[j],r64[j]));
        }
    }
    for (int j=0;j<4;++j) {
        auto &g=s.groups[s.group_start[h]+j];
        for (int i=0;i<16;++i) {
            const int c=j*16+i;
            double r[2],sq[2]; float means[4];
            vst1q_f64(r,rs[c/2]); vst1q_f64(sq,ss[c/2]); vst1q_f32(means,mu[c/4]);
            const double avg=r[c%2]/n, var=std::max(0.,sq[c%2]/n-avg*avg);
            const float stddev=std::max(float(std::sqrt(var)),1e-12f);
            s.steps[h*width+c]=std::max<uint16_t>(1,fp16(2*kappa*stddev/float(1<<bits)));
            g.delta[i]=fp32(s.steps[h*width+c]);
            if (s.value) {s.means[h*width+c]=fp16(means[c%4]);g.mean[i]=fp32(s.means[h*width+c]);}
        }
        float32x4_t state[4]{},error[4]{},d[4],inv[4],half_d[4],limit[4];
        for (int i=0;i<4;++i) {
            d[i]=vld1q_f32(g.delta.data()+4*i);
            inv[i]=vdivq_f32(vdupq_n_f32(1),d[i]); half_d[i]=vmulq_n_f32(d[i],.5f);
            limit[i]=vmulq_n_f32(d[i],float(1<<(bits-1))-.5f);
        }
        float32x4_t peak{};
        for (int t=0;t<n;++t) {
            uint16x4_t q[4];
            for (int i=0;i<4;++i) {
                const auto u=vfmaq_n_f32(vfmsq_n_f32(vld1q_f32(x.data()+t*width+16*j+4*i),state[i],a),error[i],cf);
                const auto innovation=vminq_f32(limit[i],vmaxq_f32(vnegq_f32(limit[i]),
                            vfmaq_f32(half_d[i],vrndmq_f32(vmulq_f32(u,inv[i])),d[i])));
                error[i]=vminq_f32(d[i],vmaxq_f32(vnegq_f32(d[i]),vsubq_f32(u,innovation)));
                const auto m=vcvtnq_s32_f32(vmulq_f32(vsubq_f32(innovation,half_d[i]),inv[i]));
                q[i]=vmovn_u32(vreinterpretq_u32_s32(vaddq_s32(m,vdupq_n_s32(1<<(bits-1)))));
                state[i]=vfmaq_n_f32(innovation,state[i],a);
                peak=vmaxq_f32(peak,vabsq_f32(vaddq_f32(state[i],vld1q_f32(g.mean.data()+4*i))));
            }
            const auto codes=vcombine_u8(vmovn_u16(vcombine_u16(q[0],q[1])),vmovn_u16(vcombine_u16(q[2],q[3])));
            auto *dst=s.payload.data()+s.head_offset[h]+size_t(t)*s.frame_bytes[h]+g.offset;
            for(int b=0;b<bits;++b){const uint16_t word=pack_plane(codes,1<<b);std::memcpy(dst+2*b,&word,2);}
        }
        require(std::isfinite(fp32(fp16(vmaxvq_f32(peak)))),"S1 writer reconstruction overflow");
    }
}
} // namespace pi_s1
namespace kv {
using pi_s1::div_up;
#include "s1-bytes.inc"
}
