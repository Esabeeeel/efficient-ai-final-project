#include "codec.h"
#include <numeric>
#include <chrono>
namespace pi_s1 {
static inline float reduce16(const float32x4_t *v) {
    const auto u=vaddq_f32(vaddq_f32(v[0],v[2]),vaddq_f32(v[1],v[3]));
    return vaddv_f32(vadd_f32(vget_high_f32(u),vget_low_f32(u)));
}
static inline uint16_t plane_word(const uint8_t *p) {
    uint16_t w; std::memcpy(&w,p,2); return w;
}
template<int Bits>
static inline uint8x16_t unpack(const uint8_t *p) {
    static constexpr uint8_t masks[16]={1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    uint8x16_t codes{};
    for(int b=0;b<Bits;++b) {
        const auto v=vcombine_u8(vdup_n_u8(p[2*b]),vdup_n_u8(p[2*b+1]));
        codes=vorrq_u8(codes,vandq_u8(vtstq_u8(v,vld1q_u8(masks)),vdupq_n_u8(1<<b)));
    }
    return codes;
}
template<int Bits>
static inline void centered(const uint8_t *p,float32x4_t *v) {
    const int8x16_t q=vreinterpretq_s8_u8(vsubq_u8(unpack<Bits>(p),vdupq_n_u8(1<<(Bits-1))));
    const int16x8_t lo=vmovl_s8(vget_low_s8(q)),hi=vmovl_high_s8(q);
    const int32x4_t wide[]={vmovl_s16(vget_low_s16(lo)),vmovl_high_s16(lo),vmovl_s16(vget_low_s16(hi)),vmovl_high_s16(hi)};
    for(int i=0;i<4;++i)v[i]=vaddq_f32(vcvtq_f32_s32(wide[i]),vdupq_n_f32(.5f));
}
template<int Bits>
static void mac_scores(const Side &k,int h,const float *q,float scale,float *score) {
    float32x4_t qd[4][4];
    for(int g=0;g<4;++g)for(int j=0;j<4;++j)qd[g][j]=vmulq_f32(vld1q_f32(q+16*g+4*j),
                                                        vld1q_f32(k.groups[k.group_start[h]+g].delta.data()+4*j));
    const float a=fp32(k.coeff[2*h]);float prev=0;
    const auto *ptr=k.payload.data()+k.head_offset[h];
    for(int t=0;t<k.frames;++t,ptr+=8*Bits){
        float32x4_t sum[4]{};
        for(int g=0;g<4;++g){
            float32x4_t v[4];centered<Bits>(ptr+2*Bits*g,v);
            for(int j=0;j<4;++j)sum[j]=vfmaq_f32(sum[j],v[j],qd[g][j]);
        }
        prev=std::fma(a,prev,reduce16(sum));score[t]=prev*scale;
    }
}

// A table spans 64 bytes (sixteen FP32 values). TBL4 selects all four
// bytes of each requested value for four independent frames at once.
template<int Bits>
static void lut_scores(const Side &k,int h,const float *q,float scale,float *score) {
    uint8x16x4_t tables[4][4];
    float total=0;
    for(int g=0;g<4;++g)for(int j=0;j<4;++j){
        const auto d=vmulq_f32(vld1q_f32(q+16*g+4*j),vld1q_f32(k.groups[k.group_start[h]+g].delta.data()+4*j));
        float w[4],s[16]={};vst1q_f32(w,d);
        for(int lane=0;lane<4;++lane)
            for(int m=0;m<(1<<lane);++m)s[m+(1<<lane)]=s[m]+w[lane];
        tables[g][j]=vld1q_u8_x4(reinterpret_cast<const uint8_t*>(s));
        total+=s[15];
    }
    const auto correction=vdupq_n_f32((.5f-float(1<<(Bits-1)))*total);
    const float a=fp32(k.coeff[2*h]);float prev=0;
    constexpr int stride=8*Bits;
    for(int t=0;t<k.frames;t+=4){
        const int valid=std::min(4,k.frames-t);
        const auto *base=k.payload.data()+k.head_offset[h]+t*stride;
        float32x4_t sum{};
        for(int b=Bits-1;b>=0;--b){
            float32x4_t linear{};
            for(int g=0;g<4;++g){
                const auto *src=base+2*(g*Bits+b);
                uint32_t planes[4];
                for(int s=0;s<4;++s)planes[s]=plane_word(src+stride*(valid==4?s:std::min(s,valid-1)));
                auto fields=vld1q_u32(planes);
                for(int j=0;j<4;++j){
                    const auto nib=vandq_u32(fields,vdupq_n_u32(15));
                    const auto idx=vaddq_u32(vmulq_n_u32(nib,0x04040404),vdupq_n_u32(0x03020100));
                    linear=vaddq_f32(linear,vreinterpretq_f32_u8(vqtbl4q_u8(tables[g][j],vreinterpretq_u8_u32(idx))));
                    fields=vshrq_n_u32(fields,4);
                }
            }
            sum=vaddq_f32(vaddq_f32(sum,sum),linear);
        }
        float v[4];vst1q_f32(v,vaddq_f32(sum,correction));
        for(int s=0;s<valid;++s){prev=std::fma(a,prev,v[s]);score[t+s]=prev*scale;}
    }
}

static inline float32x4_t exp_poly(float32x4_t x){
    const auto live=vcgeq_f32(x,vdupq_n_f32(-80));x=vmaxq_f32(x,vdupq_n_f32(-80));
    const auto i=vcvtnq_s32_f32(vmulq_n_f32(x,1.4426950408889634f));
    const auto n=vcvtq_f32_s32(i);
    const auto r=vfmsq_n_f32(vfmsq_n_f32(x,n,.693359375f),n,-.0002121944400546906f);
    auto v=vfmaq_n_f32(vdupq_n_f32(1.f/24),r,1.f/120);
    v=vfmaq_f32(vdupq_n_f32(1.f/6),v,r);v=vfmaq_f32(vdupq_n_f32(.5f),v,r);
    v=vfmaq_f32(vdupq_n_f32(1),v,r);v=vfmaq_f32(vdupq_n_f32(1),v,r);
    const auto e=vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(i,vdupq_n_s32(127)),23));
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vmulq_f32(v,e)),live));
}
static void softmax(float *p,int n){
    const float max=*std::max_element(p,p+n);
    const int pad=(n+15)/16*16;
    std::fill(p+n,p+pad,-INFINITY);
    float32x4_t sums[2][4]{};
    for(int i=0;i<pad;i+=4){
        const auto v=exp_poly(vsubq_f32(vld1q_f32(p+i),vdupq_n_f32(max)));
        auto &s=sums[(i/16)%2][(i/4)%4];s=vaddq_f32(s,v);vst1q_f32(p+i,v);
    }
    for(int j=0;j<4;++j)sums[0][j]=vaddq_f32(sums[0][j],sums[1][j]);
    const float inv=float(1./double(reduce16(sums[0])));
    for(int i=0;i<pad;i+=4)vst1q_f32(p+i,vmulq_n_f32(vld1q_f32(p+i),inv));
}
static inline float32x4_t load_half4(const uint16_t *p){
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}
static void half_scores(const Side &k,int h,const float *q,float scale,float *p){
    for(int t=0;t<k.frames;++t){
        const auto *w=k.half_words(h,t);float32x4_t sums[4]{};
        for(int g=0;g<4;++g)for(int j=0;j<4;++j){
            const int i=g*16+4*j;sums[j]=vfmaq_f32(sums[j],load_half4(w+i),vld1q_f32(q+i));
        }
        p[t]=reduce16(sums)*scale;
    }
}
template<int Bits>
static void code_values(const Side &v,int h,float *p,float *out){
    const float mass=std::accumulate(p,p+v.frames,0.f);
    const float a=fp32(v.coeff[2*h]);float next=0;
    for(int t=v.frames-1;t>=0;--t){next=std::fma(a,next,p[t]);p[t]=next;}
    for(int g=0;g<4;++g){
        const auto &group=v.groups[v.group_start[h]+g];
        const auto *w=v.payload.data()+v.head_offset[h]+2*Bits*g;
        float32x4_t sums[4]{};
        for(int t=0;t<v.frames;++t,w+=8*Bits){
            float32x4_t z[4];centered<Bits>(w,z);
            for(int j=0;j<4;++j)sums[j]=vfmaq_n_f32(sums[j],z[j],p[t]);
        }
        for(int j=0;j<4;++j)vst1q_f32(out+16*g+4*j,vfmaq_f32(vmulq_n_f32(vld1q_f32(group.mean.data()+4*j),mass),
                                                            sums[j],vld1q_f32(group.delta.data()+4*j)));
    }
}
void read_head(const Side &k,const Side &v,int h,const float *q,float scale,bool lut,float *out,float *capture,int64_t *key_ns){
    alignas(64) float p[1504];
    using clock=std::chrono::steady_clock;
    const auto start=key_ns?clock::now():clock::time_point{};
    if(k.f16())half_scores(k,h,q,scale,p);
    else {
        using func=void(*)(const Side&,int,const float*,float,float*);
        static constexpr func impl[2][3]={{mac_scores<2>,mac_scores<3>,mac_scores<4>},{lut_scores<2>,lut_scores<3>,lut_scores<4>}};
        impl[lut][k.widths[h*width]-2](k,h,q,scale,p);
    }
    if(key_ns)*key_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
    if(capture)std::copy_n(p,k.frames,capture);
    softmax(p,k.frames);
    if(!v.f16()){
        using func=void(*)(const Side&,int,float*,float*);
        static constexpr func impl[]={code_values<2>,code_values<3>,code_values<4>};
        impl[v.widths[h*width]-2](v,h,p,out);
    }else{
        float32x4_t acc[16]{};
        for(int t=0;t<v.frames;++t)for(int i=0;i<16;++i)
            acc[i]=vfmaq_n_f32(acc[i],load_half4(v.half_words(h,t)+4*i),p[t]);
        for(int i=0;i<16;++i)vst1q_f32(out+4*i,acc[i]);
    }
}
void graph_head(const kv::Cache &cache,int h,const float *q,float scale,bool lut,float *out,int64_t &key_ns) {
    read_head(cache.k,cache.v,h,q,scale,lut,out,nullptr,&key_ns);
}
} // namespace pi_s1
