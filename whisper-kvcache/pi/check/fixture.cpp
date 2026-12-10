// CLP-KV kernel test (aarch64): encodes 20 synthetic K/V caches with the NEON writer and requires its packets to
// equal those in the oracle file byte for byte, then checks both K readers (mac, tbl) against the FP64 attention
// outputs stored there. The oracle (clpkv-packet-oracle.bin in the Release) was written by our x86 reference codec
// from the same synthetic inputs; that reference is not part of this package.
#include <fstream>
#include <iostream>
#include <filesystem>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
namespace fs=std::filesystem;
#if !defined(__aarch64__)
#error "the CLP-KV kernel test is aarch64 code"
#endif
#include "codec.h"

template<class T>void packet(std::fstream &f, const std::vector<T> &v){
    std::vector<T> ref(v.size());
    if(!f.read(reinterpret_cast<char*>(ref.data()),ref.size()*sizeof(T)) || ref!=v)
        throw std::runtime_error("writer packet differs from x86");
}
int main(int argc,char **argv){
    try {
        if(argc!=2)throw std::runtime_error("fixture requires a binary oracle path");
        std::fstream file(argv[1],std::ios::binary|std::ios::in);
        auto half=pi_s1::fp16;
        size_t exact=0, answers=0;double peak[2]{},relative[2]{};
        if(!file)throw std::runtime_error("cannot open oracle");
        for(int n:{1,17,65,131,1500}) for(int bits:{2,3,4,16}){
            constexpr int H=3,D=64;
            kv::Plan plan;plan.bits.assign(H*D,bits);plan.a={half(.875f),half(-.5f),half(.25f)};
            plan.c.assign(H,half(.5f));plan.kappa=half(3);
            std::vector<float> samples[2],q(H*D);
            uint32_t rng=121753;auto next=[&](){rng=rng*1664525u+1013904223u;return (int(rng>>14)-131072)/65536.f;};
            for(auto &s:samples){
                s.resize(size_t(n)*H*D);
                for(int t=0;t<n;++t)for(int h=0;h<H;++h)for(int c=0;c<D;++c){
                    const int i=(t*H+h)*D+c;
                    s[i]=c==0?0:c==1?1.f:next()*(c%5+1)+(t?0.375f*s[i-H*D]:0);
                }
            }
            for(auto &v:q)v=next();
            kv::Side sides[2];
            for(int side=0;side<2;++side){
                sides[side]=pi_s1::allocate_side(H,n,side,plan);
                for(int h=0;h<H;++h)pi_s1::encode_head(sides[side],h,samples[side].data()+h*D,H*D);
                const auto &s=sides[side];packet(file,s.payload);packet(file,s.steps);packet(file,s.means);packet(file,s.coeff);
                exact+=s.payload.size()+2*(s.steps.size()+s.means.size()+s.coeff.size());
            }
            std::vector<double> ref(q.size());file.read(reinterpret_cast<char*>(ref.data()),ref.size()*8);
            if(!file)throw std::runtime_error("short read oracle");
            for(int impl=0;impl<2;++impl)for(int h=0;h<H;++h){
                float y[D];pi_s1::read_head(sides[0],sides[1],h,q.data()+h*D,.125f,impl,y);
                for(int c=0;c<D;++c){double e=std::abs(y[c]-ref[h*D+c]),z=e/(1+std::abs(ref[h*D+c]));
                    if(!(z<=8e-4))throw std::runtime_error("FP64 read tolerance, frames="+std::to_string(n)+" bits="+std::to_string(bits)+" relative="+std::to_string(z));
                    peak[impl]=std::max(peak[impl],e);relative[impl]=std::max(relative[impl],z);++answers;}
            }
        }
        if(file.peek()!=EOF)throw std::runtime_error("extra oracle bytes");
        std::cout<<"packet_bytes_exact="<<exact<<" checked_outputs="<<answers<<" mac_max_abs="<<peak[0]
                 <<" lut_max_abs="<<peak[1]<<" mac_max_scaled="<<relative[0]<<" lut_max_scaled="<<relative[1]<<"\n";
    }catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}
}
