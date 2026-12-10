#pragma once
#include "codec.h"
#include "ggml.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
// CLP-KV cross-attention cache inside the whisper.cpp graph (included by the patched src/whisper.cpp).
// Plan schema expected by the SHA-checked sidecar loader in clpkv-plan.h.
namespace clpkv_schema {
enum class x_reader {scalar,packed};
struct x_plan {
    int bits=0;float a=0,c=0,kappa=0;x_reader reader=x_reader::scalar;
    bool valid(bool one) const {return bits>=(one?1:2) && bits<=4 && a>-1 && a<1 && c>=0 && c<=1 && std::isfinite(kappa) && kappa>0;}
};
struct kv_layer_plan {std::vector<x_plan> k,v;};
}
#include "clpkv-plan.h"
namespace pi_s1 {
extern "C" void pi_key_record(int ith,int layer,int64_t ns);
struct Layer {kv::Cache cache; bool lut=false; int id=0;};
struct Window {
    std::vector<Layer> layers;
    std::vector<std::array<Plan,2>> plans;
    std::string sha256;
    int frames=0;
    size_t resident=0;
    // Loads and checks the plan. The cache is allocated by ensure() for the encoder's actual number of positions.
    void init(int count,int heads){
        const char *file=std::getenv("CLPKV_PLAN");
        if(!file)return;
        const auto sidecar=clpkv_plan::load(file,std::getenv("CLPKV_PLAN_SHA256"),count,heads);
        const char *reader=std::getenv("CLPKV_READER");const bool lut=reader && !std::strcmp(reader,"tbl");
        if(reader && !lut && std::strcmp(reader,"mac"))throw std::runtime_error("CLPKV_READER must be mac or tbl");
        sha256=sidecar.sha256;layers.resize(count);plans.resize(count);
        for(int i=0;i<count;++i) {
            auto &l=layers[i];l.lut=lut;l.id=i;l.cache.heads=heads;
            for(int v=0;v<2;++v){
                const auto &side=v?sidecar.layers[i].v:sidecar.layers[i].k;
                Plan &p=plans[i][v];p.kappa=fp16(side[0].kappa);
                for(const auto &h:side){p.a.push_back(fp16(h.a));p.c.push_back(fp16(h.c));p.bits.insert(p.bits.end(),width,h.bits);}
            }
        }
    }
    // (Re)allocates the cache for n encoder positions (audio_ctx); no-op without a plan or when n is unchanged.
    void ensure(int n){
        if(layers.empty() || n==frames)return;
        size_t wire=0,actual=0;resident=0;
        for(auto &l:layers){
            l.cache.frames=n;
            for(int v=0;v<2;++v){
                auto &s=v?l.cache.v:l.cache.k;s=Side{};s=allocate_side(l.cache.heads,n,v,plans[l.id][v]);
                wire+=s.wire_bytes();resident+=s.runtime_bytes();
                actual+=s.f16()?sizeof(Side)+s.payload.capacity()+s.widths.capacity()+4*s.group_start.capacity():s.runtime_bytes();
            }
        }
        frames=n;
        std::fprintf(stderr,"CLPKV cache reader=%s plan=%s wire=%zu resident=%zu side_objects_and_allocations=%zu frames=%d\n",
                     layers[0].lut?"tbl":"mac",sha256.c_str(),wire,resident,actual,n);
    }
};
inline void writer_node(ggml_tensor *dst,int ith,int nth,void *arg){
    auto &s=*static_cast<Side*>(arg);const auto *x=dst->src[0];
    GGML_ASSERT(x->type==GGML_TYPE_F32 && x->ne[0]==s.heads*width && x->ne[1]==s.frames && x->nb[0]==4);
    for(int h=s.heads*ith/nth;h<s.heads*(ith+1)/nth;++h)
        encode_head(s,h,static_cast<const float*>(x->data)+h*width,x->nb[1]/sizeof(float));
}
inline ggml_tensor *write_graph(ggml_context *ctx,Side &s,ggml_tensor *x,int layer,bool v){
    ggml_tensor *args[]={x};
    auto *node=ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,args,1,writer_node,GGML_N_TASKS_MAX,&s);
    ggml_format_name(node,"pi_cache_write.%d",2*layer+int(v));
    return node;
}
inline void reader_node(ggml_tensor *dst,int ith,int nth,void *arg){
    auto &l=*static_cast<Layer*>(arg);const auto *q=dst->src[0];
    const int heads=l.cache.heads;int64_t key_ns=0;
    for(int t=0;t<q->ne[1];++t)for(int h=heads*ith/nth;h<heads*(ith+1)/nth;++h){
        const auto *src=reinterpret_cast<const float*>(static_cast<const char*>(q->data)+t*q->nb[1]+h*q->nb[2]);
        auto *out=static_cast<float*>(dst->data)+(t*heads+h)*width;
        graph_head(l.cache,h,src,l.cache.scale,l.lut,out,key_ns);
    }
    pi_key_record(ith,l.id,key_ns);
}
inline ggml_tensor *read_graph(ggml_context *ctx,Layer &l,ggml_tensor *q,float scale,int layer){
    GGML_ASSERT(q->type==GGML_TYPE_F32 && q->ne[0]==width && q->ne[2]==l.cache.heads && q->nb[0]==4);
    l.cache.scale=scale;ggml_tensor *args[]={q};
    auto *p=ggml_custom_4d(ctx,GGML_TYPE_F32,width,l.cache.heads,q->ne[1],1,args,1,reader_node,GGML_N_TASKS_MAX,&l);
    ggml_format_name(p,"pi_cache_read.%d",layer);return p;
}
}
