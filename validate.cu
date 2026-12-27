#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "qwen75.cuh"
#include <random>
#include <vector>
#include <cmath>
#include <cstdio>
#define CHECK(op) do{auto err=(op);if(err!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(err));return 1;}}while(0)
int main(){
    constexpr int M=9216, SY=96, SO=M+16;
    std::mt19937 rng(123);
    std::vector<block_q4_0> x(M*80);
    std::vector<block_q8_1> y(SY*2);
    std::vector<float> out(2*SO);
    for(auto &b:x){
        b.d=__float2half((int(rng()%200)-100)*0.0005f);
        for(auto &v:b.qs) v=uint8_t(rng());
    }
    for(auto &b:y){
        int s=0;
        for(auto &v:b.qs){v=int(rng()%255)-127;s+=v;}
        float d=__half2float(__float2half((1+rng()%50)*0.0005f));
        b.ds=__floats2half2_rn(d,d*s);
    }
    block_q4_0 *gx; block_q8_1 *gy; float *go;
    CHECK(cudaMalloc(&gx,x.size()*sizeof(*gx)));
    CHECK(cudaMalloc(&gy,y.size()*sizeof(*gy)));
    CHECK(cudaMalloc(&go,out.size()*sizeof(float)));
    CHECK(cudaMemcpy(gx,x.data(),x.size()*sizeof(*gx),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gy,y.data(),y.size()*sizeof(*gy),cudaMemcpyHostToDevice));
    for(int n=1;n<=2;n++){
        CHECK(cudaMemset(go,0,out.size()*sizeof(float)));
        if(n==1) qwen75<1,4><<<M/4,dim3(32,4)>>>(gx,gy,go,SY,SO);
        else qwen75_verify<4><<<M/4,dim3(32,5)>>>(gx,gy,go,SY,SO);
        CHECK(cudaMemcpy(out.data(),go,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
        double worst=0,err=0,norm=0;
        for(int j=0;j<n;j++)for(int r=0;r<M;r++){
            double ref=0;
            for(int k=0;k<80;k++){
                auto &w=x[80*r+k]; auto &a=y[SY*j+k];
                int dot=0;
                for(int l=0;l<16;l++) dot+=(w.qs[l]&15)*a.qs[l]+(w.qs[l]>>4)*a.qs[l+16];
                float2 ds=__half22float2(a.ds);
                ref+=double(__half2float(w.d))*(dot*double(ds.x)-8.*ds.y);
            }
            double e=fabs(out[j*SO+r]-ref);
            if(!std::isfinite(e))return 2;
            worst=fmax(e,worst);err+=e*e;norm+=ref*ref;
        }
        printf("cols=%d rows=%d max_abs=%.9g relative_l2=%.9g\n",n,M,worst,sqrt(err/norm));
        if(worst>0.0001 || sqrt(err/norm)>1e-6)return 3;
    }
}
