// Streaming read reference. No weights, caches or model runtime.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>
#define CHECK(op) do { auto err=(op); if(err!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(err));return 1;} } while(0)

__global__ void read_stream(const uint4* x, unsigned *out, int n){
    int tid=threadIdx.x+blockIdx.x*blockDim.x;
    uint4 a={0,0,0,0};
    for(int i=tid;i<n;i+=blockDim.x*gridDim.x){
        uint4 b=x[i];
        a.x+=b.x; a.y+=b.y; a.z+=b.z; a.w+=b.w;
    }
    out[tid]=a.x+a.y+a.z+a.w;
}

int main(){
    constexpr int bytes=256*1024*1024, threads=256, blocks=256;
    uint4* x;
    unsigned* out;
    CHECK(cudaMalloc(&x,bytes));
    CHECK(cudaMalloc(&out,blocks*threads*sizeof(unsigned)));
    CHECK(cudaMemset(x,1,bytes));
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    std::vector<float> rates;
    for(int i=-10;i<51;i++){
        CHECK(cudaEventRecord(a));
        read_stream<<<blocks, threads>>>(x,out,bytes/sizeof(uint4));
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,a,b));
        if(i>=0){
            rates.push_back(bytes/(ms*1e6f));
            printf("sample=%d ms=%.6f GB_per_second=%.3f\n",i,ms,rates.back());
        }
    }
    unsigned check;
    CHECK(cudaMemcpy(&check,out,sizeof(check),cudaMemcpyDeviceToHost));
    if(check!=0x01010101u*(bytes/(blocks*threads*4)))return 2;
    std::sort(rates.begin(),rates.end());
    printf("median_GB_per_second=%.3f\n",rates[25]);
    CHECK(cudaFree(x));
    CHECK(cudaFree(out));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    return 0;
}
