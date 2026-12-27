// Qwen3.5-4B on SM75. 80 Q4_0 blocks per row, two lanes per block.
// All 32 lanes stay active for exactly five steps. Retain the upstream
// four-warp partial summation order (first warp handles blocks 0 and 64).
template<int N, int W>
static __global__ void qwen75(const block_q4_0 * __restrict__ x,
                              const block_q8_1 * __restrict__ y,
                              float * __restrict__ out, int sy, int so) {
    const int row = blockIdx.x*W + threadIdx.y;
    const int lane = threadIdx.x;
    float acc[N] = {};
#pragma unroll
    for (int step = 0; step < 5; ++step) {
        const int ib = (step == 0 ? 0 : step == 1 ? 64 : (step-1)*16) + lane/2;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            acc[j] += vec_dot_q4_0_q8_1(x, y+j*sy+ib, row*80+ib, 2*(lane&1));
        }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float v = warp_reduce_sum<32,true>(acc[j]);
        if (!lane) out[row+j*so] = v;
    }
}

static int qwen_mode() {
    static const int mode = getenv("QWEN75") ? atoi(getenv("QWEN75")) : 0;
    return mode;
}

// Event measurements serialize the profiled launches, so keep tracing
// off in end-to-end runs and never record events during graph capture.
struct qwen_events {
    cudaStream_t stream;
    int k, m, n, type;
    cudaEvent_t a = nullptr, b = nullptr;
    qwen_events(cudaStream_t s, int k_, int m_, int n_, int t) :
        stream(s), k(k_), m(m_), n(n_), type(t) {
        static const bool enabled = getenv("QWEN_EVENTS") && getenv("GGML_CUDA_DISABLE_GRAPHS");
        if (!enabled || n>2) return;
        cudaStreamCaptureStatus status;
        if (cudaStreamIsCapturing(s,&status) != cudaSuccess || status != cudaStreamCaptureStatusNone) return;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaEventRecord(a,s));
    }
    ~qwen_events(){
        if (!a) return;
        CUDA_CHECK(cudaEventRecord(b,stream));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
        fprintf(stderr,"Q75,%d,%d,%d,%d,%.3f\n",type,k,m,n,ms*1000);
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
    }
};

// Five warps partition exactly 80 Q4 blocks. Every lane handles 16 weights
// in each of R rows and reuses the two activation vectors across those rows.
template<int R>
static __global__ void qwen75_verify(const block_q4_0 * __restrict__ x,
                                    const block_q8_1 * __restrict__ y,
                                    float * __restrict__ out, int sy, int so) {
    const int row = R*blockIdx.x;
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int ib = 16*warp + lane/2;
    __shared__ float sums[4][2][R][32];
    float mine[2][R];
#pragma unroll
    for (int j=0; j<2; j++) {
#pragma unroll
        for (int i=0; i<R; i++) {
            float v = vec_dot_q4_0_q8_1(x, y+j*sy+ib, (row+i)*80+ib, 2*(lane&1));
            mine[j][i]=v;
            if (warp) sums[warp-1][j][i][lane]=v;
        }
    }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int j=0; j<2; j++) {
#pragma unroll
        for (int i=0; i<R; i++) {
            float v=mine[j][i]+sums[3][j][i][lane];
#pragma unroll
            for (int w=0;w<3;w++) v+=sums[w][j][i][lane];
            // Match the original even/odd row reductions.
            v = (i&1) ? warp_reduce_sum<32>(v) : warp_reduce_sum<32,true>(v);
            if (lane==(i&1)) out[row+i+j*so]=v;
        }
    }
}
