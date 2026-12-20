// Only exact BF16 target scores enter this path. Never apply a greedy
// certificate to noisy logits. Exchange the winning double without rounding.
namespace coupled {
struct Pick {double score; int id;};
__device__ __forceinline__ Pick better(Pick a, Pick b) {
    return b.score>a.score || (b.score==a.score && b.id<a.id) ? b : a;
}
__device__ inline Pick reduce(Pick q) {
    __shared__ Pick s[8];
    for(int p=16;p;p/=2)
        q=better(q,{__shfl_down_sync(0xffffffff,q.score,p),__shfl_down_sync(0xffffffff,q.id,p)});
    if(threadIdx.x%32==0) s[threadIdx.x/32]=q;
    __syncthreads();
    if(!threadIdx.x) for(int i=1;i<8;i++)q=better(q,s[i]);
    return q;
}
constexpr int panels=96;
__global__ void gumbel(const DeviceStepState* step,const float* logits,Pick* chunks,
                       int stride,int valid,int start) {
    const int m=blockIdx.y;
    Pick q{-INFINITY,0x7fffffff};
    const unsigned pos=step->positions[m]+1;
    for(int v=blockIdx.x*256+threadIdx.x;v<valid;v+=256*panels) {
        const double z=double(logits[m*stride+v])+double(step->temperature)*noise(step->seed,pos,start+v);
        q=better(q,{z,start+v});
    }
    q=reduce(q);
    if(threadIdx.x==0) chunks[m*panels+blockIdx.x]=q;
}
// Five exact integer-valued floats per rank. Other ranks contribute zero.
__global__ void wire(const Pick* chunks,float* buffer,int rank,int tp) {
    const int row=blockIdx.x, t=threadIdx.x;
    Pick q{-INFINITY,0x7fffffff};
    if(t<panels)q=chunks[row*panels+t];
    q=reduce(q);
    if(t==0){
        float* b=buffer+row*5*tp;
        for(int i=0;i<5*tp;i++)b[i]=0;
        auto bits=uint64_t(__double_as_longlong(q.score));
        for(int i=0;i<4;i++)b[5*rank+i]=float((bits>>(i*16))&65535);
        b[5*rank+4]=float(q.id);
    }
}
__global__ void finish(const float* buffer,int tp,Top1Pair* out) {
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    Pick q{-INFINITY,0x7fffffff};
    for(int r=0;r<tp;r++){
        const float* b=buffer+5*(row*tp+r);
        uint64_t bits=0;
        for(int i=0;i<4;i++)bits|=uint64_t(b[i])<<(16*i);
        q=better(q,{__longlong_as_double((long long)bits),int(b[4])});
    }
    out[row]={float(q.score),q.id};
}
}
