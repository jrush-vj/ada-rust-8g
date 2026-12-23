// Opt-in compressed host tier only. A warp packs 8 codes/lane as byte planes,
// then 8 half2 (RMS, QJL correction) pairs. Sign projection uses independent
// coordinates within each group. Groups reuse the same matrix.
#include "kv_tables.cuh"
#define KV_ROW (32 * (ADA_HOST_BITS + 1))
static __device__ __forceinline__ float warp_total(float x) {
    #pragma unroll
    for (int d=1; d<32; d*=2) x += __shfl_xor_sync(0xffffffffu,x,d);
    return x;
}
static __device__ __forceinline__ float kv_walsh(float x,int lane) {
    #pragma unroll
    for(int d=1; d<32; d*=2) {
        float b=__shfl_xor_sync(0xffffffffu,x,d);
        x=(lane&d) ? b-x : x+b;
    }
    return x*0.176776695296637f;
}
static __device__ __forceinline__ float kv_flip(float x,int lane) {
    return (KV_SIGNS>>lane)&1u ? -x:x;
}
template<bool V>
static __device__ __forceinline__ void encode_compact(const float *x,unsigned char *row,int lane) {
    constexpr int B=ADA_HOST_BITS-(!V), N=1<<B;
    const float *book=V?kv_vals:kv_keys;
    unsigned packed=0;
    #pragma unroll 1
    for(int i=0;i<8;++i) {
        const float y=kv_walsh(kv_flip(x[i*32+lane],lane),lane);
        const float d=__half2float(__float2half(sqrtf(warp_total(y*y)/32.f)));
        const float z=d>0?y/d:0;
        unsigned code=0;
        #pragma unroll
        for(int k=1;k<N;++k) code+=z>0.5f*(book[k-1]+book[k]);
        float q=0;
        if constexpr (!V) {
            float e=y-d*book[code], p=0;
            #pragma unroll
            for(int k=0;k<32;++k) p+=kv_proj[lane*32+k]*__shfl_sync(0xffffffffu,e,k);
            code|=unsigned(p>=0)<<B;
            q=sqrtf(warp_total(e*e))*0.03916606679f;
        }
        packed |= code<<(i*ADA_HOST_BITS);
        if(lane==i) ((__half2*)(row+32*ADA_HOST_BITS))[i]=__floats2half2_rn(d,q);
    }
    #pragma unroll
    for(int j=0;j<ADA_HOST_BITS;++j)row[32*j+lane]=(unsigned char)(packed>>(8*j));
}
template<bool V>
static __device__ __forceinline__ void decode_compact(const unsigned char *row,__half *out,int lane){
    constexpr int B=ADA_HOST_BITS-(!V);
    const float *book=V?kv_vals:kv_keys;
    unsigned packed=0;
    #pragma unroll
    for(int j=0;j<ADA_HOST_BITS;++j)packed|=unsigned(row[32*j+lane])<<(8*j);
    #pragma unroll 1
    for(int i=0;i<8;++i) {
        float2 scales=__half22float2(((const __half2*)(row+32*ADA_HOST_BITS))[i]);
        unsigned code=packed>>(i*ADA_HOST_BITS);
        float z=scales.x*book[code&((1<<B)-1)];
        if constexpr (!V){
            unsigned mask=__ballot_sync(0xffffffffu,(code>>B)&1);
            float p=0;
            #pragma unroll
            for(int k=0;k<32;++k)p+=((mask>>k)&1)?kv_proj[k*32+lane]:-kv_proj[k*32+lane];
            z+=p*scales.y;
        }
        out[i*32+lane]=__float2half(kv_flip(kv_walsh(z,lane),lane));
    }
}
static __device__ __forceinline__ void host_put(const float *x,unsigned char *r,int lane,int v){
    if(v)encode_compact<true>(x,r,lane);else encode_compact<false>(x,r,lane);
}
static __device__ __forceinline__ void host_get(const unsigned char *r,__half *x,int lane,int v){
    if(v)decode_compact<true>(r,x,lane);else decode_compact<false>(r,x,lane);
}