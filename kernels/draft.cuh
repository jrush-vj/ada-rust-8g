// Qwen4 DFlash 2 proposal path. Target state is read-only. Four positions at
// most (anchor + 3 mask slots) match Ada's existing causal verifier capacity.
// P72A: packed Q4_K (fmt=12) / Q6_K (fmt=14) GEMV/GEMM for the draft weights. One warp computes
// one output row for up to four tokens, reading each 256-weight block once into shared memory and
// decoding eight weights per lane in registers. Inputs are row-major (tokens x cols).
extern "C" __global__ void df_gemv_packed(const unsigned char *__restrict__ w, const void *__restrict__ xp,
    float *__restrict__ y, int cols, int rows, int b, int fmt, int x_half) {
    __shared__ unsigned char sraw[4][216];
    int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    int row_blocks=(rows+3)>>2;
    int rb=blockIdx.x%row_blocks, tb=blockIdx.x/row_blocks;
    int r=rb*4+warp, t0=tb*4;
    if (r>=rows || t0>=b) return;
    int bt=b-t0; if (bt>4) bt=4;
    int block_bytes=fmt==12 ? 144 : 210;
    int row_bytes=(cols>>8)*block_bytes;
    const float *xf=(const float *)xp;
    const __half *xh=(const __half *)xp;
    float acc[4]={0.f,0.f,0.f,0.f};
    unsigned char *raw=sraw[warp];
    for (int kb=0; kb<(cols>>8); ++kb) {
        const unsigned char *base=w+(size_t)r*row_bytes+(size_t)kb*block_bytes;
        for (int bb=lane; bb<block_bytes; bb+=32) raw[bb]=base[bb];
        __syncwarp();
        float d, dmin=0.f;
        if (fmt==12) {
            d=__half2float(__ushort_as_half((unsigned short)(raw[0] | ((unsigned short)raw[1]<<8))));
            dmin=__half2float(__ushort_as_half((unsigned short)(raw[2] | ((unsigned short)raw[3]<<8))));
        } else {
            d=__half2float(__ushort_as_half((unsigned short)(raw[208] | ((unsigned short)raw[209]<<8))));
        }
        int pair=lane>>3, base_byte=16+pair*32+((lane&3)*8);
        float scl=0.f, mn=0.f;
        if (fmt==12) {
            int sub=lane>>2;
            const unsigned char *q=raw+4;
            if (sub<4) { scl=(float)(q[sub]&63); mn=(float)(q[sub+4]&63); }
            else {
                scl=(float)((q[sub+4]&0xF) | ((q[sub-4]>>6)<<4));
                mn=(float)((q[sub+4]>>4) | ((q[sub]>>6)<<4));
            }
        }
        #pragma unroll
        for (int j=0; j<8; ++j) {
            int within=lane*8+j;
            int wi=(kb<<8)+within;
            float wv;
            if (fmt==12) {
                unsigned char by=raw[base_byte+j];
                int qv=(lane&4) ? (by>>4) : (by&0xF);
                wv=d*scl*(float)qv-dmin*mn;
            } else {
                int half=within>>7, h=within&127, l=h&31, q=h>>5;
                int qlidx=half*64+((q&1)?(l+32):l);
                unsigned char by=raw[qlidx];
                int nib=(q&2)?(by>>4):(by&0xF);
                int hi=(raw[128+half*32+l]>>(2*q))&3;
                int val=(nib|(hi<<4))-32;
                int sc=(int)(signed char)raw[192+half*8+q*2+(l>>4)];
                wv=d*(float)sc*(float)val;
            }
            #pragma unroll
            for (int t=0; t<4; ++t) {
                if (t<bt) {
                    float xv=x_half ? __half2float(xh[(size_t)(t0+t)*cols+wi]) : xf[(size_t)(t0+t)*cols+wi];
                    acc[t]=fmaf(wv,xv,acc[t]);
                }
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int t=0; t<4; ++t) {
        if (t<bt) {
            float v=acc[t];
            #pragma unroll
            for (int off=16; off; off>>=1) v+=__shfl_down_sync(0xffffffffu,v,off);
            if (lane==0) y[(size_t)(t0+t)*rows+r]=v;
        }
    }
}
extern "C" __global__ void df_capture(const float *x, __half *features, int pos, int count, int tap) {
    GRID_1D(count*2048) {
        int t=i/2048, j=i%2048;
        const float *a=x+t*8192+j;
        features[((pos+t)%2052)*10240+tap*2048+j]=__float2half(((a[0]+a[2048])+a[4096]+a[6144])*0.25f);
    }
}
extern "C" __global__ void df_conv(const float *x,const float *coeff,const float *base,float *y,int side,int n) {
    GRID_1D(n*2048) {
        int t=i/2048,j=i%2048;
        const float *b=base+4096*side+j,*d=coeff+512*t+256*side+j/16;
        y[i]=x[i]*(b[0]+d[0])+(t?x[i-2048]*(b[2048]+d[128]):0.f);
    }
}
extern "C" __global__ void df_add(float *x,const float *y,int n) {
    GRID_1D(n) x[i]+=y[i];
}
// Head layout [token,head,128], split-half RoPE.
extern "C" __global__ void df_rope(float *x,int pos,int heads,int n) {
    GRID_1D(n*heads*64) {
        int k=i%64,j=(i/64)*128+k;
        float c,s; sincosf((pos+i/(64*heads))*powf(1.e7f,-k/64.f),&s,&c);
        float a=x[j],b=x[j+64];
        x[j]=a*c-b*s; x[j+64]=a*s+b*c;
    }
}
// Injected rows use a 2048-position ring. Separate transient keys and values
// ensure a rejected suffix never evicts a committed target position.
extern "C" __global__ void df_attention(const float *q,const float *kc,const float *vc,
    const float *kn,const float *vn,float *out,int pos,int past,int n) {
    int h=blockIdx.x%16,t=blockIdx.x/16,j=threadIdx.x;
    __shared__ float scores[2052], sm[128];
    float mx=-INFINITY;
    for(int l=j;l<past+n;l+=128){
        const float *k=(l<past?kc+((pos-past+l)%2048)*256:kn+(l-past)*256)+(h/8)*128;
        float a=0;
        for(int d=0;d<128;++d)a+=q[(t*16+h)*128+d]*k[d];
        scores[l]=a*0.08838834764831844f;mx=fmaxf(mx,scores[l]);
    }
    sm[j]=mx;__syncthreads();
    for(int d=64;d;d/=2){if(j<d)sm[j]=fmaxf(sm[j],sm[j+d]);__syncthreads();}
    mx=sm[0];__syncthreads();
    float sum=0;
    for(int l=j;l<past+n;l+=128)sum+=(scores[l]=__expf(scores[l]-mx));
    sm[j]=sum;__syncthreads();
    for(int d=64;d;d/=2){if(j<d)sm[j]+=sm[j+d];__syncthreads();}
    float y=0;
    for(int l=0;l<past+n;++l){
        const float *v=l<past?vc+((pos-past+l)%2048)*256:vn+(l-past)*256;
        y+=scores[l]*v[(h/8)*128+j];
    }
    out[(t*16+h)*128+j]=y/sm[0];
}
// The global top 16 must survive every local top-16 reduction. Break ties
// by token id at every level, including partial tiles. The input is either
// contiguous logits or compact ids left by the preceding reduction.
__device__ __forceinline__ void df_warp_best(float &a, int &id) {
    #pragma unroll
    for (int i=16;i;i/=2) {
        float b=__shfl_xor_sync(0xffffffffu,a,i);
        int j=__shfl_xor_sync(0xffffffffu,id,i);
        if (b>a || (b==a && j<id)) { a=b; id=j; }
    }
}
extern "C" __global__ void df_top(const float *logits, const int *in, int *out, int width, int vocab) {
    int t=blockIdx.y,j=threadIdx.x,block=blockIdx.x;
    const float *row=logits+(t+1)*vocab;
    int ids[4]; float v[4];
    constexpr int NONE=0x7fffffff;
    #pragma unroll
    for(int i=0;i<4;i++){
        int k=block*1024+i*256+j;
        ids[i]=k>=width?NONE:(in?in[t*width+k]:k);
        v[i]=ids[i]==NONE?-INFINITY:row[ids[i]];
    }
    __shared__ float vals[8];
    __shared__ int winners[8],chosen;
    #pragma unroll 1
    for(int k=0;k<16;k++){
        float a=-INFINITY;int id=NONE;
        #pragma unroll
        for(int i=0;i<4;i++) if(v[i]>a || (v[i]==a && ids[i]<id)){a=v[i];id=ids[i];}
        df_warp_best(a,id);
        if((j&31)==0){vals[j/32]=a;winners[j/32]=id;}
        __syncthreads();
        if(j<32){
            a=j<8?vals[j]:-INFINITY; id=j<8?winners[j]:NONE;
            df_warp_best(a,id);
            if(j==0)out[(t*gridDim.x+block)*16+k]=chosen=id;
        }
        __syncthreads();
        #pragma unroll
        for(int i=0;i<4;i++) if(ids[i]==chosen){ids[i]=NONE;v[i]=-INFINITY;}
    }
}
// Only the conditional scores depend on the previous choice.
extern "C" __global__ void df_select(const float *logits,const int *candidates,const float *gate,
    const __half *prev,const __half *next,unsigned *ids,int anchor,int vocab,int n) {
    __shared__ int last;
    __shared__ float val[16];
    int j=threadIdx.x;
    if(!j)last=anchor;
    __syncthreads();
    for(int t=1;t<n;++t){
        const float *a=logits+t*vocab;
        const int *best=candidates+(t-1)*16;
        if(j<16){
            if (best[j]==0x7fffffff) { val[j]=-INFINITY; } else {
            float v=a[best[j]];
            for(int d=0;d<256;++d)v+=__half2float(prev[last*256+d])*gate[t*256+d]*__half2float(next[best[j]*256+d]);
            val[j]=v;
            }
        }
        __syncthreads();
        if(!j){
            int pick=0;for(int k=1;k<16;k++)if(val[k]>val[pick])pick=k;
            ids[t-1]=last=(best[pick]==0x7fffffff ? 0 : best[pick]);
        }
        __syncthreads();
    }
}