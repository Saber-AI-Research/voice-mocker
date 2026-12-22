// sm_89 DiT. 16 queries per CTA, eight warps each cover 64 keys. Pad to a
// full tile without letting the 17 padded keys participate in softmax.
#include <mma.h>
using namespace nvcuda;
KERNEL rope_pack(half *qkv,const float *x){
    INDEX;
    if(i>=12*512*32)return;
    int head=i/(512*32),t=i/32%512,pair=i%32;
    float s,c;
    sincosf(t*powf(10000.f,-float(pair)/32),&s,&c);
    #pragma unroll
    for(int p=0;p<3;p++){
        float2 v={0.f,0.f};
        if(t<495){
            int src=(((head/6*495+t)*3+p)*6+head%6)*32+pair;
            v=reinterpret_cast<const float2*>(x)[src];
            if(p!=2)v=make_float2(v.x*c-v.y*s,v.y*c+v.x*s);
        }
        reinterpret_cast<half2*>(qkv)[p*12*512*32+i]=__floats2half2_rn(v.x,v.y);
    }
}
__device__ float warp_max(float x){
    #pragma unroll
    for(int i=16;i;i>>=1)x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,i));
    return x;
}
__device__ float warp_sum(float x){
    #pragma unroll
    for(int i=16;i;i>>=1)x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
KERNEL attend(float *out,const half *qkv){
    constexpr int plane=12*512*64;
    __shared__ __align__(32) float tile[16*512];
    int warp=threadIdx.x/32,lane=threadIdx.x%32,head=blockIdx.x/31,start=blockIdx.x%31*16;
    const half *q=qkv+head*512*64,*k=q+plane,*v=k+plane;
    using Acc=wmma::fragment<wmma::accumulator,16,16,16,float>;
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
    #pragma unroll
    for(int col=0;col<4;col++){
        int key=warp*64+col*16;
        Acc acc;wmma::fill_fragment(acc,0.f);
        #pragma unroll
        for(int d=0;d<64;d+=16){
            wmma::load_matrix_sync(a,q+start*64+d,64);
            wmma::load_matrix_sync(b,k+key*64+d,64);
            wmma::mma_sync(acc,a,b,acc);
        }
        wmma::store_matrix_sync(tile+key,acc,512,wmma::mem_row_major);
    }
    __syncthreads();
    // Each warp owns two complete rows. Reuse their first halves for probabilities.
    for(int row=warp;row<16;row+=8){
        float *r=tile+row*512;
        float score[16],hi=-INFINITY;
        #pragma unroll
        for(int j=0;j<16;j++){
            int i=j*32+lane;
            score[j]=i<495?r[i]*.125f:-INFINITY;
            hi=fmaxf(hi,score[j]);
        }
        hi=warp_max(hi);
        float sum=0;
        #pragma unroll
        for(int j=0;j<16;j++){score[j]=__expf(score[j]-hi);sum+=score[j];}
        float inv=1.f/warp_sum(sum);
        __syncwarp();
        #pragma unroll
        for(int j=0;j<16;j++)reinterpret_cast<half*>(r)[j*32+lane]=__float2half_rn(score[j]*inv);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> values;
    Acc result;wmma::fill_fragment(result,0.f);
    for(int j=warp/4*256;j<(warp/4+1)*256;j+=16){
        wmma::load_matrix_sync(a,reinterpret_cast<half*>(tile)+j,1024);
        wmma::load_matrix_sync(values,v+j*64+warp%4*16,64);
        wmma::mma_sync(result,a,values,result);
    }
    __syncthreads();
    wmma::store_matrix_sync(tile+warp/4*1024+warp%4*16,result,64,wmma::mem_row_major);
    __syncthreads();
    for(int j=threadIdx.x;j<1024;j+=256){
        int t=start+j/64;
        if(t<495)out[((head/6*495+t)*6+head%6)*64+j%64]=tile[j]+tile[j+1024];
    }
}
