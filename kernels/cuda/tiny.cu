// Seed Tiny P120/60, [time,channel] unless stated otherwise. Every launch uses 256 threads.
#include <math.h>
#include "regulator.cu"
using U = unsigned long long;
#define KERNEL extern "C" __global__ void
#define INDEX int i = blockIdx.x * 256 + threadIdx.x

__device__ float gelu(float v) { return .5f*v*(1.f+erff(v*.7071067811865475f)); }
KERNEL point(float *y, const float *x, const float *bias, const float *res, U n, U width, U op) {
    INDEX;
    if(i>=n) return;
    float a=x[i]+(bias?bias[i%width]:0.f);
    if(op==1) a=gelu(a);
    if(op==2) a=a/(1+expf(-a));
    if(op==3) a=a>0?a:expm1f(a);
    if(op==4) a=fabsf(a);
    if(op==5) a=a>0?a:.1f*a;
    if(op==6) a=a>0?a:.01f*a;
    if(op==7) a*=1.f/3;
    if(op==8) a=a/(1+expf(-a))*res[i];
    y[i]=a+(res && op!=8?res[i]:0.f);
}
KERNEL layer(float *y,const float *x,const float *gamma,const float *beta,U width,U activation) {
    int off=blockIdx.x*width;
    float s=0;
    for(int j=threadIdx.x;j<width;j+=256) s+=x[off+j];
    float m=beta?sum256(s)/width:0.f;
    s=0;
    for(int j=threadIdx.x;j<width;j+=256){float v=x[off+j]-m; s+=v*v;}
    float r=rsqrtf(sum256(s)/width+1.e-5f);
    for(int j=threadIdx.x;j<width;j+=256){
        float v=(x[off+j]-m)*r*gamma[j]+(beta?beta[j]:0.f);
        y[off+j]=activation?gelu(v):v;
    }
}
// [group,out_time,input_channel,kernel], also handles non-unit stride and dilation.
KERNEL columns(float *y,const float *x,U frames,U channels,U out_t,U kernel,U stride,U pad,U dilation,U groups) {
    INDEX;
    if(i>=out_t*channels*kernel) return;
    int c=channels/groups, j=i/kernel;
    int t=int((j/c)%out_t*stride+(i%kernel)*dilation)-int(pad);
    y[i]=t<0||t>=frames?0.f:x[t*channels+j%c+(j/(c*out_t))*c];
}
// Split projected QKV into [batch,head,time,64]. Rotate consecutive pairs for DiT.
KERNEL heads(float *dst,const float *x,U time,U heads,U mode) {
    INDEX;
    int d=heads*64, size=time*d;
    if(i>=(mode==1?6:(mode==3?2:1))*size) return;
    int j=i%size,h=j/64%heads,t=j/d,a=h*time*64+t*64+i%64;
    if(mode==0) dst[a]=x[i];
    else if(mode==2) dst[i]=x[a];
    else if(mode==3){if(i<2*size) dst[i]=x[i/size*size+a];}
    else {
        int b=i/(3*size),p=i/size%3,src=((b*time+t)*3+p)*d+j%d;
        float v=x[src];
        if(p<2){
            float theta=t*powf(10000.f,-float((i%64)/2)/32);
            v=v*cosf(theta)+(i%2?1.f:-1.f)*x[src^1]*sinf(theta);
        }
        dst[(p*2+b)*size+a]=v;
    }
}
KERNEL softmax(float *p,U t) {
    p+=blockIdx.x*t;
    int j=threadIdx.x;
    __shared__ float hi[256];
    float a=j<t?p[j]:-INFINITY,b=j+256<t?p[j+256]:-INFINITY;
    hi[j]=fmaxf(a,b); __syncthreads();
    for(int s=128;s;s/=2){if(j<s) hi[j]=fmaxf(hi[j],hi[j+s]); __syncthreads();}
    a=expf((a-hi[0])*.125f);b=expf((b-hi[0])*.125f);
    float r=1.f/sum256(a+b);
    if(j<t)p[j]=a*r;
    if(j+256<t)p[j+256]=b*r;
}
KERNEL position(float *x,const float *p,const float *bias){
    INDEX;
    if(i<136*1024)x[i]+=gelu(p[(i%1024/64*136+i/1024)*64+i%64]+bias[i%1024]);
}
KERNEL pos_columns(float *y,const float *x,U group){
    INDEX;
    if(i>=136*8192)return;
    int t=i/8192+i%128-64;
    y[i]=t<0||t>=136?0.f:x[t*1024+group*64+i/128%64];
}

// Each step has two independent 495-token sequences [time,style,prompt,new].
KERNEL condition(float *dst,const float *prompt,const float *reg){
    INDEX;
    if(i<986*384)dst[i]=i>=493*384?0.f:(i<430*384?prompt[i]:reg[i-430*384]);
}
KERNEL style_pair(float *dst,const float *style){
    INDEX;
    if(i<384)dst[i]=i<192?style[i]:0.f;
}
KERNEL times(float *dst,const float *freq){
    INDEX;
    if(i>=2560)return;
    float a=(float)(i/256*100)*freq[i%128];
    dst[i]=i%256<128?cosf(a):sinf(a);
}
KERNEL merge(float *dst,const float *z,const float *mel,const float *cond){
    INDEX;
    if(i>=986*544)return;
    int row=i/544,t=row%493,c=i%544;
    dst[i]=c>=160?cond[row*384+c-160]:c<80?(t>=430?z[c*63+t-430]:0.f):
        (row<430?mel[(c-80)*430+t]:0.f);
}
KERNEL tokens(float *dst,const float *src,const float *time,const float *style){
    INDEX;
    if(i>=990*384)return;
    int t=i/384%495,b=i/(495*384),c=i%384;
    dst[i]=t==0?time[c]:t==1?style[b*384+c]:src[i-(b+1)*768];
}
KERNEL skip_pair(float *dst,const float *a,const float *b){
    INDEX;
    if(i<990*768)dst[i]=(i%768<384?a:b)[i/768*384+i%384];
}
KERNEL modulate(float *dst,const float *x,const float *params){
    INDEX;
    if(i>=986*384)return;
    int j=i%384;
    dst[i]=x[i+(i/(493*384)+1)*768]*params[j]+params[j+384];
}
KERNEL velocity(float *dst,const float *v){
    INDEX;
    if(i<986*80)dst[i]=v[(i/(493*80)*493+i%493)*80+(i/493)%80];
}
KERNEL euler(float *z,const float *v,U step){
    INDEX;
    if(i>=63*80)return;
    int j=i/63*493+430+i%63;
    float dt=float(step+1)/10.f-float(step)/10.f;
    z[i]+=dt*(__fmul_rn(1.7f,v[j])-__fmul_rn(.7f,v[493*80+j]));
}

// HiFT source: constant F0 over each 256-sample frame. Match CPU cumsum's
// double accumulator, including f32 rounding of each harmonic frequency.
KERNEL transpose_mel(float *dst,const float *z){
    INDEX;
    if(i<63*80)dst[i]=z[i%80*63+i/80];
}
KERNEL harmonics(float *dst,const float *f0,const float *phase,const float *noise){
    INDEX;
    if(i>=9*16128)return;
    int h=i/16128,t=i%16128,frame=t/256;
    double acc=0;
    for(int j=0;j<frame;j++)acc+=double(f0[j]*(h+1)/22050.f)*256;
    float f=f0[frame];
    float cyc=float(acc+double(f*(h+1)/22050.f)*(t%256+1));
    float theta=(cyc-floorf(cyc))*6.283185307179586f;
    dst[t*9+h]=f>10.f?.1f*sinf(theta+phase[h])+.003f*noise[i]:(.1f/3)*noise[i];
}
KERNEL source_wave(float *dst,const float *waves,const float *w,const float *bias){
    INDEX;
    if(i>=16128)return;
    float v=bias[0];
    for(int h=0;h<9;h++)v+=waves[i*9+h]*w[h];
    dst[i]=tanhf(v);
}
__device__ float window16(int j){return float(.5-.5*cos(0.39269908169872415481*j));}
KERNEL stft(float *dst,const float *x){
    INDEX;
    if(i>=4033*18)return;
    int row=i/18,k=i%9;
    float sum=0;
    for(int j=0;j<16;j++){
        int t=abs(row*4-8+j);
        if(t>=16128)t=32254-t;
        double theta=0.39269908169872415481*k*j;
        sum+=x[t]*window16(j)*float(i%18<9?cos(theta):-sin(theta));
    }
    dst[i]=sum;
}
KERNEL snake(float *dst,const float *x,const float *alpha,U n,U width){
    INDEX;
    if(i>=n)return;
    float a=alpha[i%width],v=x[i],s=sinf(v*a);
    dst[i]=v+s*s/(a+1.e-9f);
}
// ConvTranspose1d stride 8, padding 4. The second stage adds one reflected frame at left.
KERNEL upsample(float *dst,const float *src,const float *bias,U frames,U channels,U reflect){
    INDEX;
    if(i>=(8*frames+reflect)*channels)return;
    int t=abs(int(i/channels)-int(reflect))+4,c=i%channels;
    float s=bias[c];
    for(int j=t/8-1;j<=t/8;j++)if(j>=0 && j<frames)s+=src[(j*channels+c)*16+t-8*j];
    dst[i]=s;
}
KERNEL inverse_frames(float *dst,const float *spec,U rows){
    INDEX;
    if(i>=rows*16)return;
    int j=i%16;spec+=i/16*18;
    float v=0;
    for(int k=0;k<9;k++){
        float mag=fminf(100.f,expf(spec[k])),phase=sinf(spec[9+k]);
        double a=0.39269908169872415481*j*k;
        v+=(k==0||k==8?1.f:2.f)*mag*(cosf(phase)*float(cos(a))-sinf(phase)*float(sin(a)));
    }
    dst[i]=v*window16(j)/16;
}
KERNEL overlap(float *wave,const float *frames,U rows){
    INDEX;
    if(i>=(rows-1)*4)return;
    int t=i+8;float v=0,amp=0;
    for(int j=t/4-3;j<=t/4;j++)if(j>=0 && j<rows){
        int k=t-4*j;float w=window16(k);amp+=w*w;v+=frames[j*16+k];
    }
    wave[i]=fminf(.99f,fmaxf(-.99f,v/amp));
}
KERNEL to_half(unsigned short *dst,const float *x,U n){
    INDEX;
    if(i<n){unsigned short h;asm("cvt.rn.f16.f32 %0, %1;":"=h"(h):"f"(x[i]));dst[i]=h;}
}

#include "attention.cuh"
