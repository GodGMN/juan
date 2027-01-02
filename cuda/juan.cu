#include "platform.h"
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>


using U = uint64_t;
constexpr int D=128, K=1024, V=151936, N=4096;
#if defined(JUAN_NANO)
constexpr int W=1024, Q=2048, H=3072, L=28;
constexpr float Theta=1000000.f;
#elif defined(JUAN_14B)
constexpr int W=5120, Q=5120, H=17408, L=40;
constexpr float Theta=1000000.f;
#else
constexpr int W=2560, Q=4096, H=9728, L=36;
constexpr float Theta=5000000.f;
#endif
constexpr int Heads=Q/D, Prefix=64, Tile=512;
static int active_bank[L];
static B *x,*a,*q,*keys,*values,*mix,*tmp,*gate,*up;
static float *scores;
static U *tokens, generation;
constexpr int MaxBatch=8;
// Endpoints are exclusive, relative to x. The workspace lock protects this layout.
struct Branches {
    int count, shared, ends[MaxBatch];
};
static Branches branches;
static char *weights;
static Blas handle;
static std::mutex lock;
static bool compact, int4_mode;
static signed char *packed;
static float *scales;
static B *scratch;
static size_t base;
constexpr int Group=128;

__global__ void pack(const B *src,signed char *dst,float *scale,bool four) {
    __shared__ float maxima[Group];
    int j=threadIdx.x,i=blockIdx.x*Group+j;
    float val=float(src[i]);
    maxima[j]=fabsf(val);
    __syncthreads();
    for(int d=Group/2;d;d/=2) {
        if(j<d) maxima[j]=fmaxf(maxima[j],maxima[j+d]);
        __syncthreads();
    }
    float s=maxima[0]/(four?7.f:127.f);
    if(!j) scale[blockIdx.x]=s;
    int quant=s==0?0:__float2int_rn(val/s);
    if(!four) { dst[i]=quant; return; }
#ifdef __HIP_PLATFORM_AMD__
    int other=__shfl_xor(quant,1);
#else
    int other=__shfl_xor_sync(0xffffffff,quant,1);
#endif
    if(!(i&1)) dst[i/2]=(quant&15)|((other&15)<<4);
}

__device__ int read_quant(const signed char *src,U i,bool four) {
    if(!four) return src[i];
    int nibble=(src[i/2]>>((i&1)*4))&15;
    return (nibble^8)-8;
}

__global__ void unpack(const signed char *src,const float *scale,B *dst,U start,bool four) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    dst[i]=B(float(read_quant(src,start+i,four))*scale[(start+i)/Group]);
}

__global__ void gather(B *out,const U *ids,const signed char *src,const float *scale,U start,bool four) {
    for(int j=threadIdx.x;j<W;j+=blockDim.x) {
        U i=start+ids[blockIdx.x]*W+j;
        out[blockIdx.x*W+j]=B(float(read_quant(src,i,four))*scale[i/Group]);
    }
}

static B *weight(U offset,int elements) {
    if(!compact) return reinterpret_cast<B*>(weights+offset);
    unpack<<<elements/Group,Group>>>(packed,scales,scratch,(offset-base)/2,int4_mode);
    return scratch;
}

__device__ float total(float f) {
    __shared__ float warp[8];
    int i=threadIdx.x;
    for(int d=16;d;d/=2) f+=SHUFFLE(f,d);
    if(!(i%32)) warp[i/32]=f;
    __syncthreads();
    f=i<blockDim.x/32?warp[i]:0;
    for(int d=16;d;d/=2) f+=SHUFFLE(f,d);
    if(!i) warp[0]=f;
    __syncthreads();
    return warp[0];
}

__global__ void embed(B *out,const U *ids,const B *table) {
    for(int j=threadIdx.x;j<W;j+=blockDim.x) out[blockIdx.x*W+j]=table[ids[blockIdx.x]*W+j];
}

__global__ void norm(B *out,const B *in,const B *scale,const B *residual) {
    int pos=blockIdx.x*W;
    float sum=0;
    for(int j=threadIdx.x;j<W;j+=blockDim.x) {
        float f=float(in[pos+j])+(residual?float(residual[pos+j]):0.f);
        sum+=f*f;
    }
    float inv=rsqrtf(total(sum)/W+1e-6f);
    for(int j=threadIdx.x;j<W;j+=blockDim.x) {
        float f=float(in[pos+j])+(residual?float(residual[pos+j]):0.f);
        out[pos+j]=B(f*inv*float(scale[j]));
    }
}

__global__ void add(B *dst,const B *src,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) dst[i]=B(float(dst[i])+float(src[i]));
}

// Skip all sibling suffixes between the common prefix and this branch.
__device__ int sibling_tokens(Branches b,int pos) {
    if(b.count<2 || pos<b.ends[0]) return 0;
    int i=1;
    while(i<b.count && pos>=b.ends[i]) ++i;
    return b.ends[i-1]-b.shared;
}

__global__ void rope(B *data,const B *scale,int heads,int past,Branches b) {
    int j=threadIdx.x;
    B *p=data+blockIdx.x*D;
    float l=float(p[j]), r=float(p[j+64]);
    float inv=rsqrtf(total(l*l+r*r)/D+1e-6f);
    l*=inv*float(scale[j]); r*=inv*float(scale[j+64]);
    float sn,cs;
    sincosf((past+int(blockIdx.x)/heads-sibling_tokens(b,blockIdx.x/heads))*powf(Theta,-float(j)/64),&sn,&cs);
    p[j]=B(l*cs-r*sn); p[j+64]=B(r*cs+l*sn);
}

__global__ void attention(B *out,const B *query,const B *k,const B *v,int past,Branches b) {
    int j=threadIdx.x, row=blockIdx.x, head=row%Heads, end=past+row/Heads+1;
    int gap=sibling_tokens(b,row/Heads);
    end-=gap;
    int group=(head/(Heads/8))*D;
    __shared__ float dots[N], reduce[128];
    float maximum=-INFINITY;
    for(int t=j/32;t<end;t+=4) {
        float dot=0;
        #pragma unroll
        for(int d=j%32;d<D;d+=32) dot+=float(query[row*D+d])*float(k[(t+(t>=past+b.shared?gap:0))*K+group+d]);
        for(int d=16;d;d/=2) dot+=SHUFFLE(dot,d);
        if(!(j%32)) dots[t]=dot*0.08838834765f;
    }
    __syncthreads();
    for(int t=j;t<end;t+=128) maximum=fmaxf(maximum,dots[t]);
    reduce[j]=maximum;
    __syncthreads();
    for(int d=64;d;d/=2) {
        if(j<d) reduce[j]=fmaxf(reduce[j],reduce[j+d]);
        __syncthreads();
    }
    float sum=0;
    for(int t=j;t<end;t+=128) {
        float e=expf(dots[t]-reduce[0]);
        dots[t]=e;
        sum+=e;
    }
    float inv=1.f/total(sum);
    float acc=0;
    for(int t=0;t<end;t++) acc+=dots[t]*float(v[(t+(t>=past+b.shared?gap:0))*K+group+j]);
    out[row*D+j]=B(acc*inv);
}

__global__ void swiglu(B *g,const B *u,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        float z=float(g[i]);
        g[i]=B(z*float(u[i])/(1.f+expf(-z)));
    }
}

#ifdef __HIP_PLATFORM_AMD__
#include "wmma.h"
#else
__device__ unsigned pair_bf16(const signed char *w,float s) {
    auto v=__floats2bfloat162_rn(float(w[0])*s,float(w[1])*s);
    unsigned bits; memcpy(&bits,&v,sizeof(bits)); return bits;
}

template<int Tiles>
__global__ void small_gemm(const signed char *w,const float *s,const B *in,B *out,int cols,int rows,int count) {
    constexpr int Warps=4;
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int row=blockIdx.x*16+lane/4;
    float acc[Tiles][4]={};
    for(int k=warp*16+lane%4*2;k<cols;k+=16*Warps) {
        int p=row*cols+k, r=p+8*cols;
        float a=s[p/128], b=s[r/128];
        unsigned a0=pair_bf16(w+p,a), a1=pair_bf16(w+r,b);
        unsigned a2=pair_bf16(w+p+8,a), a3=pair_bf16(w+r+8,b);
        #pragma unroll
        for(int t=0;t<Tiles;t++) {
            int token=min(count-1,t*8+lane/4);
            const unsigned *src=reinterpret_cast<const unsigned*>(in+token*cols+k);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(acc[t][0]),"+f"(acc[t][1]),"+f"(acc[t][2]),"+f"(acc[t][3])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(src[0]),"r"(src[4]));
        }
    }
    __shared__ float partial[Warps][Tiles][4][32];
    #pragma unroll
    for(int t=0;t<Tiles;t++)
        for(int j=0;j<4;j++) partial[warp][t][j][lane]=acc[t][j];
    __syncthreads();
    #pragma unroll
    for(int t=0;t<Tiles;t++) {
        int token=t*8+lane%4*2+warp%2;
        float value=0;
        #pragma unroll
        for(int i=0;i<Warps;i++) value+=partial[i][t][warp][lane];
        if(token<count) out[token*rows+row+8*(warp/2)]=B(value);
    }
}

#endif

template<typename T>
__global__ void gemv(const signed char *w,const float *scale,const B *input,T *output,int cols,bool four) {
    int row=blockIdx.x;
    float sum=0;
    for(int i=threadIdx.x*4;i<cols;i+=blockDim.x*4) {
        int p=row*cols+i;
        char4 vals;
        if(four) vals=make_char4(read_quant(w,p,true),read_quant(w,p+1,true),read_quant(w,p+2,true),read_quant(w,p+3,true));
        else vals=*reinterpret_cast<const char4*>(w+p);
        float s=scale[p/128];
        sum+=s*(vals.x*float(input[i])+vals.y*float(input[i+1])+vals.z*float(input[i+2])+vals.w*float(input[i+3]));
    }
    float result=total(sum);
    if(!threadIdx.x) output[row]=T(result);
}

static int linear(U off,const B *input,void *output,int cols,int rows,int count,bool fp32=false) {
    int limit=1;
#ifdef __HIP_PLATFORM_AMD__
    if(!int4_mode) limit=WmmaLimit;
    if(branches.count && compact && !int4_mode && count>limit && count<=224 && (off-base)%256==0) {
        // Beyond short groups, repeated weight reads cost more than one rocBLAS call.
        int chunks=(count+79)/80;
        int tile=(count+chunks-1)/chunks;
        for(int i=0;i<count;i+=tile) {
            launch_wmma(packed+(off-base)/2,scales+(off-base)/256,input+i*cols,
                        static_cast<B*>(output)+i*rows,cols,rows,std::min(tile,count-i));
        }
        return cudaGetLastError();
    }
#else
    if(!int4_mode) limit=32;
#endif
    if(compact && count<=limit && (off-base)%256==0) {
        const signed char *w=packed+(off-base)/(int4_mode?4:2);
        const float *s=scales+(off-base)/256;
        if(count==1) {
            if(fp32) gemv<<<rows,128>>>(w,s,input,static_cast<float*>(output),cols,int4_mode);
            else gemv<<<rows,128>>>(w,s,input,static_cast<B*>(output),cols,int4_mode);
        }
#ifdef __HIP_PLATFORM_AMD__
        else launch_wmma(w,s,input,static_cast<B*>(output),cols,rows,count);
#else
        else if(count<=16) {
            small_gemm<2><<<rows/16,128>>>(w,s,input,static_cast<B*>(output),cols,rows,count);
        } else {
            small_gemm<4><<<rows/16,128>>>(w,s,input,static_cast<B*>(output),cols,rows,count);
        }
#endif
        return cudaGetLastError();
    }
    const float alpha=1,beta=0;
#ifdef __HIP_PLATFORM_AMD__
    auto type=fp32?rocblas_datatype_f32_r:rocblas_datatype_bf16_r;
    return rocblas_gemm_ex(handle,rocblas_operation_transpose,rocblas_operation_none,rows,count,cols,&alpha,
        weight(off,cols*rows),rocblas_datatype_bf16_r,cols,input,rocblas_datatype_bf16_r,cols,
        &beta,output,type,rows,output,type,rows,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0);
#else
    return cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,count,cols,&alpha,
        weight(off,cols*rows),CUDA_R_16BF,cols,input,CUDA_R_16BF,cols,&beta,output,
        fp32?CUDA_R_32F:CUDA_R_16BF,rows,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#endif
}

#define CHECK(expr) do { int rc=(expr); if(rc){fprintf(stderr,"Juan GPU line %d failed (%d)\n",__LINE__,rc);return rc;} } while(0)
static int initialize(const char *data,size_t bytes) {
    CHECK(cudaSetDevice(0));
#ifdef __HIP_PLATFORM_AMD__
    hipDeviceProp_t device{};
    CHECK(hipGetDeviceProperties(&device,0));
    if((strncmp(device.gcnArchName,"gfx1151",7) && strncmp(device.gcnArchName,"gfx1100",7)) || device.warpSize!=32) return -1;
#else
    cudaDeviceProp device{};
    CHECK(cudaGetDeviceProperties(&device,0));
    if(device.major*10+device.minor<89) return -1;
#endif
    const char *mode=getenv("JUAN_GPU_WEIGHTS");
    if(!mode) mode=getenv("JUAN_CUDA_WEIGHTS");
#ifdef JUAN_NANO
    if(!mode || !strcmp(mode,"auto")) mode="bf16";
    if(!strcmp(mode,"int4")) {
        fprintf(stderr,"Juan Nano requires JUAN_GPU_WEIGHTS=int8 or bf16\n");
        return -1;
    }
#elif defined(JUAN_14B)
    if(!mode) mode="int4";
    else if(!strcmp(mode,"auto")) mode="int8";
#else
    if(!mode) mode="bf16";
    else if(!strcmp(mode,"auto")) mode="int8";
#endif
    if(strcmp(mode,"int8") && strcmp(mode,"bf16") && strcmp(mode,"int4")) return -1;
    CHECK(cublasCreate(&handle));
    int4_mode=!strcmp(mode,"int4");
    compact=int4_mode || !strcmp(mode,"int8");
    if(compact) {
        U header;
        memcpy(&header,data,8);
        base=header+8;
        if(base>=bytes || (bytes-base)%(2*Group)) return -1;
        size_t count=(bytes-base)/2;
        constexpr int Chunk=W*H;
        CHECK(cudaMalloc(&scratch,Chunk*sizeof(B)));
        CHECK(cudaMalloc(&packed,int4_mode?count/2:count));
        CHECK(cudaMalloc(&scales,count/Group*sizeof(float)));
        for(size_t p=0;p<count;p+=Chunk) {
            int n=std::min<size_t>(Chunk,count-p);
            CHECK(cudaMemcpy(scratch,data+base+2*p,n*sizeof(B),cudaMemcpyHostToDevice));
            pack<<<n/Group,Group>>>(scratch,packed+p/(int4_mode?2:1),scales+p/Group,int4_mode);
        }
    } else {
        CHECK(cudaMalloc(&weights,bytes));
        CHECK(cudaMemcpy(weights,data,bytes,cudaMemcpyHostToDevice));
    }
    fprintf(stderr,"Juan GPU weights: %s\n",int4_mode?"INT4 group 128":compact?"INT8 group 128":"BF16");

    CHECK(cudaMalloc(&tokens,N*sizeof(U)));
    CHECK(cudaMalloc(&scores,MaxBatch*V*sizeof(float)));
    for(auto ptr:{&x,&a,&tmp}) CHECK(cudaMalloc(ptr,N*W*sizeof(B)));
    for(auto ptr:{&q,&mix}) CHECK(cudaMalloc(ptr,N*Q*sizeof(B)));
    for(auto ptr:{&gate,&up}) CHECK(cudaMalloc(ptr,Tile*H*sizeof(B)));
    for(auto ptr:{&keys,&values}) CHECK(cudaMalloc(ptr,1ULL*L*(N+2*Prefix)*K*sizeof(B)));
    return 0;
}

extern "C" int juan_init(const char *data,size_t bytes) {
    int rc=initialize(data,bytes);
    if(rc) {
        if(handle) cublasDestroy(handle);
        for(B *ptr:{x,a,tmp,q,mix,gate,up,keys,values,scratch}) if(ptr) cudaFree(ptr);
        if(weights) cudaFree(weights);
        if(scales) cudaFree(scales);
        if(packed) cudaFree(packed);
        if(tokens) cudaFree(tokens);
        if(scores) cudaFree(scores);
    }
    return rc;
}

extern "C" U juan_start(const U *ids,size_t n,U off,U previous,U skip,U *used) {
    lock.lock();
    branches={};
    *used=previous && previous==generation?skip:0;
    n-=*used;
    if(cudaMemcpy(tokens,ids+*used,n*sizeof(U),cudaMemcpyHostToDevice)) { lock.unlock(); return 0; }
    if(compact) gather<<<n,256>>>(x,tokens,packed,scales,(off-base)/2,int4_mode);
    else embed<<<n,256>>>(x,tokens,weight(off,V*W));
    return ++generation;
}

extern "C" int juan_branches(const U *layout,size_t len,U n) {
    if(len<3 || len>MaxBatch+1 || layout[0]>=n || layout[len-1]!=n || n>N) return -1;
    for(size_t i=1;i<len;++i) {
        if(layout[i]<=layout[i-1]) return -1;
        branches.ends[i-1]=layout[i];
    }
    branches.count=len-1;
    branches.shared=layout[0];
    return 0;
}

extern "C" void juan_unlock() { lock.unlock(); }

extern "C" int juan_block(const U *w,size_t len,U layer,U bank,U past,U count,U warm) {
    if(len!=11 || layer>=L || bank>1 || !count || past+count>N) return -1;
    int n=count, offset=layer*(N+2*Prefix)*K;
    B *k=keys+offset, *v=values+offset;
    // Only the two immutable system prefixes need separate storage.
    // The generation check under the workspace lock protects the shared suffix.
    int save=(N+bank*Prefix)*K;
    if(warm) {
        if(past || count>Prefix) return -1;
    } else if(active_bank[layer]!=int(bank)) {
        for(B *p:{k,v}) CHECK(cudaMemcpyAsync(p,p+save,Prefix*K*sizeof(B),cudaMemcpyDeviceToDevice));
        active_bank[layer]=bank;
    }
    norm<<<n,256>>>(a,x,weight(w[0],W),nullptr);
    CHECK(linear(w[3],a,k+past*K,W,K,n));
    CHECK(linear(w[4],a,v+past*K,W,K,n));
    rope<<<n*8,64>>>(k+past*K,weight(w[7],D),8,past,branches);
    if(warm) {
        for(B *p:{k,v}) CHECK(cudaMemcpyAsync(p+save,p,count*K*sizeof(B),cudaMemcpyDeviceToDevice));
        active_bank[layer]=bank;
        if(layer==L-1) return cudaGetLastError();
    }
    int skip=layer==L-1 && !branches.count?n-1:0;
    n-=skip;
    B *res=x+skip*W;
    CHECK(linear(w[2],a+skip*W,q,W,Q,n));
    rope<<<n*Heads,64>>>(q,weight(w[6],D),Heads,past+skip,branches);
    attention<<<n*Heads,128>>>(mix,q,k,v,past+skip,branches);
    CHECK(linear(w[5],mix,tmp,Q,W,n));
    add<<<n*W/256,256>>>(res,tmp,n*W);
    norm<<<n,256>>>(a,res,weight(w[1],W),nullptr);
    for(int i=0;i<n;i+=Tile) {
        int rows=std::min(n-i,Tile);
        CHECK(linear(w[8],a+i*W,gate,W,H,rows));
        CHECK(linear(w[9],a+i*W,up,W,H,rows));
        swiglu<<<rows*H/256,256>>>(gate,up,rows*H);
        CHECK(linear(w[10],gate,tmp+i*W,H,W,rows));
    }
    add<<<n*W/256,256>>>(res,tmp,n*W);
    return cudaGetLastError();
}

// Read each packed output weight once for all questions in this request.
template<int Rows>
__global__ void score_batch(const signed char *w,const float *scale,const B *in,float *out,int count,bool four) {
    int row=blockIdx.x;
    float sums[Rows]={};
    for(int i=threadIdx.x*4;i<W;i+=blockDim.x*4) {
        int p=row*W+i;
        char4 vals;
        if(four) vals=make_char4(read_quant(w,p,true),read_quant(w,p+1,true),read_quant(w,p+2,true),read_quant(w,p+3,true));
        else vals=*reinterpret_cast<const char4*>(w+p);
        float s=scale[p/Group];
        #pragma unroll
        for(int r=0;r<Rows;r++) {
            const B *v=in+r*W+i;
            if(r<count) sums[r]+=s*(vals.x*float(v[0])+vals.y*float(v[1])+vals.z*float(v[2])+vals.w*float(v[3]));
        }
    }
    for(int r=0;r<count;r++) {
        float sum=total(sums[r]);
        if(!threadIdx.x) out[r*V+row]=sum;
        __syncthreads();
    }
}

extern "C" int juan_finish(U norm_off,U head,U count,float *out,size_t len) {
    if(!len) return cudaDeviceSynchronize();
    int batch=branches.count?branches.count:1;
    if(len!=batch*V) return -1;
    const B *scale=weight(norm_off,W);
    for(int r=0;r<batch;r++) {
        int last=branches.count?branches.ends[r]-1:count-1;
        norm<<<1,256>>>(a+r*W,x+last*W,scale,nullptr);
    }
    if(batch>1 && compact && (head-base)%256==0) {
        const signed char *w=packed+(head-base)/(int4_mode?4:2);
        const float *s=scales+(head-base)/256;
        if(batch<=4) score_batch<4><<<V,128>>>(w,s,a,scores,batch,int4_mode);
        else score_batch<8><<<V,128>>>(w,s,a,scores,batch,int4_mode);
        CHECK(cudaGetLastError());
    } else if(batch>1 && !compact) {
        CHECK(linear(head,a,scores,W,V,batch,true));
    } else {
        for(int r=0;r<batch;r++) {
            for(int i=0;i<V;i+=H) {
                CHECK(linear(head+2ULL*i*W,a+r*W,scores+r*V+i,W,std::min(H,V-i),1,true));
            }
        }
    }
    return cudaMemcpy(out,scores,len*sizeof(float),cudaMemcpyDeviceToHost);
}
