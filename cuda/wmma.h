#pragma once

// RDNA 3.5 wave32. Each half wave supplies the same 16 rows of activations
// and weights. Even and odd output tokens are split across the half waves.
using Frag = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
using Quant = signed char __attribute__((ext_vector_type(16)));

template<int Tiles, int Waves>
__global__ void wmma_int8(const signed char *w,const float *s,const B *in,B *out,int cols,int rows,int count) {
    int lane=threadIdx.x%32, wave=threadIdx.x/32;
    int row=blockIdx.x*16+(lane%16);
    Acc sums[Tiles]={};
    for(int k=wave*16;k<cols;k+=16*Waves) {
        int p=row*cols+k;
        float scale=s[p/Group];
        Quant packed_row;
        __builtin_memcpy(&packed_row,w+p,16);
        Frag weights_row;
        #pragma unroll
        for(int j=0;j<16;j++) {
            B value=B(float(packed_row[j])*scale);
            weights_row[j]=__builtin_bit_cast(short,value);
        }
        #pragma unroll
        for(int t=0;t<Tiles;t++) {
            int token=min(count-1,t*16+lane%16);
            Frag input_row;
            __builtin_memcpy(&input_row,in+token*cols+k,sizeof(Frag));
            sums[t]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(input_row,weights_row,sums[t]);
        }
    }
    __shared__ float partial[Waves][Tiles][8][32];
    #pragma unroll
    for(int t=0;t<Tiles;t++)
        for(int j=0;j<8;j++) partial[wave][t][j][lane]=sums[t][j];
    __syncthreads();
    #pragma unroll
    for(int t=0;t<Tiles;t++) {
        for(int j=wave;j<8;j+=Waves) {
            int token=t*16+2*j+lane/16;
            float sum=0;
            #pragma unroll
            for(int i=0;i<Waves;i++) sum+=partial[i][t][j][lane];
            if(token<count) out[token*rows+row]=B(sum);
        }
    }
}

// Larger tiles use two waves to limit register and shared memory pressure.
constexpr int WmmaLimit=96;
template<int Tiles>
static void project_tiles(const signed char *w,const float *s,const B *in,B *out,int cols,int rows,int count) {
    constexpr int Waves=Tiles<=4?8:2;
    wmma_int8<Tiles,Waves><<<rows/16,32*Waves>>>(w,s,in,out,cols,rows,count);
}

static void launch_wmma(const signed char *w,const float *s,const B *in,B *out,int cols,int rows,int count) {
    switch((count+15)/16) {
        case 1: return project_tiles<1>(w,s,in,out,cols,rows,count);
        case 2: return project_tiles<2>(w,s,in,out,cols,rows,count);
        case 3: return project_tiles<3>(w,s,in,out,cols,rows,count);
        case 4: return project_tiles<4>(w,s,in,out,cols,rows,count);
        case 5: return project_tiles<5>(w,s,in,out,cols,rows,count);
        case 6: return project_tiles<6>(w,s,in,out,cols,rows,count);
    }
}
