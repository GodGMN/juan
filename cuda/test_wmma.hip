// Run on gfx1151 with hipcc -O3 --offload-arch=gfx1151 cuda/test_wmma.hip -o /tmp/test-wmma
#include "platform.h"
#include <cstdio>
#include <vector>
#include <random>
constexpr int Group=128;
#include "wmma.h"

#define CHECK(call) do { hipError_t e=(call); if(e!=hipSuccess) { \
    fprintf(stderr,"%d: %s\n",__LINE__,hipGetErrorString(e)); return 1; } } while(0)

int main() {
    constexpr int rows=32;
    std::mt19937 rng(42);
    for(int cols:{1024,2048,2560,3072,4096,5120,9728,17408}) {
        std::vector<signed char> weights(rows*cols);
        std::vector<float> scales(rows*cols/Group);
        std::vector<B> input(WmmaLimit*cols), output((WmmaLimit+1)*rows);
        for(auto &x:weights) x=int(rng()%15)-7;
        for(auto &x:scales) x=(rng()%4+1)*0.25f;
        for(auto &x:input) x=B(float(int(rng()%11)-5));
        signed char *w;
        float *s;
        B *in,*out;
        CHECK(hipMalloc(&w,weights.size()));
        CHECK(hipMalloc(&s,scales.size()*sizeof(float)));
        CHECK(hipMalloc(&in,input.size()*sizeof(B)));
        CHECK(hipMalloc(&out,output.size()*sizeof(B)));
        CHECK(hipMemcpy(w,weights.data(),weights.size(),hipMemcpyHostToDevice));
        CHECK(hipMemcpy(s,scales.data(),scales.size()*sizeof(float),hipMemcpyHostToDevice));
        CHECK(hipMemcpy(in,input.data(),input.size()*sizeof(B),hipMemcpyHostToDevice));
        // The CPU reference is exact for these dyadic operands. WMMA aligns
        // partial products internally and may round a BF16 midpoint either way.
        std::vector<float> expected(WmmaLimit*rows);
        for(int i=0;i<WmmaLimit*rows;i++) {
            float sum=0;
            for(int j=0;j<cols;j++) {
                int p=(i%rows)*cols+j;
                sum+=weights[p]*scales[p/Group]*float(input[(i/rows)*cols+j]);
            }
            expected[i]=sum;
        }
        for(int count=2;count<=WmmaLimit;count++) {
            CHECK(hipMemset(out,0xff,output.size()*sizeof(B)));
            launch_wmma(w,s,in,out,cols,rows,count);
            CHECK(hipGetLastError());
            CHECK(hipMemcpy(output.data(),out,output.size()*sizeof(B),hipMemcpyDeviceToHost));
            for(int i=0;i<(count+1)*rows;i++) {
                float got=float(output[i]);
                bool ok=__builtin_isnan(got);
                if(i<count*rows) {
                    float ref=expected[i];
                    float rounding=fabsf(float(B(ref))-ref);
                    ok=fabsf(got-ref)<=rounding+0.002f;
                }
                if(!ok) {
                    fprintf(stderr,"Mismatch cols=%d count=%d index=%d got=%g expected=%g\n",cols,count,i,float(output[i]),i<count*rows?float(expected[i]):-1.f);
                    return 1;
                }
            }
        }
        CHECK(hipFree(w));
        CHECK(hipFree(s));
        CHECK(hipFree(in));
        CHECK(hipFree(out));
        printf("cols=%d tokens=2..%d passed\n",cols,WmmaLimit);
    }
}
