#include <cmath>
#include <algorithm>
static inline float formula(float v){return (v/((1.0f+(expf(-(v))))));}
extern "C" void apply(const float* __restrict a,float* __restrict b,long n,long width,long pitch){
#pragma omp parallel for num_threads(4) schedule(dynamic,16)
for(long i=0;i<n;i+=width){
const float* x=a+(i/width)*pitch;
#pragma omp simd
for(long j=0;j<width;++j)b[i+j]=formula(x[j]);
}
}
