#include <cmath>
#include <algorithm>
static inline float formula(float v){return (1.0f/((1.0f+(expf(-(v))))));}
extern "C" void apply(const float* __restrict a,float* __restrict b,long n,long width){
#pragma omp parallel for num_threads(6) schedule(dynamic,16)
for(long k=0;k<n;k+=2048){
#pragma omp simd
for(long j=k;j<std::min(n,k+2048);++j)b[j]=formula(a[j]);
}
}
