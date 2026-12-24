#include <cmath>
#include <algorithm>
static inline float formula(float v){return expf(v);}
extern "C" void apply(const float* __restrict a,float* __restrict b,long n,long width){
#pragma omp parallel for num_threads(4) schedule(static,16)
for(long i=0;i<n;i+=width){
const float* x=a+i;float* y=b+i;float m=x[0],s=0;
#pragma omp simd reduction(max:m)
for(long j=0;j<width;++j)m=std::max(m,x[j]);
#pragma omp simd reduction(+:s)
for(long j=0;j<width;++j){float e=formula(x[j]-m);s+=e;}
#pragma omp simd
for(long j=0;j<width;++j)y[j]=formula(x[j]-m)/s;
}
}
