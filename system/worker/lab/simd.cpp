#include <immintrin.h>
#include <algorithm>
#include <omp.h>
// FP32 order-preserving K loop without fused multiply-add. Column and row tails handled explicitly.
extern "C" void product(const float* a,const float* b,float* c,int m,int k,int n,int threads){
#pragma omp parallel for schedule(static) num_threads(threads)
 for(int row=0;row<m;row+=6) {
   int end=std::min(row+6,m);
   for(int j=0;j<n;j+=32){
     __mmask16 lo=(n-j>=16)?65535:((1u<<(n-j))-1);
     __mmask16 hi=(n-j>=32)?65535:(n-j>16?(1u<<(n-j-16))-1:0);
     __m512 x[6]={},y[6]={};
     for(int t=0;t<k;t++){
       auto l=_mm512_maskz_loadu_ps(lo,b+(long)t*n+j);
       auto h=hi?_mm512_maskz_loadu_ps(hi,b+(long)t*n+j+16):_mm512_setzero_ps();
       for(int r=0;r<end-row;r++){
         auto v=_mm512_set1_ps(a[(long)(row+r)*k+t]);
         x[r]=_mm512_add_ps(x[r],_mm512_mul_ps(v,l));
         y[r]=_mm512_add_ps(y[r],_mm512_mul_ps(v,h));
       }
     }
     for(int r=0;r<end-row;r++){
       _mm512_mask_storeu_ps(c+(long)(row+r)*n+j,lo,x[r]);
       if(hi)_mm512_mask_storeu_ps(c+(long)(row+r)*n+j+16,hi,y[r]);
     }
   }
 }
}

