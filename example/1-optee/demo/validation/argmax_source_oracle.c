#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <math.h>
int32_t ta_argmax_neon(const float*,uint32_t);
void xnn_f32_rmax_ukernel__neon_u16_acc4(size_t,const float*,float*,const void*);
int main(void){
    float storage[520];unsigned count=0;
    for(uint32_t offset=0;offset<4;++offset)for(uint32_t n=1;n<=513;++n)for(uint32_t pattern=0;pattern<4;++pattern){
        float *x=storage+offset;
        for(uint32_t j=0;j<n;++j)x[j]=pattern==0?-3.0f:pattern==1?(j%2?0.0f:-0.0f):(float)((int)((j*17U+pattern*13U)%31U)-15)*0.125f;
        float max=-INFINITY;int32_t expected=0;
        for(uint32_t j=0;j<n;++j){if(x[j]>max)max=x[j];if(x[j]==max)expected=(int32_t)j;}
        float upstream=-INFINITY;xnn_f32_rmax_ukernel__neon_u16_acc4(n*4,x,&upstream,NULL);
        const int32_t actual=ta_argmax_neon(x,n);
        if(upstream!=max || actual!=expected){fprintf(stderr,"argmax mismatch n=%u offset=%u pattern=%u got=%d expected=%d\n",n,offset,pattern,actual,expected);return 1;}
        ++count;
    }
    printf("[argmax-source] %u ARM NEON source and last-tie comparisons passed\n",count);return 0;
}
