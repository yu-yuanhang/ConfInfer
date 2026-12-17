#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <backend/confinfer_mask_backend.h>
void xnn_xx_fill_ukernel__neon_u64(size_t,size_t,void*,size_t,uint32_t);
int main(void) {
    uint32_t actual[272],expected[272];unsigned checks=0;
    for(size_t offset=0;offset<4;++offset)for(size_t count=0;count<=257;++count){
        for(size_t i=0;i<272;++i)actual[i]=expected[i]=0x3f012345U;
        ta_mask_fill_negative_infinity((float*)(actual+offset),count);
        if(count)xnn_xx_fill_ukernel__neon_u64(1,count*4,expected+offset,count*4,0xff800000U);
        if(memcmp(actual,expected,sizeof(actual))){fprintf(stderr,"fill mismatch offset=%zu count=%zu\n",offset,count);return 1;}
        ++checks;
    }
    printf("[mask-fill-source] %u ARM NEON source comparisons passed\n",checks);
    return 0;
}
