#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
struct xnn_f32_default_params;
void xnn_f32_vcmul_ukernel__neon_u8(size_t, const float*, const float*, float*,const struct xnn_f32_default_params*);
void ta_rope_cmul_neon(size_t, const float*, const float*, float*);
int main(void) {
    unsigned checks=0;
    for(unsigned n=1;n<=65;++n)for(unsigned variant=0;variant<4;++variant){
        float a[140]={0},b[140]={0},expected[140]={0},actual[140];
        for(unsigned j=0;j<140;++j)actual[j]=4321.0f;
        for(unsigned j=0;j<2*n;++j){a[j]=((int)((j*37+variant*11)%257)-128)/31.0f;b[j]=((int)((j*13+variant*17)%193)-96)/17.0f;}
        xnn_f32_vcmul_ukernel__neon_u8(n*sizeof(float),a,b,expected,NULL);
        ta_rope_cmul_neon(n*sizeof(float),a,b,actual+1);
        if(actual[0]!=4321.0f || actual[2*n+1]!=4321.0f){fprintf(stderr,"output bound n=%u\n",n);return 1;}
        for(unsigned j=0;j<2*n;++j)if(memcmp(&expected[j],&actual[j+1],sizeof(float))){fprintf(stderr,"source mismatch n=%u j=%u %g/%g\n",n,j,expected[j],actual[j+1]);return 2;}
        ++checks;
    }
    printf("[rotary-source] %u ARM NEON source comparisons passed\n",checks);
    return 0;
}
