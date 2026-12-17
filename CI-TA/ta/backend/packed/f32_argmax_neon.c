#include <arm_neon.h>
#include <stdint.h>
#include <stddef.h>
/* 参考 XNNPACK f32-rmax neon u16 acc4；ggml argmax 并列取最后索引。 */
int32_t ta_argmax_neon(const float *x, uint32_t n)
{
    const float *p=x;uint32_t left=n;
    float32x4_t a=vdupq_n_f32(-__builtin_inff()),b=a,c=a,d=a;
    for(;left>=16;left-=16,p+=16){a=vmaxq_f32(a,vld1q_f32(p));b=vmaxq_f32(b,vld1q_f32(p+4));c=vmaxq_f32(c,vld1q_f32(p+8));d=vmaxq_f32(d,vld1q_f32(p+12));}
    a=vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(c,d));
    for(;left>=4;left-=4,p+=4)a=vmaxq_f32(a,vld1q_f32(p));
    float32x2_t v=vmax_f32(vget_low_f32(a),vget_high_f32(a));
    if(left&2U){v=vmax_f32(v,vld1_f32(p));p+=2;}
    v=vpmax_f32(v,v);if(left&1U)v=vmax_f32(v,vld1_dup_f32(p));
    const float maximum=vget_lane_f32(v,0);
    for(uint32_t j=n;j>0;--j)if(x[j-1]==maximum)return (int32_t)(j-1);
    return 0;
}
