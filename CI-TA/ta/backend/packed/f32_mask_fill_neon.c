/* 参考 XNNPACK xx-fill neon_u64。 */
#include <arm_neon.h>
#include <backend/confinfer_mask_backend.h>
void ta_fill_fp32_neon(float *output, size_t count, float value)
{
    const float32x4_t fill = vdupq_n_f32(value);
    for (; count >= 16; count -= 16) {
        vst1q_f32(output,fill); output += 4;
        vst1q_f32(output,fill); output += 4;
        vst1q_f32(output,fill); output += 4;
        vst1q_f32(output,fill); output += 4;
    }
    for (; count >= 4; count -= 4) { vst1q_f32(output,fill); output += 4; }
    if (count & 2) { vst1_f32(output,vget_low_f32(fill)); output += 2; }
    if (count & 1) vst1q_lane_f32(output,fill,0);
}
