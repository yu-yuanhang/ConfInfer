#ifndef CONFINFER_EMBEDDING_PLAN_H
#define CONFINFER_EMBEDDING_PLAN_H
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
static inline bool confinfer_embedding_shape(uint32_t rank,const uint32_t *indices,
    uint32_t rows,uint32_t width,uint32_t *count)
{
    uint64_t n=1;
    if(!rank || rank>=6 || !indices || !rows || !width || !count ||
       (uint64_t)rows*width>UINT32_MAX/4U) return false;
    for(uint32_t i=0;i<rank;++i) {
        if(!indices[i] || indices[i]>UINT32_MAX/4U/n) return false;
        n*=indices[i];
    }
    if(n*width>UINT32_MAX/4U) return false;
    *count=(uint32_t)n;return true;
}
/* 参考 ggml get_rows_f32 / ggml_vec_cpy_f32。 */
static inline bool confinfer_embedding_copy(const int32_t *indices,const float *table,
    float *output,uint32_t rows,uint32_t width,uint32_t begin,uint32_t count)
{
    for(uint32_t i=begin;i<begin+count;++i) {
        const int32_t row=indices[i];
        if(row<0 || (uint32_t)row>=rows) return false;
        const float *source=table+(size_t)(uint32_t)row*width;
        float *target=output+(size_t)i*width;
        for(uint32_t j=0;j<width;++j) target[j]=source[j];
    }
    return true;
}
#endif
