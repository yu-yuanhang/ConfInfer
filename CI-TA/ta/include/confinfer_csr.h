#ifndef CONFINFER_CSR_H
#define CONFINFER_CSR_H
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
static inline uint32_t confinfer_csr_packed_bytes(uint32_t rows,uint32_t edges)
{
    uint64_t bytes=((uint64_t)rows+2ULL*edges+5U)*4U;
    return rows && edges && bytes<=UINT32_MAX ? (uint32_t)bytes:0;
}
static inline bool confinfer_csr_indices(const int32_t *rp,const int32_t *col,
    uint32_t rows,uint32_t sources,uint32_t edges,uint32_t features)
{
    if(!rp || !col || !rows || !sources || !edges || !features ||
       rows>=INT32_MAX || edges>INT32_MAX ||
       (uint64_t)sources*features>INT32_MAX/4U || rp[0]!=0 || rp[rows]!=(int32_t)edges)return false;
    for(uint32_t r=0;r<rows;++r)
        if(rp[r]<0 || rp[r+1]<rp[r] || (uint32_t)rp[r+1]>edges)return false;
    for(uint32_t j=0;j<edges;++j)if(col[j]<0 || (uint32_t)col[j]>=sources)return false;
    return true;
}
/* 参考 DGL SpMMSumCsrNaive：目标行、边、特征的累加次序。 */
static inline void confinfer_csr_reference(const int32_t *rp,const int32_t *col,
    const float *w,const float *x,float *y,uint32_t features,uint32_t begin,uint32_t count)
{
    for(uint32_t r=begin;r<begin+count;++r){
        float *out=y+(size_t)r*features;
        for(uint32_t f=0;f<features;++f)out[f]=0;
        for(int32_t j=rp[r];j<rp[r+1];++j){
            const float *in=x+(size_t)col[j]*features;
            for(uint32_t f=0;f<features;++f)out[f]+=w[j]*in[f];
        }
    }
}
#endif
