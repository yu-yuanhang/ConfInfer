#ifndef CONFINFER_SEQUENCE_H
#define CONFINFER_SEQUENCE_H
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <confinfer_protocol.h>
typedef struct {
    void *ptr;
    uint32_t dtype, rank, dims[6], count, bytes;
} confinfer_sequence_tensor_t;
static inline bool sequence_tensor(const confinfer_sequence_tensor_t *x, uint32_t dtype, uint32_t rank)
{
    if (!x || x->dtype != dtype || x->rank != rank || !rank || rank > 6) return false;
    uint64_t n = 1;
    for (uint32_t d=0; d<rank; ++d) {
        if (!x->dims[d] || n > UINT32_MAX/4U/x->dims[d]) return false;
        n *= x->dims[d];
    }
    return n == x->count && n*4U == x->bytes;
}
static inline bool sequence_disjoint(const confinfer_sequence_tensor_t *a, const confinfer_sequence_tensor_t *b)
{
    if (!a->ptr || !b->ptr) return true;
    return (uintptr_t)a->ptr <= UINTPTR_MAX-a->bytes && (uintptr_t)b->ptr <= UINTPTR_MAX-b->bytes &&
        ((uintptr_t)a->ptr+a->bytes <= (uintptr_t)b->ptr || (uintptr_t)b->ptr+b->bytes <= (uintptr_t)a->ptr);
}
static inline bool sequence_contract(uint32_t kind, const confinfer_sequence_tensor_t *x, uint32_t ni,
    const confinfer_sequence_tensor_t *y, uint32_t no, const confinfer_sequence_tensor_t *state, uint32_t capacity, uint32_t *rows)
{
    const uint32_t f=CONFINFER_DTYPE_FP32, i=CONFINFER_DTYPE_INT32;
    *rows=1;
    if (kind == CONFINFER_LAYER_SEQUENCE_START) {
        if (ni!=2 || no!=3 || !sequence_tensor(x,i,1) || !sequence_tensor(x+1,i,1) || x[1].count!=1 ||
            !sequence_tensor(state,i,1) || state->count!=3 || !capacity || capacity>INT32_MAX ||
            !sequence_tensor(y,i,1) || !sequence_tensor(y+1,i,1) || !sequence_tensor(y+2,i,1) ||
            y[0].count!=x[0].count || y[1].count!=x[0].count || y[2].count!=1 || x[0].count>capacity) return false;
    } else if (kind == CONFINFER_LAYER_CACHE_ROWS) {
        if (ni!=3 || no!=1 || !sequence_tensor(x,f,3) || !sequence_tensor(x+1,i,1) || !sequence_tensor(x+2,i,1) ||
            !sequence_tensor(state,f,3) || !sequence_tensor(y,f,3) || x[1].count!=x[0].dims[0] || x[2].count!=1 ||
            x[0].dims[1]!=state->dims[0] || x[0].dims[2]!=state->dims[2] || state->dims[1]>INT32_MAX ||
            y->count!=state->count) return false;
        for(uint32_t d=0;d<3;++d) if(y->dims[d]!=state->dims[d])return false;
        *rows=state->dims[0];
    } else if (kind == CONFINFER_LAYER_ARGMAX) {
        if (ni!=1 || no!=1 || state || !sequence_tensor(x,f,2) || !sequence_tensor(y,i,1) ||
            x->dims[1]>INT32_MAX || y->count!=x->dims[0])return false;
        *rows=x->dims[0];
    } else if (kind == CONFINFER_LAYER_SEQUENCE_COMMIT) {
        if (ni!=2 || no!=1 || !sequence_tensor(x,i,1) || !sequence_tensor(x+1,i,1) || x[0].count!=1 || x[1].count!=1 ||
            !sequence_tensor(y,i,1) || y->count!=1 || !sequence_tensor(state,i,1) || state->count!=3 || !capacity || capacity>INT32_MAX) return false;
    } else return false;
    for(uint32_t o=0;o<no;++o) {
        for(uint32_t in=0;in<ni;++in) if(!sequence_disjoint(y+o,x+in))return false;
        for(uint32_t j=0;j<o;++j) if(!sequence_disjoint(y+o,y+j))return false;
        if(state && !sequence_disjoint(y+o,state))return false;
    }
    if(state) for(uint32_t in=0;in<ni;++in) if(!sequence_disjoint(state,x+in))return false;
    return true;
}
static inline bool sequence_run(uint32_t kind, const confinfer_sequence_tensor_t *x,
    const confinfer_sequence_tensor_t *y, const confinfer_sequence_tensor_t *state,
    uint32_t begin, uint32_t count, bool copy, uint32_t capacity)
{
    if(kind==CONFINFER_LAYER_SEQUENCE_START) {
        int32_t *s=(int32_t*)state->ptr;const int32_t reset=*(const int32_t*)x[1].ptr;
        const uint32_t n=x->count,cap=capacity;
        if(reset!=0 && reset!=1)return false;
        const int32_t committed=s[0],pending=s[1],previous=s[2];
        if(!reset && (committed<1 || (uint32_t)committed>=cap || pending!=0 || n!=1 || previous<0))return false;
        const uint32_t start=reset?0U:(uint32_t)committed;
        if(n>cap-start)return false;
        if(reset) { s[0]=0;s[1]=0;s[2]=0; }
        for(uint32_t j=0;j<n;++j) {
            ((int32_t*)y[0].ptr)[j]=reset?((const int32_t*)x[0].ptr)[j]:previous;
            ((int32_t*)y[1].ptr)[j]=(int32_t)(start+j);
        }
        s[1]=(int32_t)(start+n);*(int32_t*)y[2].ptr=s[1];return true;
    }
    if(kind==CONFINFER_LAYER_SEQUENCE_COMMIT) {
        int32_t *s=(int32_t*)state->ptr;const int32_t token=*(const int32_t*)x[0].ptr, valid=*(const int32_t*)x[1].ptr;
        if(token<0 || valid<=0 || (uint32_t)valid>capacity || s[1]!=valid || s[0]<0 || s[0]>=valid)return false;
        s[0]=valid;s[1]=0;s[2]=token;*(int32_t*)y->ptr=token;return true;
    }
    if(kind==CONFINFER_LAYER_CACHE_ROWS) {
        const uint32_t n=x[0].dims[0],heads=state->dims[0],cap=state->dims[1],width=state->dims[2];
        const int32_t valid=*(const int32_t*)x[2].ptr; const int32_t *pos=(const int32_t*)x[1].ptr;
        if(valid<=0 || (uint32_t)valid>cap || n>(uint32_t)valid)return false;
        for(uint32_t t=0;t<n;++t) if(pos[t]!=(int32_t)((uint32_t)valid-n+t))return false;
        for(uint32_t h=begin;h<begin+count;++h) {
            float *cache=(float*)state->ptr+(size_t)h*cap*width;
            for(uint32_t t=0;t<n;++t) {
                const float *src=(const float*)x[0].ptr+((size_t)t*heads+h)*width;
                float *dst=cache+(size_t)((uint32_t)valid-n+t)*width;
                if(copy)memcpy(dst,src,(size_t)width*4);
                else for(uint32_t j=0;j<width;++j)dst[j]=src[j];
            }
            if (!y) continue; /* A private MatMul RHS reads STATE during packing. */
            float *dst=(float*)y->ptr+(size_t)h*cap*width;
            if(copy) {memcpy(dst,cache,(size_t)valid*width*4);memset(dst+(size_t)valid*width,0,(size_t)(cap-valid)*width*4);}
            if(!copy)for(uint32_t j=0;j<cap*width;++j)dst[j]=j<(uint32_t)valid*width?cache[j]:0.0f;
        }
        return true;
    }
    if(kind==CONFINFER_LAYER_ARGMAX) {
        const uint32_t width=x->dims[1];
        for(uint32_t row=begin;row<begin+count;++row) {
            const float *src=(const float*)x->ptr+(size_t)row*width;
            float maximum=-__builtin_inff();int32_t index=0;
            for(uint32_t j=0;j<width;++j) {if(src[j]>maximum)maximum=src[j];if(src[j]==maximum)index=(int32_t)j;}
            ((int32_t*)y->ptr)[row]=index;
        }
        return true;
    }
    return false;
}
#endif
