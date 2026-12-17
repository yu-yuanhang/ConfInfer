/* Source-path validation only; not a ConfInfer kernel or model execution. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "source_api.h"
#include "cora_fixture.h"

struct buffer { void *base; size_t mapped; float *data; };
static struct buffer buffer_new(size_t count) {
  const size_t page=(size_t)sysconf(_SC_PAGESIZE), bytes=count*sizeof(float);
  const size_t used=(bytes+page-1)/page*page;
  void *base=mmap(NULL,used+2*page,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  assert(base!=MAP_FAILED);
  assert(mprotect((char*)base+page,used,PROT_READ|PROT_WRITE)==0);
  return (struct buffer){base,used+2*page,(float*)((char*)base+page+used-bytes)};
}
static void buffer_free(struct buffer b) { assert(munmap(b.base,b.mapped)==0); }
static uint32_t random_state=UINT32_C(0x007c0a);
static uint32_t next_random(void) {
  random_state^=random_state<<13;random_state^=random_state>>17;random_state^=random_state<<5;
  return random_state;
}
static double worst_error;
static unsigned checks;
static void check_graph(unsigned nodes,const uint32_t *rowptr,const uint32_t *columns,
                        const float *edge_weight,unsigned width,unsigned split,unsigned pass,
                        int compare_dense_pack) {
  const unsigned edges=rowptr[nodes];
  struct buffer input=buffer_new((size_t)nodes*width),output=buffer_new((size_t)nodes*width);
  struct buffer packed=buffer_new((size_t)nodes+edges+4);
  int32_t *dmap=calloc((size_t)edges+1,sizeof(int32_t));assert(dmap);
  memset(packed.data,0,((size_t)nodes+edges+4)*sizeof(float));
  for(size_t i=0;i<(size_t)nodes*width;i++) {
    input.data[i]=(float)((int)((i*17+pass*31)%251)-125)/128.0f;
    output.data[i]=12345.0f;
  }
  const struct xnn_f32_minmax_params params={{-INFINITY,INFINITY}};
  for(unsigned r=0;r<nodes;r++) {
    const unsigned a=rowptr[r],b=rowptr[r+1];
    for(unsigned j=a;j<b;j++) {
      packed.data[r+1+j]=edge_weight[j];
      const uint32_t next=columns[j+1<b?j+1:a];
      const int64_t delta=((int64_t)next-columns[j])*width*4;
      assert(delta>=INT32_MIN && delta<=INT32_MAX);dmap[j]=(int32_t)delta;
    }
    if(compare_dense_pack) {
      float *dense=calloc(nodes,sizeof(float)),*w=calloc(nodes+5,sizeof(float));
      int32_t *diff=calloc(nodes+1,sizeof(int32_t));uint32_t nnz=0;size_t first=0;
      assert(dense&&w&&diff);
      for(unsigned j=a;j<b;j++)dense[columns[j]]=edge_weight[j];
      assert(xnn_pack_f32_spmm_w(1,1,nodes,dense,NULL,diff,&nnz,w,&first)==0);
      assert(nnz==b-a && first==(a<b?columns[a]:0));
      assert(memcmp(w,packed.data+r+a,(1+b-a)*sizeof(float))==0);
      for(unsigned j=0;j<nnz;j++)assert((int64_t)diff[j]*width==dmap[a+j]);
      free(dense);free(w);free(diff);
    }
  }
  /* Reverse row order and split features: no dependence on a previous row. */
  for(unsigned rr=nodes;rr;rr--) {
    const unsigned row=rr-1,a=rowptr[row],count=rowptr[row+1]-a;
    const unsigned first=count?columns[a]:0;
    for(unsigned f=0;f<width;f+=split) {
      unsigned amount=width-f<split?width-f:split;
      source_kernel(amount*4,1,input.data+(size_t)first*width+f,
                    packed.data+row+a,dmap+a,&count,
                    output.data+(size_t)row*width+f,width*4,&params);
    }
  }
  for(unsigned row=0;row<nodes;row++)for(unsigned f=0;f<width;f++) {
    double expected=0;
    for(unsigned j=rowptr[row];j<rowptr[row+1];j++)
      expected+=(double)edge_weight[j]*input.data[(size_t)columns[j]*width+f];
    double actual=output.data[(size_t)row*width+f],error=fabs(actual-expected);
    if(!isfinite(actual)||error>1e-5+1e-5*fabs(expected)) {
      fprintf(stderr,"mismatch row=%u feature=%u width=%u actual=%.9g expected=%.9g\n",row,f,width,actual,expected);abort();
    }
    if(error>worst_error)worst_error=error;
  }
  free(dmap);buffer_free(input);buffer_free(output);buffer_free(packed);checks++;
}
int main(void) {
  const unsigned widths[]={1,2,3,4,7,8,15,16,17,31,32,33,63,64,65};
  for(unsigned pattern=0;pattern<4;pattern++) {
    uint32_t ptr[10]={0},col[81];float weight[81];unsigned edges=0;
    for(unsigned row=0;row<9;row++) {
      for(unsigned c=0;c<9;c++) {
        int include=pattern==1 || (pattern==2 && c==row) || (pattern==3 && next_random()%4==0 && row!=3);
        if(include){col[edges]=c;weight[edges++]=(float)(1+next_random()%15)/16;}
      }
      ptr[row+1]=edges;
    }
    for(unsigned w=0;w<sizeof(widths)/sizeof(*widths);w++)
      for(unsigned split=0;split<2;split++)for(unsigned pass=0;pass<2;pass++)
        check_graph(9,ptr,col,weight,widths[w],split?5:widths[w],pass,1);
  }
  for(unsigned width=7;width<=16;width+=9)
    for(unsigned split=0;split<2;split++)for(unsigned pass=0;pass<2;pass++)
      check_graph(CORA_NODES,cora_rowptr,cora_columns,cora_weights,width,split?5:width,pass,0);
  printf("[gcn-source] architecture=%s checks=%u cora_nodes=%u cora_nnz=%u max_double_abs=%.12g passed\n",SOURCE_ARCH,checks,CORA_NODES,CORA_NNZ,worst_error);
  return 0;
}
