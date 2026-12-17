import ctypes as c, pathlib, subprocess, random, math, json
import argparse
parser=argparse.ArgumentParser(description='Compare Slice planning with XNNPACK and independent element indices')
parser.add_argument('--root', type=pathlib.Path, required=True)
parser.add_argument('--output', type=pathlib.Path, required=True)
args=parser.parse_args();r=args.root.resolve();o=args.output.resolve();o.mkdir(parents=True,exist_ok=True)
x=r/'CI/TeeKern/tee_kernel_backend/XNNPACK/src/normalization.c';s=x.read_text();s=s[s.index('void xnn_normalize_slice('):s.index('static bool can_dimension_be_removed')]
(o/'upstream.c').write_text('#include <stdint.h>\n#include <stdbool.h>\n#include <stddef.h>\n#define XNN_MAX_TENSOR_DIMS 6\n'+s)
(o/'wrapper.c').write_text('#include "confinfer_slice.h"\nbool plan(uint32_t n,const uint32_t*d,const uint32_t*o,const uint32_t*s,confinfer_slice_plan_t*p){return confinfer_plan_slice(n,d,o,s,p);}\n')
subprocess.run(['cc','-shared','-fPIC','-O2',str(o/'upstream.c'),str(o/'wrapper.c'),'-I'+str(r/'CI/ConfInfer/CI-TA/ta/include'),'-o',str(o/'check.so')],check=True)
lib=c.CDLL(str(o/'check.so'));U=c.c_uint32;Z=c.c_size_t;A=U*6;B=Z*6
class P(c.Structure):_fields_=[('rank',U),('offset',U),('block',U),('tasks',U),('range',U*5),('stride',U*5)]
f=lib.plan;f.restype=c.c_bool;f.argtypes=[U]+[c.POINTER(U)]*3+[c.POINTER(P)]
norm=lib.xnn_normalize_slice;norm.argtypes=[Z]+[c.POINTER(Z)]*7
rng=random.Random(204);total=0
for rank in range(1,7):
 for test in range(2000):
  dims=[rng.randrange(1,6) for _ in range(rank)];off=[rng.randrange(d) for d in dims];sizes=[rng.randrange(1,d-b+1) for d,b in zip(dims,off)]
  p=P();assert f(rank,A(*dims),A(*off),A(*sizes),c.byref(p))
  no,ni,ns,n=B(),B(),B(),Z();norm(rank,B(*off),B(*sizes),B(*dims),no,ni,ns,c.byref(n))
  assert p.rank==n.value and p.block==ns[5]*4
  offset=no[5]*4;stride=ni[5]*4;tasks=1
  for i in range(1,n.value):
   d=5-i;assert p.range[i-1]==ns[d] and p.stride[i-1]==stride
   offset+=no[d]*stride;stride*=ni[d];tasks*=ns[d]
  assert p.offset==offset and p.tasks==tasks
  actual=[]
  for task in range(p.tasks):
   index=task;pos=p.offset
   for d in range(p.rank-1):pos+=(index%p.range[d])*p.stride[d];index//=p.range[d]
   actual.extend(range(pos//4,(pos+p.block)//4))
  expected=[]
  for i in range(math.prod(sizes)):
   pos=0;step=1
   for d in range(rank-1,-1,-1):pos+=(i%sizes[d]+off[d])*step;i//=sizes[d];step*=dims[d]
   expected.append(pos)
  assert actual==expected,(dims,off,sizes)
  total+=1
for rank,dims,off,sizes in [(0,[],[],[]),(7,[1]*6,[0]*6,[1]*6),(1,[0],[0],[1]),(1,[5],[5],[1]),(1,[5],[0],[0]),(1,[5],[4],[2]),(2,[0xffffffff,2],[0,0],[1,1])]:assert not f(rank,A(*dims),A(*off),A(*sizes),c.byref(P()))
(o/'planner-check.json').write_text(json.dumps({'matched_upstream_and_independent_index':total,'invalid_rejected':7},indent=2));print('PASS',total)
