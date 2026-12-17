"""Public graph preparation; never used to transform private inference data."""
from pathlib import Path
import pickle,io,collections,json,hashlib,struct,math,argparse
parser=argparse.ArgumentParser(description='Reproduce the pinned public Cora CSR fixture only')
parser.add_argument('--directory',type=Path,required=True);args=parser.parse_args();o=args.directory.resolve()
class Reader(pickle.Unpickler):
 def find_class(self,module,name):
  if (module,name)==('collections','defaultdict'):return collections.defaultdict
  if module in ('__builtin__','builtins') and name=='list':return list
  raise ValueError((module,name))
g=Reader(io.BytesIO((o/'gcn_data_ind.cora.graph').read_bytes())).load()
assert isinstance(g,dict) and set(g)==set(range(2708));n=len(g)
pairs=set();input_entries=0
for a,bs in g.items():
 assert isinstance(a,int) and isinstance(bs,list)
 for b in bs:
  assert isinstance(b,int) and 0<=b<n
  input_entries+=1;pairs.add((a,b));pairs.add((b,a))
rawloops=sum(a==b for a,b in pairs);unloop=len(pairs);pairs|={(a,a) for a in range(n)}
rows=[[] for _ in range(n)]
for a,b in sorted(pairs):rows[a].append(b)
degree=list(map(len,rows));ptr=[0];indices=[];weights=[]
for a,bs in enumerate(rows):
 for b in bs:indices.append(b);weights.append(struct.unpack('<f',struct.pack('<f',1/math.sqrt(degree[a]*degree[b])))[0])
 ptr.append(len(indices))
blob=struct.pack('<%dI'%len(ptr),*ptr)+struct.pack('<%dI'%len(indices),*indices)+struct.pack('<%df'%len(weights),*weights)
(o/'cora-normalized-csr.bin').write_bytes(blob)
result=dict(nodes=n,input_entries=input_entries,undirected_unique_edges=(unloop-rawloops)//2,self_loops_before=rawloops,entries_before_self_loops=unloop,nnz=len(indices),degree_min=min(degree),degree_max=max(degree),input_features=1433,hidden=16,classes=7,trainable_parameters=1433*16+16*7,csr_sha256=hashlib.sha256(blob).hexdigest(),csr_bytes=len(blob),layout='little-endian u32 rowptr[N+1], u32 columns[E], f32 normalized_weight[E]',source_graph_sha256=hashlib.sha256((o/'gcn_data_ind.cora.graph').read_bytes()).hexdigest())
(o/'fixture.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
