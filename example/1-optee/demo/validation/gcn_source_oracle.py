"""Compile unchanged upstream SpMM function bodies; no framework integration."""
import argparse,hashlib,json,re,struct,subprocess
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
r=a.root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
xnn=r/'CI/TeeKern/tee_kernel_backend/XNNPACK';evidence=r/'CI/TeeKern/LLM架构衍生/参考依据/63_20261212'
meta=json.loads((evidence/'fixture.json').read_text());blob=(evidence/'cora-normalized-csr.bin').read_bytes();assert hashlib.sha256(blob).hexdigest()==meta['csr_sha256']
n=meta['nodes'];nnz=meta['nnz'];ptr=struct.unpack_from(f'<{n+1}I',blob);col=struct.unpack_from(f'<{nnz}I',blob,4*(n+1));weights=struct.unpack_from(f'<{nnz}f',blob,4*(n+1+nnz))
def array(typ,name,values):return f'static const {typ} {name}[]={{'+','.join(values)+'};\n'
(out/'cora_fixture.h').write_text(f'#define CORA_NODES {n}\n#define CORA_NNZ {nnz}\n'+array('uint32_t','cora_rowptr',map(str,ptr))+array('uint32_t','cora_columns',map(str,col))+array('float','cora_weights',(float(v).hex()+'f' for v in weights)))
struct_source=(xnn/'src/xnnpack/microparams.h').read_text();definition=struct_source[struct_source.index('struct xnn_f32_minmax_params {'):];definition=definition[:definition.index('\n};')+3]
api='#include <stddef.h>\n#include <stdint.h>\n'+definition+'\n'
api+='int xnn_pack_f32_spmm_w(size_t,size_t,size_t,const float*,const float*,int32_t*,uint32_t*,float*,size_t*);\n'
api+='void source_kernel(size_t,size_t,const float*,const float*,const int32_t*,const uint32_t*,float*,size_t,const struct xnn_f32_minmax_params*);\n'
(out/'source_api.h').write_text(api)
packing=(xnn/'src/reference/packing.cc').read_text();packing=packing[packing.index('enum xnn_status xnn_pack_f32_spmm_w('):packing.index('enum xnn_status xnn_pack_f32_to_f16_spmm_w(')]
(out/'upstream-pack.cc').write_text('#include <cstddef>\n#include <cstdint>\nenum xnn_status {xnn_status_success=0,xnn_status_unsupported_parameter=1};\n#define XNN_LIKELY(x) (x)\n#define xnn_log_error(...) ((void)0)\nstatic size_t round_down_po2(size_t n,size_t q){return n&~(q-1);}\nextern "C" {\n'+packing+'\n}\n')
files=['src/reference/packing.cc','src/xnnpack/microparams.h']
compiler={'native':('cc','c++'),'aarch64':(str(r/'out-br/host/bin/aarch64-linux-gnu-gcc'),str(r/'out-br/host/bin/aarch64-linux-gnu-g++'))}
for arch,(cc,cxx) in compiler.items():
 rel='src/f32-spmm/gen/f32-spmm-'+('8x1-minmax-scalar.c' if arch=='native' else '32x1-minmax-neonfma-pipelined.c');files.append(rel)
 src=(xnn/rel).read_text();function=re.search(r'void (xnn_f32_spmm_\w+)\(',src)[1]
 # Only includes/declaration environment change. The arithmetic function body is verbatim.
 src=re.sub(r'^#include "src/xnnpack/[^\n]+\n','',src,flags=re.M)
 prefix='#include "source_api.h"\n#include <math.h>\n#define XNN_LIKELY(x) (x)\n#define XNN_UNLIKELY(x) (x)\n#define math_min_f32 fminf\n#define math_max_f32 fmaxf\n'
 if arch=='aarch64':prefix+='#define XNN_ARCH_ARM64 1\nstatic inline void xnn_prefetch_to_l1(const void* p){__builtin_prefetch(p);}\n'
 path=out/f'upstream-{arch}.c';path.write_text(prefix+src+'\nvoid source_kernel(size_t m,size_t n,const float*x,const float*w,const int32_t*d,const uint32_t*c,float*y,size_t s,const struct xnn_f32_minmax_params*p){'+function+'(m,n,x,w,d,c,y,s,p);}\n')
 flags=['-O2','-I'+str(out)];flags+=['-march=armv8-a+simd'] if arch=='aarch64' else []
 subprocess.run([cxx,*flags,'-c',str(out/'upstream-pack.cc'),'-o',str(out/f'pack-{arch}.o')],check=True)
 driver=Path(__file__).with_name('gcn_spmm_source_oracle.c')
 subprocess.run([cc,*flags,'-std=c11','-D_GNU_SOURCE',f'-DSOURCE_ARCH="{arch}"',str(driver),str(path),str(out/f'pack-{arch}.o'),'-lm','-o',str(out/f'gcn-source-{arch}')],check=True)
result=subprocess.check_output([str(out/'gcn-source-native')],text=True);print(result,end='');(out/'native-results.txt').write_text(result)
objdump=r/'out-br/host/bin/aarch64-linux-gnu-objdump';assembly=subprocess.check_output([str(objdump),'-d',str(out/'gcn-source-aarch64')],text=True);(out/'aarch64.disasm').write_text(assembly);assert re.search(r'\bfmla\b',assembly)
record=dict(xnn_commit=subprocess.check_output(['git','-C',str(xnn),'rev-parse','HEAD'],text=True).strip(),sources=[dict(path=f,sha256=hashlib.sha256((xnn/f).read_bytes()).hexdigest()) for f in files],native_result=result,aarch64_fmla_present=True,aarch64_executed=False,fixture=meta)
(out/'source-check.json').write_text(json.dumps(record,indent=2)+'\n')
