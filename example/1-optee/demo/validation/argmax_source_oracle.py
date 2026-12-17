#!/usr/bin/env python3
"""Compare target argmax with the actual local XNNPACK rmax and ggml tie rule."""
import argparse,hashlib,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--cc',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=next(p for p in Path(__file__).resolve().parents if (p/'CI-CA').is_dir())
xnn=root.parent/'TeeKern/tee_kernel_backend/XNNPACK'
up=xnn/'src/f32-rminmax/gen/f32-rmax-neon-u16-acc4.c'
adapted=root/'CI-TA/ta/backend/packed/f32_argmax_neon.c';oracle=Path(__file__).with_suffix('.c')
a.output.mkdir(parents=True,exist_ok=True)
extracted=a.output/'upstream-rmax.c'
extracted.write_text(up.read_text().replace('#include "src/xnnpack/microparams.h"','struct xnn_f32_default_params;').replace('#include "src/xnnpack/reduce.h"',''))
command=[a.cc,'-O2','-fno-strict-aliasing','-I'+str(xnn),str(oracle),str(adapted),str(extracted),'-o',str(a.output/'argmax_source_oracle')]
subprocess.run(command,check=True)
(a.output/'argmax-source-manifest.json').write_text(json.dumps({'command':command,'files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (up,adapted,oracle,extracted)}},indent=2)+'\n')
print(a.output/'argmax_source_oracle')
