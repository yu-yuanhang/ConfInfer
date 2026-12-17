#!/usr/bin/env python3
"""Compile a comparison with the local XNNPACK fill implementation."""
import argparse,hashlib,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--cc',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=next(p for p in Path(__file__).resolve().parents if (p/'CI-CA').is_dir())
up=root.parent/'TeeKern/tee_kernel_backend/XNNPACK/src/xx-fill/xx-fill-neon-u64.c'
adapted=root/'CI-TA/ta/backend/packed/f32_mask_fill_neon.c';oracle=Path(__file__).with_suffix('.c')
a.output.mkdir(parents=True,exist_ok=True)
source=up.read_text().replace('#include "src/xnnpack/fill.h"','#include <stddef.h>\n#include <stdint.h>\n#define XNN_UNLIKELY(x) (__builtin_expect(!!(x),0))\n#define XNN_LIKELY(x) (__builtin_expect(!!(x),1))')
extracted=a.output/'upstream-fill.c';extracted.write_text(source)
command=[a.cc,'-O2','-fno-strict-aliasing','-I'+str(root/'CI-TA/ta/include'),str(oracle),str(adapted),str(extracted),'-o',str(a.output/'mask_fill_source_oracle')]
subprocess.run(command,check=True)
(a.output/'mask-source-manifest.json').write_text(json.dumps({'command':command,'files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (up,adapted,oracle,extracted)}},indent=2)+'\n')
print(a.output/'mask_fill_source_oracle')
