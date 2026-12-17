#!/usr/bin/env python3
"""Build an ARM comparison against the pinned local XNNPACK cmul body."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--cc', required=True)
parser.add_argument('--output', type=Path, required=True)
a = parser.parse_args()
root = next(p for p in Path(__file__).resolve().parents if (p/'CI-CA').is_dir())
xnn = root.parent/'TeeKern/tee_kernel_backend/XNNPACK'
upstream = xnn/'src/f32-vcmul/gen/f32-vcmul-neon-u8.c'
adapted = root/'CI-TA/ta/backend/packed/f32_rope_neon.c'
oracle = Path(__file__).with_suffix('.c')
a.output.mkdir(parents=True, exist_ok=True)
source = upstream.read_text().replace('#include "src/xnnpack/common.h"',
    '#define XNN_UNLIKELY(x) (__builtin_expect(!!(x),0))\n#define XNN_OOB_READS\nstruct xnn_f32_default_params;')
source = source.replace('#include "src/xnnpack/microparams.h"', '').replace('#include "src/xnnpack/vbinary.h"', '')
extracted = a.output/'upstream-vcmul.c'
extracted.write_text(source)
command = [a.cc, '-O2', '-ffp-contract=off', '-I'+str(root/'CI-TA/ta/include'), str(oracle), str(adapted), str(extracted),
           '-o', str(a.output/'rotary_source_oracle')]
subprocess.run(command, check=True)
manifest = {'command': command, 'files': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (upstream, adapted, oracle, extracted)}}
(a.output/'source-oracle-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(a.output/'rotary_source_oracle')
