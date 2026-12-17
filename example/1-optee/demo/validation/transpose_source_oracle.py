"""Check XNNPACK transpose planning; this does not execute ConfInfer or NEON."""

import argparse
import ctypes
import itertools
import json
import math
from pathlib import Path
import subprocess


def load_normalizer(xnnpack, output):
    source = (xnnpack / 'src/normalization.c').read_text()
    source = source[source.index('static bool can_dimension_be_removed'):
                    source.index('void xnn_normalize_reduction')]
    source_file = output / 'upstream-normalization.c'
    source_file.write_text(
        '#include <stdbool.h>\n#include <stddef.h>\n#include <string.h>\n'
        '#define XNN_MAX_TENSOR_DIMS 6\n'
        '#define max(a,b) ((a)>(b)?(a):(b))\n' + source)
    library_file = output / 'upstream-normalization.so'
    subprocess.run(['cc', '-shared', '-fPIC', '-O2', str(source_file),
                    '-o', str(library_file)], check=True)
    library = ctypes.CDLL(str(library_file))
    function = library.xnn_normalize_transpose_permutation
    size = ctypes.c_size_t
    function.argtypes = [size, size] + [ctypes.POINTER(size)] * 10
    function.restype = None
    return function


def make_plan(normalize, shape, permutation):
    size = ctypes.c_size_t
    array = size * 6
    rank, element_bytes = size(), size()
    perm, dims, input_stride, output_stride = array(), array(), array(), array()
    normalize(len(shape), 4, array(*permutation), array(*shape), None, None,
              ctypes.byref(rank), ctypes.byref(element_bytes), perm, dims,
              input_stride, output_stride)
    rank = rank.value
    order = list(perm)[:rank]
    output_stride = list(output_stride)[:rank]
    for axis in range(rank - 2):
        if order[axis] == rank - 1:
            order[axis], order[-2] = order[-2], order[axis]
            output_stride[axis], output_stride[-2] = (
                output_stride[-2], output_stride[axis])
            break
    ranges = [dims[axis] for axis in order]
    input_stride = [input_stride[axis] for axis in order]
    if rank == 1:
        kernel, tile = 'copy', [1, 1]
    elif element_bytes.value == 4 and perm[rank - 1] != rank - 1:
        kernel, tile = 'x32', [32, 32]
    else:
        kernel = 'blocks'
        elements = max(1, 65536 // element_bytes.value)
        last_tile = min(math.isqrt(elements), ranges[-1])
        tile = [min(elements // last_tile, ranges[-2]), last_tile]
    return dict(rank=rank, element_bytes=element_bytes.value, range=ranges,
                input_stride=input_stride, output_stride=output_stride,
                kernel=kernel, tile=tile)


def verify(normalize, shape, permutation):
    plan = make_plan(normalize, shape, permutation)
    count = math.prod(shape)
    actual, writes = [None] * count, [0] * count

    def move(source, destination, byte_count):
        assert source % 4 == destination % 4 == byte_count % 4 == 0
        for offset in range(byte_count // 4):
            src, dst = source // 4 + offset, destination // 4 + offset
            assert 0 <= src < count and 0 <= dst < count
            actual[dst] = src
            writes[dst] += 1

    if plan['rank'] == 1:
        move(0, 0, plan['element_bytes'])
    else:
        ranges = plan['range']
        tile_i, tile_j = plan['tile']
        grid = ranges[:-2] + [(ranges[-2] + tile_i - 1) // tile_i,
                              (ranges[-1] + tile_j - 1) // tile_j]
        for task in range(math.prod(grid)):
            coordinates = [0] * len(grid)
            for axis in reversed(range(len(grid))):
                coordinates[axis] = task % grid[axis]
                task //= grid[axis]
            coordinates[-2] *= tile_i
            coordinates[-1] *= tile_j
            for i in range(min(tile_i, ranges[-2] - coordinates[-2])):
                for j in range(min(tile_j, ranges[-1] - coordinates[-1])):
                    current = coordinates[:]
                    current[-2] += i
                    current[-1] += j
                    move(sum(a * b for a, b in zip(current, plan['input_stride'])),
                         sum(a * b for a, b in zip(current, plan['output_stride'])),
                         plan['element_bytes'])

    strides = [math.prod(shape[axis + 1:]) for axis in range(len(shape))]
    output_shape = [shape[axis] for axis in permutation]
    expected = [sum(coordinate * strides[axis]
                    for coordinate, axis in zip(index, permutation))
                for index in itertools.product(*(range(d) for d in output_shape))]
    assert actual == expected and all(w == 1 for w in writes), (shape, permutation, plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xnnpack', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    normalize = load_normalizer(args.xnnpack, output)
    counts, cases = {}, 0
    for rank in range(1, 7):
        shapes = [(1,) * rank, tuple(2 + i % 2 for i in range(rank))]
        shapes += [tuple(1 if i == singleton else 2 + i % 2 for i in range(rank))
                   for singleton in range(rank)]
        for shape in shapes:
            for permutation in itertools.permutations(range(rank)):
                plan = verify(normalize, shape, permutation)
                counts[plan['kernel']] = counts.get(plan['kernel'], 0) + 1
                cases += 1
    representative = [
        ([1, 197, 3, 64], [0, 2, 1, 3]),
        ([1, 3, 197, 64], [0, 1, 3, 2]),
        ([1, 3, 197, 64], [0, 2, 1, 3]),
        ([1, 192, 14, 14], [0, 2, 3, 1]),
        ([1, 197, 3, 3, 64], [2, 0, 3, 1, 4]),
        ([33, 35], [1, 0]),
    ]
    result = dict(
        exhaustive_cases=cases, kernels=counts,
        representative_cases=[dict(shape=s, perm=p, plan=verify(normalize, s, p))
                              for s, p in representative],
        note='Host-only upstream normalization and tile address oracle; '
             'not ConfInfer runtime or NEON validation.')
    (output / 'upstream-check.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
