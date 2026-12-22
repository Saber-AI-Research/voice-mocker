"""vm-pack/2. The synthetic fixture path requires only the Python standard library."""
import argparse
import hashlib
import json
import math
import struct
import sys
import tempfile
from pathlib import Path


def write_pack(path, tensors):
    # Offsets relative to the aligned payload avoid a JSON size fixed point.
    table, names = [], set()
    with tempfile.TemporaryFile(dir=path.parent) as payload:
        for name, dtype, shape, data in tensors:
            if not name or (name, dtype) in names or not shape or min(shape) <= 0:
                raise ValueError(name)
            if math.prod(shape) * {'f16': 2, 'f32': 4}[dtype] != len(data):
                raise ValueError(shape)
            names.add((name, dtype))
            payload.write(bytes(-payload.tell() % 64))
            table.append(dict(name=name, dtype=dtype, shape=shape, offset=payload.tell(),
                              sha256=hashlib.sha256(data).hexdigest()))
            payload.write(data)
        if not table:
            raise ValueError('empty pack')
        manifest = json.dumps(dict(schema='vm-pack/2', tensors=table), separators=(',', ':')).encode()
        header = b'VMPACK02' + struct.pack('<Q', len(manifest)) + manifest
        payload.seek(0)
        digest = hashlib.sha256()
        with path.open('xb') as out:
            chunk = header + bytes(-len(header) % 64)
            while chunk:
                digest.update(chunk)
                out.write(chunk)
                chunk = payload.read(4 << 20)
        return digest.hexdigest()


def fixture():
    for dtype, code in [('f32', 'f'), ('f16', 'e')]:
        yield 'test.weight', dtype, [2, 2], struct.pack('<4' + code, 1, -2, 0, .5)


def fold(model):
    from torch.nn.utils import parametrize, remove_weight_norm
    for module in list(model.modules()):
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight')
        elif hasattr(module, 'weight_g'):
            remove_weight_norm(module)


def weights(precisions):
    import numpy as np
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ref'))
    from probe import load
    net = load()
    if len(net.xlsr.encoder.layers) != 12:
        raise ValueError('Tiny requires exactly 12 XLS-R layers')
    for prefix, model in [('xlsr', net.xlsr), ('regulator', net.model.length_regulator),
                          ('dit', net.model.cfm.estimator), ('hift', net.vocoder), ('camp', net.speaker)]:
        fold(model)
        for name, tensor in model.state_dict().items():
            if not tensor.is_floating_point():  # regenerated positions / training counters
                continue
            module, _, attr = name.rpartition('.')
            if attr == 'weight' and isinstance(model.get_submodule(module), torch.nn.Linear):
                tensor = tensor.T  # GEMM [in, out]; convolution kernels stay in native layout.
            selected = precisions
            if precisions == ['mixed']:
                # The CUDA C1 plan uses half operands and FP32 accumulators.
                matrix = prefix in ('xlsr', 'dit') and attr == 'weight' and tensor.ndim >= 2
                selected = ['f16' if matrix else 'f32']
            for precision in selected:
                data = tensor.numpy().astype({'f32': '<f4', 'f16': '<f2'}[precision])
                if not np.isfinite(data).all():
                    raise ValueError(f'non-finite: {prefix}.{name} {precision}')
                yield f'{prefix}.{name}', precision, list(data.shape) or [1], data.tobytes()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('--fixture', action='store_true')
    parser.add_argument('--precision', choices=['f16', 'f32', 'both', 'mixed'], default='f16',
                        help='f16 by default; both is a development comparison pack')
    args = parser.parse_args()
    precisions = ['f32', 'f16'] if args.precision == 'both' else [args.precision]
    print(write_pack(args.path, fixture() if args.fixture else weights(precisions)))
