# Minimal Python NIR 1.0.8 fixtures

These three original graphs were serialized with the public
[NIR 1.0.8 release](https://pypi.org/project/nir/1.0.8/) using
`nir.write` (default gzip). The graph parameters were authored for nir-rs;
the fixtures are MIT OR Apache-2.0, use no external model weights or paper
artifacts, and were not modified after serialization.

| File | Reference coverage |
|------|--------------------|
| `neuron_chain.nir` | Scale → Delay → Threshold → I → LI → CubaLI; explicit non-unit `w_in` |
| `conv1d_same.nir` | Conv1d, rank-3 weights, scalar stride/dilation, symbolic `same` padding |
| `avg_pool2d.nir` | AvgPool2d, integer extents, and different spatial strides |

[MANIFEST.toml](MANIFEST.toml) pins the bytes by SHA-256 and records the generation
environment, node and edge counts, and observed wire version. The Rust suite
reads only committed fixture bytes, verifies the digests against the manifest,
and never invokes Python. The native HDF5 CI jobs on macOS and Windows use
Miniconda to provision HDF5.

## Reproduce the constructors manually

Use Python 3.12 with pinned `nir==1.0.8`, `numpy==2.2.6` and `h5py==3.13.0`.
Run this snippet from the repository root. The committed h5py wheel used HDF5
1.14.6 on Linux x86-64. This writes to a temporary directory, strictly reads the
new files, and prints their SHA-256 values for comparison with the manifest.
Different HDF5 builds need not produce byte-identical files.

```python
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import nir
from nir.serialization import read_version
import numpy as np

def f32(values):
    return np.array(values, dtype=np.float32)

def i64(values):
    return np.array(values, dtype=np.int64)

chain = nir.NIRGraph.from_list(
    nir.Scale(f32([0.5, 2.0])),
    nir.Delay(f32([0.001, 0.002])),
    nir.Threshold(f32([0.25, 0.75])),
    nir.I(f32([1.0, 2.0])),
    nir.LI(f32([0.01, 0.02]), f32([1.5, 2.5]), f32([-0.1, -0.2])),
    nir.CubaLI(
        f32([0.003, 0.004]), f32([0.01, 0.02]), f32([1.0, 2.0]),
        f32([-0.3, -0.4]), f32([0.75, 1.25]),
    ),
)
conv = nir.NIRGraph.from_list(nir.Conv1d(
    input_shape=4, weight=f32([[[0.25, 0.5, 0.25]]]), stride=1,
    padding="same", dilation=1, groups=1, bias=f32([0.0]),
))
pool = nir.NIRGraph.from_list(
    nir.Input(i64([1, 4, 4])),
    nir.AvgPool2d(i64([2, 2]), i64([1, 2]), i64([0, 0])),
    nir.Output(i64([1, 3, 2])),
)
with TemporaryDirectory(prefix="nir-python-reference-") as directory:
    for name, graph in (("neuron_chain", chain), ("conv1d_same", conv), ("avg_pool2d", pool)):
        path = Path(directory) / f"{name}.nir"
        nir.write(path, graph)
        check = nir.read(path, type_check=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(path.name, read_version(path), len(check.nodes), len(check.edges), digest)
```
