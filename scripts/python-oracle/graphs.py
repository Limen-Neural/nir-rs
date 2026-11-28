# SPDX-License-Identifier: MIT OR Apache-2.0
"""Independent Python constructors and semantic field comparisons."""


def synthetic():
    """Fresh Python constructors, independent of the Rust constructors and fixtures."""
    import nir
    import numpy as np

    def f(values):
        return np.array(values, dtype=np.float32)

    def i(values):
        return np.array(values, dtype=np.int64)

    chains = {
        "n": nir.NIRGraph.from_list(
            nir.Scale(f([0.5, 2.0])),
            nir.Delay(f([0.001, 0.002])),
            nir.Threshold(f([0.25, 0.75])),
            nir.I(f([1.0, 2.0])),
            nir.LI(f([0.01, 0.02]), f([1.5, 2.5]), f([-0.1, -0.2])),
            nir.CubaLI(
                f([0.003, 0.004]),
                f([0.01, 0.02]),
                f([1.0, 2.0]),
                f([-0.3, -0.4]),
                f([0.75, 1.25]),
            ),
        ),
        "c": nir.NIRGraph.from_list(
            nir.Conv1d(
                input_shape=4,
                weight=f([[[0.25, 0.5, 0.25]]]),
                stride=1,
                padding="same",
                dilation=1,
                groups=1,
                bias=f([0.0]),
            )
        ),
        "p": nir.NIRGraph.from_list(
            nir.Input(i([1, 4, 4])),
            nir.AvgPool2d(i([2, 2]), i([1, 2]), i([0, 0])),
            nir.Output(i([1, 3, 2])),
        ),
    }
    return nir.NIRGraph(
        nodes={
            f"{prefix}_{name}": node
            for prefix, graph in chains.items()
            for name, node in graph.nodes.items()
        },
        edges=[
            (f"{prefix}_{a}", f"{prefix}_{b}")
            for prefix, graph in chains.items()
            for a, b in graph.edges
        ],
        metadata={},
    )


def equal(actual, expected, field="graph"):
    """
    Exact fields/shapes/values; float tensor dtypes are part of the contract.

    Python/h5py scalar integers and strings may change representation on read.
    Integer tensor widths are normalized by nir-rs (documented wire behavior).
    """
    import numpy as np

    if isinstance(expected, dict):
        return equal_mapping(actual, expected, field)
    if isinstance(expected, np.ndarray):
        return equal_tensor(actual, expected, field)
    if isinstance(expected, (tuple, list)):
        return equal_sequence(actual, expected, field)
    a = actual.decode() if isinstance(actual, bytes) else actual
    b = expected.decode() if isinstance(expected, bytes) else expected
    if a != b:
        raise AssertionError(f"{field}: {a!r} != {b!r}")


def equal_mapping(actual, expected, field):
    if not isinstance(actual, dict):
        raise AssertionError(f"{field}: expected a mapping")
    if actual.keys() != expected.keys():
        raise AssertionError(f"{field}: keys {actual.keys()} != {expected.keys()}")
    for key in expected:
        equal(actual[key], expected[key], f"{field}.{key}")


def equal_tensor(actual, expected, field):
    import numpy as np

    a = np.asarray(actual)
    if a.shape != expected.shape:
        raise AssertionError(f"{field}: shape {a.shape} != {expected.shape}")
    if expected.dtype.kind == "f" and a.dtype != expected.dtype:
        raise AssertionError(f"{field}: dtype {a.dtype} != {expected.dtype}")
    np.testing.assert_array_equal(a, expected, err_msg=field)


def equal_sequence(actual, expected, field):
    if len(actual) != len(expected):
        raise AssertionError(f"{field}: sequence length")
    for index, (a, b) in enumerate(zip(actual, expected)):
        equal(a, b, f"{field}[{index}]")
