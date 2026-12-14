"""Execute prepare_datasets the way the two source-only callers in pipeline.py do.

test_call_signatures.py and test_return_arity.py check this contract statically.
This one runs it: real feature dicts, the real BindingAffinitiesDataset, and the
exact keyword set pipeline.py:238 and pipeline.py:307 pass. Against the code
before the fix the first call raises

    TypeError: prepare_datasets() missing 1 required positional argument: 'tgt_test'

and supplying only the argument, without widening the unpack, raises

    ValueError: too many values to unpack (expected 4)

Both were reproduced against a synthetic HDF5 source dataset before this test was
written, so the two failure modes below are observed rather than assumed.

Run with:
    pytest tests/ -v
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# The real data has a leading singleton axis on the protein embedding: ESM-C emits
# (1, n_tokens, dim). compute_scaling_stats indexes it as prot[0, 0] while
# dataset.py squeezes first and takes prot[0]; both reach the CLS token only if
# that axis is there, so the fixture keeps it.
N_COMPOUNDS = 12
N_ATOMS, N_TOKENS, N_RESIDUES = 5, 4, 6
DIM = 8


def _load_utils_data():
    """Load utils_data with the real dataset module but no HDF5 dependency."""
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    pytest.importorskip("sklearn")

    pkg_name = "_ud_exec_pkg"
    data_dir = REPO / "src" / "transfer_learning_src" / "data"

    package = types.ModuleType(pkg_name)
    package.__path__ = [str(data_dir)]
    sys.modules[pkg_name] = package

    # dataset.py is loaded for real -- it is what actually builds the datasets.
    spec_ds = importlib.util.spec_from_file_location(
        f"{pkg_name}.dataset", data_dir / "dataset.py"
    )
    dataset_mod = importlib.util.module_from_spec(spec_ds)
    dataset_mod.__package__ = pkg_name
    sys.modules[spec_ds.name] = dataset_mod
    spec_ds.loader.exec_module(dataset_mod)
    setattr(package, "dataset", dataset_mod)

    # These two reach for h5py and the descriptor files, which a unit test has not got.
    for name, attrs in {
        "load_data": {"load_data_hdf5": lambda *a, **k: None},
        "split_data": {
            "split_data_by_group": lambda *a, **k: None,
            "split_data_by_group_random": lambda *a, **k: None,
        },
    }.items():
        module = types.ModuleType(f"{pkg_name}.{name}")
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[f"{pkg_name}.{name}"] = module
        setattr(package, name, module)

    spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.utils_data", data_dir / "utils_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = pkg_name
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _domain(n=N_COMPOUNDS, seed=0):
    """A source-domain dict shaped like what load_data_parallel returns."""
    import numpy as np

    rng = np.random.default_rng(seed)
    keys = ["cmpd_%03d" % i for i in range(n)]
    return {
        "inhibitor_feats": {
            k: rng.normal(size=(N_ATOMS, DIM)).astype("float32") for k in keys
        },
        "protein_feats": {
            k: rng.normal(size=(1, N_TOKENS, DIM)).astype("float32") for k in keys
        },
        "pocket_feats": {
            k: rng.normal(size=(N_RESIDUES, DIM)).astype("float32") for k in keys
        },
        # Either side of the 7.0 threshold, so both classes are present.
        "binding_affs": {k: float(5.0 + 4.0 * (i % 2)) for i, k in enumerate(keys)},
    }


@pytest.mark.parametrize("scaling_method", ["standard", "minmax", None])
def test_source_only_call_returns_five_datasets(scaling_method):
    """The exact keyword set pipeline.py uses for its two source-only calls."""
    utils_data = _load_utils_data()

    datasets, _stats = utils_data.prepare_datasets(
        _domain(seed=1),
        _domain(n=4, seed=2),
        tgt_train=None,
        tgt_val=None,
        tgt_test=None,
        modality="mol_protein_pocket",
        scaling_method=scaling_method,
        scaling_stats=None,
        target_smote=False,
        source_smote=False,
        cross_domain_scaling=True,
    )

    assert len(datasets) == 5, (
        "prepare_datasets returned %d datasets; both callers in pipeline.py unpack "
        "five, and a mismatch here is the ValueError the fix removed" % len(datasets)
    )

    src_train, src_val, tgt_train, tgt_val, tgt_test = datasets
    assert len(src_train) == N_COMPOUNDS
    assert len(src_val) == 4
    # Passing None for the three target splits must leave them None, not crash.
    assert tgt_train is None and tgt_val is None and tgt_test is None


def test_source_only_call_accepts_tgt_test_keyword():
    """tgt_test is required; omitting it is the TypeError the fix removed."""
    utils_data = _load_utils_data()

    with pytest.raises(TypeError, match="tgt_test"):
        utils_data.prepare_datasets(
            _domain(seed=3),
            _domain(n=4, seed=4),
            tgt_train=None,
            tgt_val=None,
            modality="mol_protein_pocket",
            scaling_method=None,
        )
