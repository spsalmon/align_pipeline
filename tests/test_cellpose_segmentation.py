"""Cellpose segmentation, with the real argument handling but no network."""

import os
import pickle
import sys

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("align_toolbox")
models = pytest.importorskip("cellpose.models")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from align_pipeline.workers import segmentation_learning_based as worker  # noqa: E402


@pytest.fixture
def stitch_thresholds(monkeypatch):
    # Two objects per plane; records the stitch_threshold of each image.
    seen = []

    class FakeModel(models.CellposeModel):
        def __init__(self, gpu, pretrained_model):
            self.backbone = "sam_vitl"

        def _run_net(self, x, **kwargs):
            return np.zeros((2, *x.shape[:3])), np.zeros(x.shape[:3]), np.zeros(1)

        def _compute_masks(self, shape, *args, stitch_threshold, **kwargs):
            seen.append(stitch_threshold)
            masks = np.zeros(shape[:3], np.uint16)
            masks[:, 5:20, 5:20] = 1
            masks[:, 30:50, 30:50] = 2
            return masks

    monkeypatch.setattr(models, "CellposeModel", FakeModel)
    return seen


def _segment(tmp_path, shape, axes, channels=(0,), stitch=True, unreadable=False):
    # Segment two images, returning the output paths.
    rng = np.random.default_rng(0)
    inputs = [[str(tmp_path / f"{i}.ome.tiff")] for i in range(2)]
    outputs = [str(tmp_path / "seg" / f"{i}.ome.tiff") for i in range(2)]
    for (path,) in inputs:
        image = rng.integers(0, 999, shape, dtype=np.uint16)
        tifffile.imwrite(path, image, ome=True, metadata={"axes": axes})
    if unreadable:
        inputs.insert(1, [str(tmp_path / "bad.ome.tiff")])
        outputs.insert(1, str(tmp_path / "seg" / "bad.ome.tiff"))
        (tmp_path / "bad.ome.tiff").write_text("not a tiff")

    block_config = {
        "segmentation_method": "cellpose",
        "segmentation_channels": list(channels),
        "model_path": "cpsam_v2",
        "batch_size": 8,
        "cellpose_stitch_3D": stitch,
    }
    paths = []
    for name, obj in (("in", inputs), ("out", outputs), ("cfg", block_config)):
        paths.append(str(tmp_path / f"{name}.pkl"))
        with open(paths[-1], "wb") as f:
            pickle.dump(obj, f)
    worker.main(*paths, n_jobs=1)
    return outputs


@pytest.mark.parametrize("stitch", [True, False])
@pytest.mark.parametrize(
    "shape, axes, channels, output_axes",
    [
        ((64, 80), "YX", [0], "YX"),
        ((2, 64, 80), "CYX", [1], "YX"),
        ((2, 64, 80), "CYX", [0, 1], "YX"),
        ((5, 2, 64, 80), "ZCYX", [0], "ZYX"),
        ((5, 2, 64, 80), "ZCYX", [0, 1], "ZYX"),
        ((5, 2, 64, 80), "TCYX", [0], "TYX"),
    ],
)
def test_labels_are_saved(
    tmp_path, stitch_thresholds, shape, axes, channels, output_axes, stitch
):
    for output in _segment(tmp_path, shape, axes, channels, stitch):
        with tifffile.TiffFile(output) as tif:
            assert tif.series[0].axes == output_axes
            mask = tif.asarray()
        assert mask.shape[-2:] == (64, 80)
        assert np.unique(mask).tolist() == [0, 1, 2]
    # Only stacks are stitched, and only when asked to.
    stitched = stitch and len(output_axes) == 3
    assert stitch_thresholds == [0.25 if stitched else 0.0] * 2


def test_unreadable_image_is_skipped(tmp_path, stitch_thresholds):
    outputs = _segment(tmp_path, (64, 80), "YX", unreadable=True)
    assert [os.path.exists(o) for o in outputs] == [True, False, True]


def test_other_loading_errors_are_raised(tmp_path, stitch_thresholds):
    # A channel the images do not have must stop the job, not hang it.
    with pytest.raises(IndexError):
        _segment(tmp_path, (2, 64, 80), "CYX", channels=[7])


def test_validate_config_model_names(tmp_path):
    from align_pipeline.building_blocks import validate_config
    from align_pipeline.options import CELLPOSE_MODELS, fill_global_defaults

    assert set(CELLPOSE_MODELS) == set(models.MODEL_NAMES)
    config = fill_global_defaults(
        {
            "experiment_dir": str(tmp_path),
            "building_blocks": ["segmentation"],
            "pixelsize": [0.65],
            "segmentation_method": ["cellpose"],
            "segmentation_channels": [[0]],
            "model_path": ["cpsam_v2"],
        }
    )
    validate_config(config)
    with pytest.raises(ValueError, match="'model_path' file does not exist"):
        validate_config(config | {"model_path": ["cpsam_v3"]})
    with pytest.raises(ValueError, match="'model_path' file does not exist"):
        validate_config(config | {"segmentation_method": ["deep_learning"]})
