"""Tests for the straightening warper cache (cache_warper) on synthetic stacks."""

import os
import pickle

import numpy as np
import pytest
from tifffile import imread, imwrite

from align_pipeline.workers import straightening

N_PLANES = 4
N_IMAGES = 2


def _worm_mask(shift):
    """A thick sinusoidal band, shifted a little per plane like a moving worm."""
    yy, xx = np.mgrid[0:96, 0:256]
    centre = 48 + 12 * np.sin((xx + shift) / 40)
    mask = (np.abs(yy - centre) < 9) & (xx > 25) & (xx < 230)
    return mask.astype(np.uint8)


def _write_dataset(root):
    rng = np.random.default_rng(0)
    raw_dir, mask_dir = root / "raw", root / "analysis" / "ch2_seg"
    raw_dir.mkdir()
    mask_dir.mkdir(parents=True)
    for i in range(N_IMAGES):
        name = f"Time{i:05d}_Point0000.tiff"
        mask = np.stack([_worm_mask(2 * z + i) for z in range(N_PLANES)])
        texture = rng.integers(0, 200, size=mask.shape)
        m = mask.astype(np.int64)
        raw = np.stack([m * 1000 + texture, m * 500 + texture], axis=1)
        imwrite(
            raw_dir / name,
            raw.astype(np.uint16),
            imagej=True,
            metadata={"axes": "ZCYX"},
        )
        imwrite(mask_dir / name, mask, imagej=True, metadata={"axes": "ZYX"})
    return raw_dir, mask_dir


def _run_block(tmp_path, source_dir, mask_dir, out_name, channels, cache_warper):
    names = sorted(os.listdir(mask_dir))
    out_dir = tmp_path / "analysis" / out_name
    inputs = [
        {
            "source_image_path": str(source_dir / n),
            "mask_path": str(mask_dir / n),
            "alignment_image_path": str(tmp_path / "raw" / n),
        }
        for n in names
    ]
    outputs = [str(out_dir / n) for n in names]
    block_config = {
        "straightening_source": [str(source_dir), channels],
        "straightening_alignment": ["raw", 0],
        "keep_biggest_object": True,
        "cache_warper": cache_warper,
    }
    paths = []
    for name, obj in [("in", inputs), ("out", outputs), ("cfg", block_config)]:
        path = tmp_path / f"{out_name}_{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        paths.append(str(path))
    # n_jobs is divided by 4 for stacks; fewer than 4 must still leave one worker
    straightening.main(*paths, n_jobs=2)
    return [imread(o) for o in outputs]


@pytest.fixture
def dataset(tmp_path):
    return _write_dataset(tmp_path)


def test_cache_is_shared_across_blocks_and_matches_uncached(tmp_path, dataset):
    raw_dir, mask_dir = dataset
    cache_path = straightening.warper_cache_path(str(mask_dir / "x.tiff"))
    assert cache_path == str(tmp_path / "analysis" / "ch2_seg_warpers.pkl")

    raw_cached = _run_block(tmp_path, raw_dir, mask_dir, "raw_str", [0, 1], True)
    cache, n_records = straightening.load_warper_cache(cache_path)
    assert len(cache) == n_records == N_IMAGES

    # the mask block registers on the same raw channel, so it reuses every warper
    mtime = os.path.getmtime(cache_path)
    seg_cached = _run_block(tmp_path, mask_dir, mask_dir, "seg_str", None, True)
    assert os.path.getmtime(cache_path) == mtime
    assert straightening.load_warper_cache(cache_path)[1] == N_IMAGES

    raw_plain = _run_block(tmp_path, raw_dir, mask_dir, "raw_plain", [0, 1], False)
    seg_plain = _run_block(tmp_path, mask_dir, mask_dir, "seg_plain", None, False)
    for cached, plain in zip(raw_cached + seg_cached, raw_plain + seg_plain):
        assert cached.shape == plain.shape
        np.testing.assert_array_equal(cached, plain)
    # cached raw and mask outputs overlay plane for plane
    assert raw_cached[0].shape[-2:] == seg_cached[0].shape[-2:]


def test_changed_mask_invalidates_its_warper(tmp_path, dataset):
    raw_dir, mask_dir = dataset
    _run_block(tmp_path, raw_dir, mask_dir, "raw_str", [0, 1], True)
    cache_path = straightening.warper_cache_path(str(mask_dir / "x.tiff"))
    before, _ = straightening.load_warper_cache(cache_path)

    changed = sorted(os.listdir(mask_dir))[0]
    mask = imread(mask_dir / changed)
    imwrite(mask_dir / changed, mask, imagej=True, metadata={"axes": "ZYX"})
    os.utime(mask_dir / changed, ns=(1, 1))

    _run_block(tmp_path, mask_dir, mask_dir, "seg_str", None, True)
    after, n_records = straightening.load_warper_cache(cache_path)
    assert n_records == N_IMAGES + 1
    changed_keys = [k for k in after if k[0] == str(mask_dir / changed)]
    assert len(changed_keys) == 1
    assert after[changed_keys[0]][0] != before[changed_keys[0]][0]


def test_truncated_cache_record_is_dropped(tmp_path, dataset):
    raw_dir, mask_dir = dataset
    _run_block(tmp_path, raw_dir, mask_dir, "raw_str", [0, 1], True)
    cache_path = straightening.warper_cache_path(str(mask_dir / "x.tiff"))
    size = os.path.getsize(cache_path)
    # a job killed mid-write leaves part of a record behind
    with open(cache_path, "r+b") as f:
        f.truncate(size - 10)

    cache, n_records = straightening.load_warper_cache(cache_path)
    assert len(cache) == n_records == N_IMAGES - 1
    # the partial record is cut off so new records append cleanly
    _run_block(tmp_path, mask_dir, mask_dir, "seg_str", None, True)
    cache, n_records = straightening.load_warper_cache(cache_path)
    assert len(cache) == n_records == N_IMAGES


def test_compaction_drops_superseded_records(tmp_path):
    cache_path = str(tmp_path / "ch2_seg_warpers.pkl")
    cache = {("m", None, None): ("fp", "warper")}
    records = [(("m", None, None), f"fp{i}", "warper") for i in range(3)]
    straightening.append_warper_records(cache_path, cache, iter(records))
    assert straightening.load_warper_cache(cache_path)[1] == 3
    straightening.write_warper_cache(cache_path, cache)
    cache, n_records = straightening.load_warper_cache(cache_path)
    assert n_records == 1 and cache[("m", None, None)][0] == "fp2"


def test_one_warper_per_mask_and_alignment(tmp_path, dataset):
    # the warper holds the plane registration, so the same mask registered on a
    # different alignment channel gets its own warper
    raw_dir, mask_dir = dataset
    _run_block(tmp_path, raw_dir, mask_dir, "raw_str", [0, 1], True)
    cache_path = straightening.warper_cache_path(str(mask_dir / "x.tiff"))

    names = sorted(os.listdir(mask_dir))
    inputs = [
        {
            "source_image_path": str(raw_dir / n),
            "mask_path": str(mask_dir / n),
            "alignment_image_path": str(raw_dir / n),
        }
        for n in names
    ]
    outputs = [str(tmp_path / "analysis" / "raw_str_c1" / n) for n in names]
    block_config = {
        "straightening_source": [str(raw_dir), [0, 1]],
        "straightening_alignment": ["raw", 1],
        "keep_biggest_object": True,
        "cache_warper": True,
    }
    paths = []
    for name, obj in [("in", inputs), ("out", outputs), ("cfg", block_config)]:
        path = tmp_path / f"c1_{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        paths.append(str(path))
    straightening.main(*paths, n_jobs=4)

    cache, n_records = straightening.load_warper_cache(cache_path)
    assert len(cache) == n_records == 2 * N_IMAGES
    assert {k[2] for k in cache} == {0, 1}
