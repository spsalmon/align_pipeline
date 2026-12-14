"""Tests for the ExperimentTime extraction: worker cap, checkpoint and resume."""

import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("align_toolbox")
pl = pytest.importorskip("polars")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from align_pipeline import init_pipeline, utils  # noqa: E402
from align_pipeline.options import fill_global_defaults  # noqa: E402

T0 = datetime(2026, 1, 1, 12)


@pytest.fixture
def reads(monkeypatch):
    # Fake reader, in-process (n_jobs=1) so the calls can be recorded. The scope
    # stalls for 7 minutes before time point 2.
    calls = []

    def fake_date(path):
        calls.append(path)
        time, point = (int(x) for x in path.split("_"))
        return T0 + timedelta(
            minutes=10 * time + (7 if time >= 2 else 0), seconds=point
        )

    monkeypatch.setattr(utils, "get_acquisition_date", fake_date)
    monkeypatch.setattr(utils, "ACQUISITION_DATE_BATCH_SIZE", 2)
    return calls


def _filemap():
    rows = [(t, p, f"{t}_{p}") for p in range(2) for t in range(3)]
    return pl.DataFrame(rows, schema=["Time", "Point", "raw"], orient="row")


def _config(tmp_path):
    return fill_global_defaults(
        {"report_subdir": str(tmp_path), "experiment_time_n_jobs": 1}
    )


def test_every_image_is_read_and_stalls_are_kept(tmp_path, reads):
    result = utils.get_experiment_time_from_filemap(_filemap(), _config(tmp_path))
    assert result.to_list() == [0, 600, 1620] * 2
    assert sorted(reads) == sorted(_filemap()["raw"].to_list())


def test_interrupted_extraction_resumes(tmp_path, reads, monkeypatch):
    working = utils.get_acquisition_date

    def killed(path):
        if len(reads) == 4:
            raise KeyboardInterrupt
        return working(path)

    monkeypatch.setattr(utils, "get_acquisition_date", killed)
    with pytest.raises(KeyboardInterrupt):
        utils.get_experiment_time_from_filemap(_filemap(), _config(tmp_path))
    assert len(reads) == 4

    monkeypatch.setattr(utils, "get_acquisition_date", working)
    result = utils.get_experiment_time_from_filemap(_filemap(), _config(tmp_path))
    assert result.to_list() == [0, 600, 1620] * 2
    assert len(reads) == 6  # only the two remaining files were read


def test_corrupt_checkpoint_is_ignored(tmp_path, reads):
    config = _config(tmp_path)
    with open(utils.get_acquisition_dates_checkpoint_path(config), "w") as f:
        f.write("not a parquet file")
    result = utils.get_experiment_time_from_filemap(_filemap(), config)
    assert result.to_list() == [0, 600, 1620] * 2


def test_unreadable_dates_are_retried_and_null_paths_skipped(tmp_path, monkeypatch):
    calls = []

    def fake_date(path):
        calls.append(path)
        if path == "bad":
            return None
        return T0.replace(tzinfo=timezone(timedelta(hours=2)))

    monkeypatch.setattr(utils, "get_acquisition_date", fake_date)
    checkpoint = str(tmp_path / "dates.parquet")
    for _ in range(2):
        dates = utils.get_acquisition_dates(["good", None, "bad"], 1, checkpoint)
        assert dates == [T0 - timedelta(hours=2), None, None]
    assert calls == ["good", "bad", "bad"]


@pytest.mark.parametrize(
    "extra, expected",
    [({}, 4), ({"n_jobs": 32}, 4), ({"experiment_time_n_jobs": 8}, 8)],
)
def test_worker_cap_comes_from_its_own_key(monkeypatch, extra, expected):
    seen = {}

    def fake_dates(raw_files, n_jobs, checkpoint_path):
        seen.update(n_jobs=n_jobs, checkpoint_path=checkpoint_path)
        return [T0] * len(raw_files)

    monkeypatch.setattr(utils, "get_acquisition_dates", fake_dates)
    utils.get_experiment_time_from_filemap(_filemap(), fill_global_defaults(extra))
    assert seen == {"n_jobs": expected, "checkpoint_path": None}


def test_filemap_gets_times_and_checkpoint_is_removed(tmp_path):
    # Real OME-TIFFs read by real worker processes.
    tifffile = pytest.importorskip("tifffile")
    np = pytest.importorskip("numpy")
    raw, report = tmp_path / "raw", tmp_path / "report"
    raw.mkdir()
    report.mkdir()
    for time in range(3):
        date = (T0 + timedelta(minutes=10 * time)).isoformat()
        tifffile.imwrite(
            str(raw / f"Time{time}_Point0.ome.tiff"),
            np.zeros((8, 8), dtype=np.uint16),
            metadata={"axes": "YX", "AcquisitionDate": date},
        )
    config = fill_global_defaults(
        {
            "report_subdir": str(report),
            "raw_subdir": str(raw),
            "experiment_time_n_jobs": 2,
        }
    )
    filemap, _ = init_pipeline.build_or_load_filemap(config)
    assert filemap["ExperimentTime"].to_list() == [0, 600, 1200]
    assert os.listdir(report) == ["analysis_filemap.csv"]


def test_validate_config_accepts_experiment_time_n_jobs(tmp_path):
    from align_pipeline.building_blocks import validate_config

    config = {
        "experiment_dir": str(tmp_path),
        "building_blocks": ["molt_detection"],
        "molt_detection_columns": [["volume"]],
        "experiment_time_n_jobs": 4,
    }
    validate_config(fill_global_defaults(config))
