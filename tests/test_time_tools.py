"""Tests for the standalone tools that extract ExperimentTime."""

import os
import runpy
import sys
from datetime import datetime, timedelta

import pytest

pytest.importorskip("align_toolbox")
np = pytest.importorskip("numpy")
pl = pytest.importorskip("polars")
sio = pytest.importorskip("scipy.io")
tifffile = pytest.importorskip("tifffile")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tools.extract_time_from_filemap import add_experiment_time  # noqa: E402


def _write_raw(raw_dir):
    raw_dir.mkdir()
    for time in range(3):
        for point in range(2):
            date = datetime(2026, 1, 1) + timedelta(minutes=10 * time, seconds=point)
            tifffile.imwrite(
                str(raw_dir / f"Time{time}_Point{point}.ome.tiff"),
                np.zeros((8, 8), dtype=np.uint16),
                metadata={"axes": "YX", "AcquisitionDate": date.isoformat()},
            )


@pytest.mark.parametrize("extension", ["csv", "parquet"])
def test_add_experiment_time(tmp_path, extension):
    from align_toolbox.foundation.file_handling import (
        get_dir_filemap,
        read_filemap,
        write_filemap,
    )

    _write_raw(tmp_path / "raw")
    report = tmp_path / "report"
    report.mkdir()
    path = str(report / f"analysis_filemap.{extension}")
    filemap = get_dir_filemap(str(tmp_path / "raw")).rename({"ImagePath": "raw"})
    write_filemap(filemap, path)

    add_experiment_time(path, n_jobs=2)
    result = read_filemap(path)
    assert result.drop("ExperimentTime").equals(filemap)
    assert result["ExperimentTime"].to_list() == [0, 600, 1200] * 2
    assert os.listdir(report) == [os.path.basename(path)]


def test_convert_matlab_experiment(tmp_path):
    # The tool is configured by editing the file: run a copy with edited settings.
    _write_raw(tmp_path / "raw")
    report = tmp_path / "analysis" / "report"
    report.mkdir(parents=True)
    for name, offset in (
        ("ch1_il_strS_cor_sec2_validlength.mat", 0),
        ("ch2_sobel_str_molts_nw_cor_sec2_validlength.mat", 10),
    ):
        sio.savemat(
            report / name,
            {
                "vol": np.arange(6.0).reshape(2, 3) + offset,
                "len": np.arange(6.0).reshape(2, 3),
                "strClass": np.array([["w", "e", "o"], ["w", "w", " "]]),
                "ecdys": np.array([[1, 2, 3, np.nan, np.nan], [1, 2, 3, 3, 3.0]]),
            },
        )

    with open(os.path.join(REPO_ROOT, "tools", "convert_matlab_experiment.py")) as f:
        lines = f.read().splitlines()
    settings = {
        "    experiment_dir = ": repr(str(tmp_path)),
        "    extract_experiment_time = ": "True",
        "    add_raw = ": "True",
    }
    for prefix, value in settings.items():
        (index,) = (i for i, line in enumerate(lines) if line.startswith(prefix))
        lines[index] = prefix + value
    script = tmp_path / "convert.py"
    script.write_text("\n".join(lines))
    runpy.run_path(str(script), run_name="__main__")

    result = pl.read_csv(report / "analysis_filemap.csv")
    assert result["Point"].to_list() == [0, 0, 0, 1, 1, 1]
    assert result["ch1_seg_str_volume"].to_list() == [0, 1, 2, 3, 4, 5]
    assert result["ch2_seg_str_volume"].to_list() == [10, 11, 12, 13, 14, 15]
    expected_types = ["worm", "egg", "error", "worm", "worm", "error"]
    assert result["ch1_seg_str_worm_type"].to_list() == expected_types
    assert result["M3"].to_list() == [None] * 3 + [2] * 3
    assert result["ExperimentTime"].to_list() == [0, 600, 1200] * 2
    assert not (report / "acquisition_dates_partial.parquet").exists()
