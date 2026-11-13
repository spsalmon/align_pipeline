"""Tests for the QC dataset gathering (training/classification/get_qc_data.py).

Covers the stage labelling, the removal of eggs from the growth curve and the
sampling that combines scope, stage and class proportions.
"""

import os
import sys

import pytest

pytest.importorskip("align_toolbox")
np = pytest.importorskip("numpy")
pl = pytest.importorskip("polars")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "training", "classification"))

import get_qc_data  # noqa: E402

STAGES = {"egg": 0.2, "L1": 0.2, "L2": 0.2, "L3": 0.2, "L4": 0.2}
HATCH, MOLTS = 20, {"M1": 60, "M2": 100, "M3": 140, "M4": 180}


def make_point_filemap(n_frames=200, point=0):
    time = np.arange(n_frames)
    return pl.DataFrame(
        {
            "Point": [point] * n_frames,
            "Time": time,
            "HatchTime": [HATCH] * n_frames,
            **{molt: [t] * n_frames for molt, t in MOLTS.items()},
        }
    )


def test_assign_stages_gives_each_frame_one_stage():
    filemap = make_point_filemap()
    stages = get_qc_data.assign_stages(filemap, STAGES, extra_adulthood_time=10)

    assert stages[HATCH - 1] == "egg"
    assert stages[HATCH] == "L1"
    assert stages[MOLTS["M1"]] == "L2"
    assert stages[MOLTS["M4"] - 1] == "L4"
    # the adult stage ends at M4 + extra_adulthood_time, inclusive
    assert stages[MOLTS["M4"] + 10] == "adult"
    assert stages[MOLTS["M4"] + 11] is None


def test_assign_stages_without_annotation_gives_no_stage():
    filemap = make_point_filemap().with_columns(pl.lit(None).alias("M2"))
    stages = get_qc_data.assign_stages(filemap, STAGES, extra_adulthood_time=10)

    assert stages[MOLTS["M1"] + 1] is None  # L2 ends at the missing M2
    assert stages[MOLTS["M2"] + 1] is None  # L3 starts at the missing M2
    assert stages[HATCH] == "L1"


def test_assign_stages_without_stage_proportions_is_unknown():
    stages = get_qc_data.assign_stages(make_point_filemap(), None, 10)
    assert set(stages) == {"unknown"}


def test_egg_mask_covers_qc_eggs_and_frames_before_hatch():
    time = np.arange(6)
    qc = np.array(["worm", "error", "egg", "worm", "egg", "worm"])
    eggs = get_qc_data.get_egg_mask(time, qc, hatch_time=3)
    # confirmed errors stay errors even before hatching
    assert eggs.tolist() == [True, False, True, False, True, False]
    assert get_qc_data.get_egg_mask(time, qc, None).tolist() == (qc == "egg").tolist()


def make_database():
    rows = []
    for stage in ["egg", "L1", "L2"]:
        classes = ["egg"] if stage == "egg" else ["good", "potential_error", "error"]
        for cls in classes:
            rows.extend(
                {
                    "Class": cls,
                    "Image": f"{stage}_{cls}_{i}",
                    "Microscope": "squid",
                    "Point": 0,
                    "Stage": stage,
                    "Mask": "mask",
                }
                for i in range(100)
            )
    return pl.DataFrame(rows, schema=get_qc_data.DATABASE_SCHEMA)


def count(sampled, **filters):
    for column, value in filters.items():
        sampled = sampled.filter(pl.col(column) == value)
    return sampled.height


def test_stage_proportions_set_the_number_of_eggs():
    sampled = get_qc_data.sample_database(
        make_database(),
        total_images=100,
        # the egg class proportion is ignored in stage proportion mode
        class_proportions={"good": 0.25, "potential_error": 0.25, "egg": 0.5},
        scope_proportions=None,
        stage_proportions={"egg": 0.2, "L1": 0.4, "L2": 0.4},
    )

    assert count(sampled, Class="egg") == 20
    # larval stages share their images between the non-egg classes
    for stage in ["L1", "L2"]:
        assert count(sampled, Stage=stage, Class="good") == 20
        assert count(sampled, Stage=stage, Class="potential_error") == 20
        assert count(sampled, Stage=stage, Class="error") == 0
    assert sampled.height == 100


def test_stage_proportions_without_classes():
    database = make_database().with_columns(pl.lit("unknown").alias("Class"))
    sampled = get_qc_data.sample_database(
        database, 50, None, {"squid": 1.0}, {"egg": 0.4, "L1": 0.6}
    )
    assert count(sampled, Stage="egg") == 20
    assert count(sampled, Stage="L1") == 30
    assert count(sampled, Stage="L2") == 0


def test_class_proportions_without_stages_are_unchanged():
    sampled = get_qc_data.sample_database(
        make_database(), 100, {"egg": 0.3, "good": 0.7}, None, None
    )
    assert count(sampled, Class="egg") == 30
    assert count(sampled, Class="good") == 70


def write_experiment(tmp_path):
    """Write a two-point filemap whose image and mask files exist."""
    rng = np.random.default_rng(0)
    n_frames = 200
    report_dir = tmp_path / "20250101_squid_10x_exp" / "analysis" / "report"
    report_dir.mkdir(parents=True)
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    frames = []
    for point in range(2):
        time = np.arange(n_frames)
        volume = 1000 * np.exp(time / 60) * (1 + rng.normal(0, 0.05, n_frames))
        qc = np.full(n_frames, "worm", dtype=object)
        # QC caught some eggs but not all of them
        qc[: HATCH // 2] = "egg"
        volume[:HATCH] = 500
        qc[[30, 90, 150]] = "error"
        volume[[30, 90, 150]] *= 3
        raw, seg = [], []
        for t in time:
            for kind, paths in [("raw", raw), ("seg", seg)]:
                path = image_dir / f"{kind}_p{point}_t{t}.tiff"
                path.touch()
                paths.append(str(path))
        frames.append(
            make_point_filemap(n_frames, point).with_columns(
                pl.Series("ExperimentTime", time * 600.0),
                pl.Series("analysis/ch1_raw_str", raw),
                pl.Series("analysis/ch1_seg_str", seg),
                pl.Series("ch1_seg_str_volume", volume),
                pl.Series("ch1_seg_str_qc", qc.astype(str)),
            )
        )
    filemap_path = report_dir / "analysis_filemap_annotated.parquet"
    pl.concat(frames).write_parquet(filemap_path)
    return str(filemap_path)


@pytest.mark.parametrize("stage_proportions", [None, STAGES])
def test_gathered_eggs_are_never_duplicated(tmp_path, stage_proportions):
    np.random.seed(0)
    database = get_qc_data.get_images_from_filemap(
        write_experiment(tmp_path),
        {"stage_proportions": stage_proportions},
        ["squid"],
        variation_to_unified_scope_name={},
        channel_name="ch1",
        threshold=0.9,
        extra_adulthood_time=10,
        get_classes=True,
    )

    assert database.height > 0
    assert database["Image"].is_unique().all()

    egg_images = {
        f"raw_p{p}_t{t}.tiff" for p in range(2) for t in range(HATCH)
    }  # every frame before hatching, whether QC caught it or not
    names = database.with_columns(pl.col("Image").str.split("/").list.last())
    eggs = names.filter(pl.col("Class") == "egg")
    assert set(eggs["Image"]) == egg_images
    assert set(names.filter(pl.col("Class") != "egg")["Image"]).isdisjoint(egg_images)
    assert count(database, Class="error") == 6
    assert count(database, Class="potential_error") > 0

    if stage_proportions is None:
        assert set(database["Stage"]) == {"unknown"}
    else:
        assert set(eggs["Stage"]) == {"egg"}
        assert "egg" not in set(database.filter(pl.col("Class") != "egg")["Stage"])
