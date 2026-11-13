"""Developmental stage boundaries shared by the dataset gathering scripts.

Both the segmentation and the QC dataset gathering balance their datasets with a
``stage_proportions`` mapping. Its keys select how stages are delimited:

- ``larva`` and ``adult``: only M4 is needed. ``larva`` spans 0 to M4.
- ``L1`` to ``L4`` (plus optional ``egg`` and ``adult``): HatchTime and all
  molts are needed. ``egg`` spans 0 to HatchTime.

``adult`` always ends ``extra_adulthood_time`` frames after M4.
"""

import numpy as np

LARVAL_STAGES = ["L1", "L2", "L3", "L4"]


def is_missing(value):
    # polars returns nulls as None, which np.isnan does not accept
    return value is None or (isinstance(value, float) and np.isnan(value))


def get_point_value(filemap, column):
    """Return the value of ``column`` for a single point's filemap, or None.

    Annotations such as HatchTime or M1 are the same on every row of a point.
    """
    if column not in filemap.columns or filemap.height == 0:
        return None
    return filemap.get_column(column)[0]


def get_stage_boundaries(filemap, stage_proportions, extra_adulthood_time):
    """Return ``(times, stages)`` for a single point's filemap.

    Stage ``stages[i]`` spans ``times[i]`` to ``times[i + 1]``. A boundary is
    None when its annotation is missing, in which case the stages it delimits
    cannot be located.
    """
    stage_keys = stage_proportions.keys()
    m4 = get_point_value(filemap, "M4")
    adult_end = None if is_missing(m4) else m4 + extra_adulthood_time

    if "larva" in stage_keys and "adult" in stage_keys:
        # handle experiments where only m4 is annotated
        return [0, m4, adult_end], ["larva", "adult"]

    if all(stage in stage_keys for stage in LARVAL_STAGES):
        # handle experiments where all larval stages are annotated
        hatch_time, m1, m2, m3 = (
            get_point_value(filemap, column)
            for column in ["HatchTime", "M1", "M2", "M3"]
        )
        times = [0, hatch_time, m1, m2, m3, m4, adult_end]
        return times, ["egg", *LARVAL_STAGES, "adult"]

    raise ValueError(
        "stage_proportions must contain 'larva' and 'adult', or 'L1' to "
        f"'L4', got {list(stage_keys)}"
    )
