import os
import sys
from pathlib import Path

import polars as pl
from align_toolbox.foundation.file_handling import read_filemap, write_filemap

sys.path.append(str(Path(__file__).parent.parent))
from align_pipeline.options import fill_global_defaults  # noqa: E402
from align_pipeline.utils import (  # noqa: E402
    get_experiment_time_from_filemap,
    remove_acquisition_dates_checkpoint,
)


def add_experiment_time(experiment_filemap_path, raw_dir_name=None, n_jobs=None):
    """Add the ExperimentTime column to a filemap (in place) if it has none."""
    experiment_filemap = read_filemap(experiment_filemap_path)
    if "ExperimentTime" in experiment_filemap.columns:
        print(f"{experiment_filemap_path} already has an ExperimentTime column")
        return

    config = fill_global_defaults(
        {
            "raw_dir_name": raw_dir_name,
            "report_subdir": os.path.dirname(experiment_filemap_path),
            "experiment_time_n_jobs": n_jobs,
        }
    )
    experiment_time = get_experiment_time_from_filemap(experiment_filemap, config)
    experiment_filemap = experiment_filemap.with_columns(
        pl.Series("ExperimentTime", experiment_time)
    )
    write_filemap(experiment_filemap, experiment_filemap_path)
    remove_acquisition_dates_checkpoint(config)


if __name__ == "__main__":
    experiment_path = (
        "/mnt/towbin.data/shared/spsalmon/20250127_ORCA_10x_chambers_for_lucien"
    )
    filemap_name = "analysis_filemap.csv"

    add_experiment_time(
        os.path.join(experiment_path, "analysis_sacha", "report", filemap_name)
    )
