"""Every config option the pipeline accepts, and its default value. This is the
only place defaults are defined: an option listed in OPTIONS_MAP but not in
DEFAULT_OPTIONS is required. Imports nothing from the package, so any module can
use it.
"""

import os

# Resolve bundled scripts/models relative to this package, so the pipeline
# works regardless of the current working directory.
_PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))

OPTIONS_MAP = {
    "segmentation": [
        "rerun_segmentation",
        "segmentation_column",
        "segmentation_name_suffix",
        "segmentation_method",
        "segmentation_channels",
        "pixelsize",
        "gaussian_filter_sigma",
        "model_path",
        "predict_on_tiles",
        "tiler_config",
        "enforce_n_channels",
        "scale_factor",
        "activation_layer",
        "batch_size",
        "cellpose_stitch_3D",
    ],
    "straightening": [
        "rerun_straightening",
        "straightening_source",
        "straightening_masks",
        "keep_biggest_object",
        "straightening_alignment",
        "cache_warper",
    ],
    "morphology_computation": [
        "rerun_morphology_computation",
        "morphology_computation_masks",
        "pixelsize",
        "morphological_features",
    ],
    "quality_control": [
        "rerun_quality_control",
        "qc_images",
        "qc_masks",
        "qc_model_path",
        "qc_import_eggs_from",
        "pixelsize",
    ],
    "molt_detection": [
        "rerun_molt_detection",
        "molt_detection_method",
        "molt_detection_columns",
        "molt_detection_model_path",
        "molt_detection_volume",  # deprecated, use "molt_detection_columns" instead
        "molt_detection_batch_size",
    ],
    "fluorescence_quantification": [
        "rerun_fluorescence_quantification",
        "fluorescence_quantification_source",
        "fluorescence_quantification_masks",
        "fluorescence_quantification_aggregations",
        "fluorescence_background_aggregation",
    ],
    "custom": [
        "rerun_custom",
        "custom_script_path",
        "custom_script_name",
        "custom_script_return_type",
        "custom_script_parameters",
        "custom_script_requires_gpu",
    ],
}

DEFAULT_OPTIONS = {
    "segmentation": {
        # default options for segmentation, allows user to make their config file shorter
        "rerun_segmentation": [False],
        "segmentation_column": ["raw"],
        "segmentation_name_suffix": [None],
        "gaussian_filter_sigma": [1.0],
        "predict_on_tiles": [False],
        "tiler_config": [None],
        "enforce_n_channels": [None],
        "activation_layer": [None],
        "model_path": [None],
        "batch_size": [1],
        "scale_factor": [1.0],
        "cellpose_stitch_3D": [True],
    },
    "straightening": {
        "rerun_straightening": [False],
        "keep_biggest_object": [False],
        "straightening_alignment": [None],
        "cache_warper": [False],
    },
    "morphology_computation": {
        "rerun_morphology_computation": [False],
        "morphological_features": [["volume", "length", "area"]],
    },
    "quality_control": {
        "rerun_quality_control": [False],
        "qc_import_eggs_from": [None],
        # only used by models trained with pixel sizes, see the QC worker
        "pixelsize": [None],
    },
    "molt_detection": {
        "rerun_molt_detection": [False],
        "molt_detection_method": ["deep_learning"],
        "molt_detection_model_path": [
            os.path.join(
                _PIPELINE_DIR, "defaults", "models", "molt_detection_model.ckpt"
            )
        ],
        "molt_detection_batch_size": [1],
        "molt_detection_volume": [
            None
        ],  # deprecated, use "molt_detection_columns" instead, this is for backward compatibility
    },
    "fluorescence_quantification": {
        "rerun_fluorescence_quantification": [False],
        "fluorescence_background_aggregation": ["median"],
    },
    "custom": {
        "rerun_custom": [False],
        "custom_script_requires_gpu": [False],
    },
    # Top-level keys shared by the whole run. Plain values, not one-per-block lists.
    # Filled into the config at startup by fill_global_defaults.
    "global": {
        "analysis_dir_name": "analysis",
        "raw_dir_name": "raw",
        "temp_dir": "temp_files",  # relative to the working directory
        "cleanup_on_success": False,
        "report_format": "csv",
        "get_experiment_time": True,
        # Low on purpose: this is almost pure IO, more workers can saturate the
        # storage.
        "experiment_time_n_jobs": 4,
        "overwrite_annotated_filemap": False,
        "rerun_mode": False,
        "rerun_max_time_after_m4": None,  # no limit
        "time_regex": r"Time(\d+)",
        "point_regex": r"Point(\d+)",
        "n_jobs": None,  # sbatch_cpus, else 1 (see fill_global_defaults)
        "backend": "slurm",
        "slurm_config": os.path.join(
            _PIPELINE_DIR, "defaults", "configs", "slurm_config.yaml"
        ),
        "python_command": None,  # depends on the backend (see get_python_command)
        "groups": None,
    },
}

# Top-level keys the user has to set.
REQUIRED_GLOBAL_KEYS = ("experiment_dir", "building_blocks")

# User-settable top-level keys that are not per-block options. validate_config
# rejects any key that is neither here, a per-block option (OPTIONS_MAP), nor an
# sbatch_* SLURM key.
GLOBAL_CONFIG_KEYS = frozenset(REQUIRED_GLOBAL_KEYS) | frozenset(
    DEFAULT_OPTIONS["global"]
)

# Every per-block option name, flattened across block types.
ALL_OPTION_KEYS = frozenset(
    option for options in OPTIONS_MAP.values() for option in options
)

# Option keys whose values are input files/dirs that must exist before the run.
# Only inputs the user supplies -- never a folder an earlier block produces.
PATH_OPTIONS = (
    "model_path",
    "qc_model_path",
    "molt_detection_model_path",
    "custom_script_path",
)

# Names cellpose accepts as model_path besides a file. It silently falls back to
# its default model on any other name.
CELLPOSE_MODELS = ("cpsam_v2", "cpsam", "cpdino", "cpdino-vitb")


def fill_global_defaults(config):
    """Copy of config with every missing or null global option set to its default."""
    config = dict(config)
    for option, default in DEFAULT_OPTIONS["global"].items():
        if config.get(option) is None:
            config[option] = default
    if config["n_jobs"] is None:
        config["n_jobs"] = config.get("sbatch_cpus") or 1
    return config
