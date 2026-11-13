# Gathering a Quality Control Dataset

The quality-control (QC) classifier decides, for each worm image, whether the
segmentation is a valid **worm**, an **egg**, or an **error**. Training it starts
by building a labelled image dataset drawn from many already-analysed
experiments.

The gathering step (`get_qc_data.py`) scans the storage cluster for experiments
that match your criteria, turns each into candidate samples, balances them by
class, and copies the selected images and masks into a dataset directory ready
for annotation and training.

The script lives in `training/classification/`, with example configs under
`training/classification/configs/`.

## Two modes

- **Labelled mode** (`class_proportions` is set): the script uses the existing
  growth curves and QC annotations to propose class labels. It fits a smooth
  growth curve per point, flags timepoints whose residual exceeds a quantile
  `threshold` as `potential_error`, keeps confirmed `error` annotations, and
  subsamples `good` points. Eggs (frames QC labelled `egg`, plus every frame
  before `HatchTime` that is not a confirmed error) are left out of the growth
  curve, the same way frames after adulthood are, so an egg is only ever
  sampled as `egg`. Images are then sampled to match `class_proportions`
  (and `stage_proportions`, if set).
- **Unlabelled mode** (`class_proportions: null`): the script simply samples
  valid images (non-NaN, non-zero volume where available) to reach the requested
  size, labelling everything `unknown` for manual annotation later.

## Example configuration

An example configuration lives under
`training/classification/configs/qc_dataset_config.yaml`; the block below is
an illustrative, trimmed version.

```yaml
storage_path: "/mnt/towbin.data/shared"
valid_subdirectories: ["plenart", "kstojanovski"]

database_path: "/mnt/towbin.data/shared/spsalmon/towbinlab_classification_database/datasets/10x_pharynx_qc"

database_configs: {
  'pharynx': {
      'size': 2000,
      # 'stage_proportions': {'egg': 0.1, 'L1': 0.2, 'L2': 0.2, 'L3': 0.2, 'L4': 0.2, 'adult': 0.1},
      'channel': [0],
      'strains': ["186", "160", "125", "318", "446"],
      'magnifications': ["10x"],
  },
}

class_proportions: {"error": 0.0, "potential_error": 0.5, "good": 0.5, "egg": 0.0}
lambda: 0.0075
threshold: 0.90

extra_adulthood_time: 40

valid_scopes: ["squid", "ti2"]
scopes_alt_names: {
  'crest': ['Crest', 'crest', 'CREST'],
  'squid': ['Squid', 'squid', 'SQUID'],
  'ti2': ['Ti2', 'ti2', 'TI2', 'orca', 'Orca', 'ORCA'],
  'ziva': ['ziva', 'ZIVA', 'Ziva']
}

keywords_to_exclude: ["exclude", "fail", "failure", "crash"]
keywords_to_include: []

experiments_to_consider: []
experiments_to_always_include: []
experiments_to_exclude: []
```

- **storage_path** : the root directory containing one subdirectory per
  experimentalist.
- **valid_subdirectories** : the experimentalist subdirectories to scan.
- **database_path** : where the dataset is written. One subdirectory is created
  per key in `database_configs`, each with `images/` and `masks/`.
- **database_configs** : one entry per sub-dataset to build. Each entry accepts:
  - **size** : the target number of images for that sub-dataset.
  - **channel** : the raw channel(s) to extract (0-indexed), the same for
    every experiment.
  - **organ** : alternative to `channel`. The organ name (e.g. `pharynx`) is
    looked up in `organ_channels` for each experiment, so the organ can sit in a
    different channel depending on the scope.
  - **strains** : optional list of strain numbers to restrict to.
  - **magnifications** : optional list of magnification strings to restrict to
    (e.g. `["10x"]`); case variations are generated automatically. Note the
    key is plural and takes a list — a singular `magnification: "10x"` entry is
    not read and silently disables the filter, so check older configs for it.
  - **stage_proportions** : optional. The target proportion of images from
    each developmental stage, in the same form as for the
    [segmentation dataset](https://spsalmon.github.io/align_pipeline/training/gatheringsegmentationdataset):
    `{'egg': 0.1, 'L1': 0.2, 'L2': 0.2, 'L3': 0.2, 'L4': 0.2, 'adult': 0.1}`
    (needs HatchTime and every molt) or `{'larva': 0.5, 'adult': 0.5}` (needs
    only M4). `adult` ends `extra_adulthood_time` frames after M4. Setting it
    restricts the scan to GUI-annotated filemaps (`analysis_filemap_annotated`),
    and frames of points whose stage boundaries are not annotated are not
    sampled. It combines with `class_proportions`: the `egg` stage holds only
    eggs, so its share is set here and the `egg` entry of `class_proportions`
    is ignored. Every other stage splits its images between the remaining
    classes of `class_proportions`, rescaled to sum to 1.
  - **scope_proportions** : optional. The target proportion of images from
    each microscope, keyed by the canonical scope names of `scopes_alt_names`
    (e.g. `{'squid': 0.5, 'ti2': 0.5}`). It combines with `stage_proportions`
    and `class_proportions`: each (scope, stage, class) group gets
    `size * scope_prop * stage_prop * class_prop` images.
    Microscopes missing from the mapping are left out of the dataset. Leave it
    out to sample regardless of the microscope.
- **class_proportions** : the target proportion of each class
  (`error`, `potential_error`, `good`, `egg`). Set to `null` for unlabelled
  mode.
- **lambda** : smoothing strength of the growth-curve smoother used to compute
  residuals (labelled mode only).
- **threshold** : residual quantile above which a timepoint is flagged
  `potential_error` (labelled mode only).
- **extra_adulthood_time** : how many frames after M4 to keep (points annotated
  with M4). Limits how far into adulthood images are sampled (labelled mode
  only).
- **valid_scopes** : only keep experiments whose directory name mentions one of
  these microscopes.
- **scopes_alt_names** : maps each canonical scope name to the spelling
  variations found in directory names.
- **keywords_to_exclude** / **keywords_to_include** : drop or force-keep
  experiments whose directory name contains these keywords.
- **experiments_to_consider** : if non-empty, scan only these exact experiment
  paths instead of walking `valid_subdirectories`.
- **experiments_to_always_include** / **experiments_to_exclude** : force-include
  or force-exclude experiments by name.

## Using an explicit list of filemaps

Instead of scanning the storage, you can list the filemaps directly, the same
way the plotting does. In that case `storage_path`, `valid_subdirectories`, the
keyword/strain/magnification filters and the experiment lists are ignored, and
`valid_scopes` is only used to name each experiment's microscope.

```yaml
database_configs: {
  'body': {'size': 2000, 'organ': 'body'},
  'pharynx': {'size': 2000, 'organ': 'pharynx'},
}

filemap_paths: [
  "/path/to/orca_experiment/analysis/report/analysis_filemap_annotated.parquet",
  "/path/to/squid_experiment/analysis/report/analysis_filemap_annotated.csv",
]

# one mapping for all filemaps, or one per filemap (same order)
organ_channels: [
  {'body': 'ch2', 'pharynx': 'ch1'},
  {'body': 'ch3', 'pharynx': 'ch2'},
]
```

Channels in `organ_channels` use the 1-indexed names from the filemap columns
(`ch2` means the `ch2_seg_str`, `ch2_raw_str` and `ch2_seg_str_qc` columns).
`organ_channels` also works with the scanning mode, but there it must be a
single mapping, since the number of filemaps found is not known in advance.
A full example is `training/classification/configs/yap_qc_dataset_config.yaml`.

## Running

This step reads many filemaps across the cluster, so it is submitted as a SLURM
job:

```bash
cd ~/align_pipeline/training/classification
bash run_gather_dataset.sh -c configs/qc_dataset_config.yaml
```

The output dataset directory is what you point the training step at. See
[training a quality control model](https://spsalmon.github.io/align_pipeline/training/trainingqcmodels).
