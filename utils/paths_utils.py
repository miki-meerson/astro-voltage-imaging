"""Every path of the experiment folder and of an STA run, built in ONE place.

Design: a path is a PathKind (which file or folder it is) hung on an anchor (the folder it is relative to) with a name template made from
utils/globals_utils.py. One function, path_for(kind, anchor_path, **fields), builds any of them; there is no function per file. To add a
file, add one member to PathKind and one line to _REGISTRY. Importable without Flask or the app (the cluster jobs use it).

Anchors: EXPERIMENT (the experiment folder), RUN (the folder of an app run), STA_RUN (the folder of an STA run) and STA_ANALYSIS
(<STA run>/sta_algorithm_home/sta-analysis).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

from utils import globals_utils as g


class Anchor(Enum):
    EXPERIMENT = "experiment folder"
    RUN = "run folder"
    STA_RUN = "STA run folder"
    STA_ANALYSIS = "STA analysis folder"
    PROJECT = "project folder"
    OUTPUT_ROOT = "outputs root (runtime/outputs or the test outputs folder)"
    SUITE2P_PLANE0 = "Suite2p plane0 folder"
    MOTION_CORRECTED = "motion_corrected folder"
    DATA_ROOT = "data root (the folder the experiments are in)"


class PathKind(Enum):
    # anchored on the experiment folder
    PIPELINE_RESULTS = auto()
    PB_CORRECTED_DIR = auto()
    MOTION_CORRECTED_DIR = auto()
    ASTRO_PB_MOVIE = auto()
    NEURON_PB_MOVIE = auto()
    BAD_SEGMENTS = auto()
    EXCLUDED_SEGMENTS = auto()
    SUITE2P_PLANE0 = auto()
    STA_MOVIE_TIF = auto()  # fields: hypothesis, cell, group, bin
    # preprocessing steps: what they write (anchor: experiment)
    SPLIT_DIR = auto()
    SPLIT_ASTRO_MOVIE = auto()
    SPLIT_NEURON_MOVIE = auto()
    MC_FILE = auto()  # fields: name (a file of the motion_corrected folder)
    QC_DIR = auto()
    QC_FILE = auto()  # fields: name (a file of the qc folder)
    PB_FILE = auto()  # fields: name (a file of the pb_corrected folder)
    # anchored on the folder of an app run
    RUN_STA_ANALYSIS = auto()  # <run>/sta-analysis (runs of the Anatomy Crop and Behavior Split steps keep files there)
    ANATOMY_CROP_PARAMS = auto()
    BEHAVIOR_SEGMENTS = auto()
    SPIKE_CELL_DIR = auto()  # fields: cell
    # anchored on the folder of an STA run
    STA_ALGORITHM_HOME = auto()
    STA_ANALYSIS = auto()
    # anchored on the STA analysis folder
    STA_SUMMARY_CSV = auto()
    CLUSTER_MAP_SUMMARY = auto()  # anchor: STA analysis folder
    GROUP_TEST = auto()
    GROUP_TEST_RECORDS = auto()
    CELL_DIR = auto()  # fields: cell
    ANATOMY_RESULT = auto()  # fields: cell
    MOTION_STA = auto()  # fields: cell
    # preprocessing: QC files (experiment folder), raw movie names, run-folder files, runner scripts (project folder)
    PB_QC_METRICS = auto()  # anchor: experiment; fields: pb_kind
    PB_QC_TRACE = auto()  # anchor: experiment; fields: pb_kind
    PB_QC_PLOT = auto()  # anchor: experiment; fields: pb_kind
    PREPROCESSING_STATE = auto()  # anchor: run
    PREPROCESSING_PARAMS_DIR = auto()  # anchor: run
    PREPROCESSING_PARAMS = auto()  # anchor: run; fields: run_id
    CLUSTER_JOB_ID = auto()  # anchor: run
    PREPROCESSING_SOURCE = auto()  # anchor: project
    PREPROCESSING_RUNNER = auto()  # anchor: project; fields: script
    # area 5: Suite2p outputs, motion-correction outputs, STA job files
    SUITE2P_ISCELL = auto()  # anchor: Suite2p plane0 folder
    SUITE2P_STAT = auto()  # anchor: Suite2p plane0 folder
    SUITE2P_F = auto()  # anchor: Suite2p plane0 folder
    SUITE2P_OPS = auto()  # anchor: Suite2p plane0 folder
    SUITE2P_FNEU = auto()  # anchor: Suite2p plane0 folder
    SUITE2P_SPKS = auto()  # anchor: Suite2p plane0 folder
    SUITE2P_MERGE_BACKUP = auto()  # anchor: experiment
    ROI_GROUPS_MERGED = auto()  # anchor: experiment
    MC_ASTRO_MEAN_IMAGE = auto()  # anchor: motion_corrected folder
    MC_NEURON_MEAN_IMAGE = auto()  # anchor: motion_corrected folder
    MC_SHIFTS = auto()  # anchor: experiment
    ROI_CLASSES = auto()  # anchor: experiment
    ROI_GROUPS = auto()  # anchor: experiment
    ROI_LABEL_DATASET = auto()  # anchor: data root
    BINNED_ASTRO_MOVIE = auto()  # anchor: experiment; fields: bin
    RUN_BEHAVIORAL_BINNED_MOVIE = auto()  # anchor: run; fields: group, bin
    RUN_BEHAVIORAL_BINNED_FRAMES = auto()  # anchor: run; fields: group, bin
    STA_USED_PARAMETERS_JSON = auto()  # anchor: STA analysis folder
    STA_USED_PARAMETERS_NPZ = auto()  # anchor: STA analysis folder
    MOTION_SERIES = auto()  # anchor: STA analysis folder
    GLOBAL_TRENDS = auto()  # anchor: STA analysis folder
    MEAN_ASTRO_BINNED = auto()  # anchor: STA analysis folder
    BASELINE_AVERAGE_MOVIE = auto()  # anchor: a temporary folder of the STA job
    STA_SKIPPED_BEHAVIORAL_GROUPS = auto()  # anchor: STA analysis folder
    NEURON_STA = auto()  # anchor: STA analysis folder; fields: cell, suffix
    SPIKE_PEAK_PARAMS = auto()  # anchor: run (spike run); fields: cell
    STA_MOVIE_NPY = auto()  # anchor: STA analysis folder; fields: cell, name, bin
    # experiment registry: files the validation looks for
    RAW_MOVIE = auto()  # anchor: experiment
    EXPERIMENT_XML = auto()  # anchor: experiment
    ONEP_RAW_VIDEO = auto()  # anchor: experiment
    ONEP_PB_QC_METRICS = auto()  # anchor: experiment (a 1P experiment: one channel, no suffix)
    ONEP_PB_QC_TRACE = auto()  # anchor: experiment
    ONEP_PB_QC_PLOT = auto()  # anchor: experiment
    LASER_DIR = auto()  # anchor: experiment
    LASER_WAVEFORMS = auto()  # anchor: experiment
    LASER_SUMMARY = auto()  # anchor: experiment
    TRIMMED_DIR = auto()  # anchor: experiment
    ONEP_STA_JOB_SCRIPT = auto()  # anchor: project
    ONEP_STA_SUMMARY = auto()  # anchor: run
    ONEP_STA_BACKGROUND = auto()  # anchor: run
    ONEP_STA_GROUP = auto()  # anchor: run; fields: group
    ONEP_ROI_SUMMARY = auto()  # anchor: run
    ONEP_ROI_TRACES = auto()  # anchor: run
    ONEP_TRACE_JOB_SCRIPT = auto()  # anchor: project
    ONEP_ROI_GROUP = auto()  # anchor: run; fields: group
    ONEP_ROI_SPLIT = auto()  # anchor: run; fields: group
    TRIMMED_LASER_WAVEFORMS = auto()  # anchor: experiment (the laser waveforms of the trimmed movie: the same names as LASER_*)
    TRIMMED_LASER_SUMMARY = auto()  # anchor: experiment
    HYPOTHESES_FILE = auto()  # anchor: project
    HYPOTHESES_EXAMPLE_FILE = auto()  # anchor: project
    # area 4: spike label files of a spike run (anchor: run; fields: cell)
    SPIKE_LABELS = auto()
    SPIKE_MANUAL_REVIEW = auto()

    # area 3 (runs / monitoring / adapters)
    RUN_STDOUT_LOG = auto()  # anchor: run
    RUN_STDERR_LOG = auto()  # anchor: run
    CLUSTER_STDOUT_LOG = auto()  # anchor: run
    CLUSTER_STDERR_LOG = auto()  # anchor: run
    RUN_METRICS_JSON = auto()  # anchor: run
    BEHAVIOR_SPEED_PNG = auto()  # anchor: run
    PREPROCESSING_STEP_LOG = auto()  # anchor: run; fields: step
    SPIKE_REVIEW_PNG = auto()  # anchor: run; fields: cell
    ANATOMY_CROP_PREVIEW_PNG = auto()  # anchor: run
    STA_JOB_PARAMS_EFFECTIVE = auto()  # anchor: run
    GROUP_TEST_STDOUT_LOG = auto()  # anchor: run
    GROUP_TEST_JOB_ID = auto()  # anchor: run
    CLUSTER_CODE = auto()  # anchor: project
    STA_JOB_SCRIPT = auto()  # anchor: project
    STA_ALGORITHM_SCRIPT = auto()  # anchor: project
    GROUP_TEST_JOB_SCRIPT = auto()  # anchor: project
    DECOMPOSITION_JOB_SCRIPT = auto()  # anchor: project
    DECOMPOSITION_CELL = auto()  # anchor: run; fields: cell
    DECOMPOSITION_SUMMARY = auto()  # anchor: run
    SNAPT_JOB_SCRIPT = auto()  # anchor: project
    SNAPT_CELL = auto()  # anchor: run; fields: cell
    SNAPT_SUMMARY = auto()  # anchor: run
    MOTION_REGRESSION_JOB_SCRIPT = auto()  # anchor: project
    MOTION_REGRESSION_RESULT = auto()  # anchor: run; fields: variant
    MOTION_REGRESSION_MOVIE = auto()  # anchor: run; fields: variant
    MOTION_REGRESSION_TRACES = auto()  # anchor: run
    MOTION_REGRESSION_SUMMARY = auto()  # anchor: run
    MOTION_COMPARISON = auto()  # anchor: run; fields: hypothesis
    RUN_DIR = auto()  # anchor: outputs root; fields: canonical_id, cell, step, run_id
    RUN_DIR_ATTEMPT = auto()  # anchor: outputs root; fields: canonical_id, cell, step, run_id, attempt

@dataclass(frozen=True)
class _Spec:
    anchor: Anchor
    parts: tuple[str, ...]  # path under the anchor; the {fields} are filled by path_for


_E, _R, _S, _A = Anchor.EXPERIMENT, Anchor.RUN, Anchor.STA_RUN, Anchor.STA_ANALYSIS
_P0, _MC = Anchor.SUITE2P_PLANE0, Anchor.MOTION_CORRECTED
_CELL = g.CELL_DIR_TEMPLATE

_REGISTRY: dict[PathKind, _Spec] = {
    PathKind.PIPELINE_RESULTS: _Spec(_E, (g.PIPELINE_RESULTS_DIR,)),
    PathKind.PB_CORRECTED_DIR: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.PB_CORRECTED_DIR)),
    PathKind.MOTION_CORRECTED_DIR: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.MOTION_CORRECTED_DIR)),
    PathKind.ASTRO_PB_MOVIE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.PB_CORRECTED_DIR, g.ASTRO_PB_MOVIE)),
    PathKind.NEURON_PB_MOVIE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.PB_CORRECTED_DIR, g.NEURON_PB_MOVIE)),
    PathKind.BAD_SEGMENTS: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR, g.BAD_SEGMENTS)),
    PathKind.EXCLUDED_SEGMENTS: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR, g.EXCLUDED_SEGMENTS)),
    PathKind.SUITE2P_PLANE0: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.FOR_SUITE2P_DIR, g.SUITE2P_DIR, g.PLANE0_DIR)),
    PathKind.STA_MOVIE_TIF: _Spec(_E, (g.STA_MOVIES_TIF_DIR, g.HYPOTHESIS_DIR_TEMPLATE, _CELL, g.STA_MOVIE_TIF_TEMPLATE)),
    PathKind.SPLIT_DIR: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.SPLIT_DIR)),
    PathKind.SPLIT_ASTRO_MOVIE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.SPLIT_DIR, g.SPLIT_ASTRO_MOVIE)),
    PathKind.SPLIT_NEURON_MOVIE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.SPLIT_DIR, g.SPLIT_NEURON_MOVIE)),
    PathKind.MC_FILE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.MOTION_CORRECTED_DIR, "{name}")),
    PathKind.QC_DIR: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR)),
    PathKind.QC_FILE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR, "{name}")),
    PathKind.PB_FILE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.PB_CORRECTED_DIR, "{name}")),
    PathKind.RUN_STA_ANALYSIS: _Spec(_R, (g.STA_ANALYSIS_DIR,)),
    PathKind.ANATOMY_CROP_PARAMS: _Spec(_R, (g.STA_ANALYSIS_DIR, g.ANATOMY_CROP_PARAMS)),
    PathKind.BEHAVIOR_SEGMENTS: _Spec(_R, (g.BEHAVIOR_SEGMENTS,)),
    PathKind.SPIKE_CELL_DIR: _Spec(_R, (_CELL,)),
    PathKind.STA_ALGORITHM_HOME: _Spec(_S, (g.STA_ALGORITHM_HOME_DIR,)),
    PathKind.STA_ANALYSIS: _Spec(_S, (g.STA_ALGORITHM_HOME_DIR, g.STA_ANALYSIS_DIR)),
    PathKind.STA_SUMMARY_CSV: _Spec(_A, (g.STA_SUMMARY_CSV,)),
    PathKind.CLUSTER_MAP_SUMMARY: _Spec(_A, (g.CLUSTER_MAP_SUMMARY,)),
    PathKind.GROUP_TEST: _Spec(_A, (g.GROUP_TEST,)),
    PathKind.GROUP_TEST_RECORDS: _Spec(_A, (g.GROUP_TEST_RECORDS,)),
    PathKind.CELL_DIR: _Spec(_A, (_CELL,)),
    PathKind.ANATOMY_RESULT: _Spec(_A, (_CELL, g.ANATOMY_RESULT)),
    PathKind.MOTION_STA: _Spec(_A, (_CELL, g.MOTION_STA)),
    PathKind.PB_QC_METRICS: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR, g.PB_QC_METRICS_TEMPLATE)),
    PathKind.PB_QC_TRACE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR, g.PB_QC_TRACE_TEMPLATE)),
    PathKind.PB_QC_PLOT: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR, g.PB_QC_PLOT_TEMPLATE)),
    PathKind.PREPROCESSING_STATE: _Spec(_R, (g.PREPROCESSING_STATE_FILE,)),
    PathKind.PREPROCESSING_PARAMS_DIR: _Spec(_R, (g.PREPROCESSING_PARAMS_DIR,)),
    PathKind.PREPROCESSING_PARAMS: _Spec(_R, (g.PREPROCESSING_PARAMS_DIR, g.PREPROCESSING_PARAMS_TEMPLATE)),
    PathKind.CLUSTER_JOB_ID: _Spec(_R, (g.CLUSTER_JOB_ID_FILE,)),
    PathKind.PREPROCESSING_SOURCE: _Spec(Anchor.PROJECT, g.PREPROCESSING_SOURCE_DIR),
    PathKind.PREPROCESSING_RUNNER: _Spec(Anchor.PROJECT, (*g.PREPROCESSING_SOURCE_DIR, g.PREPROCESSING_RUNNER_DIR, "{script}")),
    PathKind.SUITE2P_ISCELL: _Spec(_P0, (g.SUITE2P_ISCELL_FILE,)),
    PathKind.SUITE2P_STAT: _Spec(_P0, (g.SUITE2P_STAT_FILE,)),
    PathKind.SUITE2P_F: _Spec(_P0, (g.SUITE2P_F_FILE,)),
    PathKind.SUITE2P_OPS: _Spec(_P0, (g.SUITE2P_OPS_FILE,)),
    PathKind.SUITE2P_FNEU: _Spec(_P0, (g.SUITE2P_FNEU_FILE,)),
    PathKind.SUITE2P_SPKS: _Spec(_P0, (g.SUITE2P_SPKS_FILE,)),
    PathKind.SUITE2P_MERGE_BACKUP: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.FOR_SUITE2P_DIR, g.SUITE2P_DIR, g.SUITE2P_MERGE_BACKUP_DIR)),
    PathKind.ROI_GROUPS_MERGED: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.ROI_GROUP_DIR, g.ROI_GROUPS_MERGED_FILE)),
    PathKind.MC_ASTRO_MEAN_IMAGE: _Spec(_MC, (g.ASTRO_MEAN_IMAGE_FILE,)),
    PathKind.MC_NEURON_MEAN_IMAGE: _Spec(_MC, (g.NEURON_MEAN_IMAGE_FILE,)),
    PathKind.MC_SHIFTS: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.MOTION_CORRECTED_DIR, g.MOTION_SHIFTS_DIR, g.MOTION_SHIFTS_FILE)),
    PathKind.ROI_LABEL_DATASET: _Spec(Anchor.DATA_ROOT, (g.ROI_LABEL_DATASET_FILE,)),
    PathKind.ROI_CLASSES: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.ROI_CLASS_DIR, g.ROI_CLASSES_FILE)),
    PathKind.ROI_GROUPS: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.ROI_GROUP_DIR, g.ROI_GROUPS_FILE)),
    PathKind.BINNED_ASTRO_MOVIE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.PB_CORRECTED_DIR, g.BINNED_ASTRO_MOVIE_TEMPLATE)),
    PathKind.RUN_BEHAVIORAL_BINNED_MOVIE: _Spec(_R, (g.STA_ANALYSIS_DIR, g.BEHAVIORAL_BINNED_MOVIE_TEMPLATE)),
    PathKind.RUN_BEHAVIORAL_BINNED_FRAMES: _Spec(_R, (g.STA_ANALYSIS_DIR, g.BEHAVIORAL_BINNED_FRAMES_TEMPLATE)),
    PathKind.STA_USED_PARAMETERS_JSON: _Spec(_A, (g.STA_USED_PARAMETERS_JSON,)),
    PathKind.STA_USED_PARAMETERS_NPZ: _Spec(_A, (g.STA_USED_PARAMETERS_NPZ,)),
    PathKind.MOTION_SERIES: _Spec(_A, (g.MOTION_SERIES_FILE,)),
    PathKind.GLOBAL_TRENDS: _Spec(_A, (g.GLOBAL_TRENDS_FILE,)),
    PathKind.MEAN_ASTRO_BINNED: _Spec(_A, (g.MEAN_ASTRO_BINNED_FILE,)),
    PathKind.BASELINE_AVERAGE_MOVIE: _Spec(_A, (g.BASELINE_AVERAGE_MOVIE_FILE,)),
    PathKind.STA_SKIPPED_BEHAVIORAL_GROUPS: _Spec(_A, (g.STA_SKIPPED_BEHAVIORAL_GROUPS,)),
    PathKind.NEURON_STA: _Spec(_A, (_CELL, g.NEURON_STA_TEMPLATE)),
    PathKind.SPIKE_PEAK_PARAMS: _Spec(_R, (_CELL, g.PEAK_DETECTION_PARAMS_FILE)),
    PathKind.STA_MOVIE_NPY: _Spec(_A, (_CELL, g.STA_MOVIE_NPY_TEMPLATE)),
    PathKind.RAW_MOVIE: _Spec(_E, (g.RAW_MOVIE,)),
    PathKind.EXPERIMENT_XML: _Spec(_E, (g.EXPERIMENT_XML,)),
    PathKind.ONEP_RAW_VIDEO: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.ONEP_RAW_VIDEO)),
    PathKind.ONEP_PB_QC_METRICS: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR, g.ONEP_PB_QC_METRICS)),
    PathKind.ONEP_PB_QC_TRACE: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR, g.ONEP_PB_QC_TRACE)),
    PathKind.ONEP_PB_QC_PLOT: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.QC_DIR, g.ONEP_PB_QC_PLOT)),
    PathKind.LASER_DIR: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.LASER_DIR)),
    PathKind.LASER_WAVEFORMS: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.LASER_DIR, g.LASER_WAVEFORMS_FILE)),
    PathKind.LASER_SUMMARY: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.LASER_DIR, g.LASER_SUMMARY_FILE)),
    PathKind.TRIMMED_DIR: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.TRIMMED_DIR)),
    PathKind.ONEP_STA_JOB_SCRIPT: _Spec(Anchor.PROJECT, (g.CLUSTER_CODE_DIR, g.ONEP_STA_JOB_SCRIPT)),
    PathKind.ONEP_STA_SUMMARY: _Spec(_R, (g.ONEP_STA_SUMMARY_FILE,)),
    PathKind.ONEP_STA_BACKGROUND: _Spec(_R, (g.ONEP_STA_BACKGROUND_FILE,)),
    PathKind.ONEP_STA_GROUP: _Spec(_R, (g.ONEP_STA_GROUP_TEMPLATE,)),
    PathKind.ONEP_ROI_SUMMARY: _Spec(_R, (g.ONEP_ROI_SUMMARY_FILE,)),
    PathKind.ONEP_ROI_TRACES: _Spec(_R, (g.ONEP_ROI_TRACES_FILE,)),
    PathKind.ONEP_TRACE_JOB_SCRIPT: _Spec(Anchor.PROJECT, (g.CLUSTER_CODE_DIR, g.ONEP_TRACE_JOB_SCRIPT)),
    PathKind.ONEP_ROI_GROUP: _Spec(_R, (g.ONEP_ROI_GROUP_TEMPLATE,)),
    PathKind.ONEP_ROI_SPLIT: _Spec(_R, (g.ONEP_ROI_SPLIT_TEMPLATE,)),
    PathKind.TRIMMED_LASER_WAVEFORMS: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.TRIMMED_DIR, g.LASER_WAVEFORMS_FILE)),
    PathKind.TRIMMED_LASER_SUMMARY: _Spec(_E, (g.PIPELINE_RESULTS_DIR, g.TRIMMED_DIR, g.LASER_SUMMARY_FILE)),
    PathKind.HYPOTHESES_FILE: _Spec(Anchor.PROJECT, (g.HYPOTHESES_FILE,)),
    PathKind.HYPOTHESES_EXAMPLE_FILE: _Spec(Anchor.PROJECT, (g.HYPOTHESES_EXAMPLE_FILE,)),
    PathKind.SPIKE_LABELS: _Spec(_R, (_CELL, g.SPIKE_LABELS)),
    PathKind.SPIKE_MANUAL_REVIEW: _Spec(_R, (_CELL, g.MANUAL_SPIKE_REVIEW)),
    PathKind.RUN_STDOUT_LOG: _Spec(_R, (g.RUN_STDOUT_LOG,)),
    PathKind.RUN_STDERR_LOG: _Spec(_R, (g.RUN_STDERR_LOG,)),
    PathKind.CLUSTER_STDOUT_LOG: _Spec(_R, (g.CLUSTER_STDOUT_LOG,)),
    PathKind.CLUSTER_STDERR_LOG: _Spec(_R, (g.CLUSTER_STDERR_LOG,)),
    PathKind.RUN_METRICS_JSON: _Spec(_R, (g.RUN_METRICS_JSON,)),
    PathKind.BEHAVIOR_SPEED_PNG: _Spec(_R, (g.BEHAVIOR_SPEED_PNG,)),
    PathKind.PREPROCESSING_STEP_LOG: _Spec(_R, (g.PREPROCESSING_STEP_LOG_TEMPLATE,)),
    PathKind.SPIKE_REVIEW_PNG: _Spec(_R, (_CELL, g.SPIKE_REVIEW_PNG)),
    PathKind.ANATOMY_CROP_PREVIEW_PNG: _Spec(_R, (g.ANATOMY_CROP_PREVIEW_PNG,)),
    PathKind.STA_JOB_PARAMS_EFFECTIVE: _Spec(_R, (g.STA_JOB_PARAMS_EFFECTIVE,)),
    PathKind.GROUP_TEST_STDOUT_LOG: _Spec(_R, (g.GROUP_TEST_STDOUT_LOG,)),
    PathKind.GROUP_TEST_JOB_ID: _Spec(_R, (g.GROUP_TEST_JOB_ID_FILE,)),
    PathKind.CLUSTER_CODE: _Spec(Anchor.PROJECT, (g.CLUSTER_CODE_DIR,)),
    PathKind.STA_JOB_SCRIPT: _Spec(Anchor.PROJECT, (g.CLUSTER_CODE_DIR, g.STA_JOB_SCRIPT)),
    PathKind.STA_ALGORITHM_SCRIPT: _Spec(Anchor.PROJECT, (g.CLUSTER_CODE_DIR, g.STA_ALGORITHM_SCRIPT)),
    PathKind.GROUP_TEST_JOB_SCRIPT: _Spec(Anchor.PROJECT, (g.CLUSTER_CODE_DIR, g.GROUP_TEST_JOB_SCRIPT)),
    PathKind.DECOMPOSITION_JOB_SCRIPT: _Spec(Anchor.PROJECT, (g.CLUSTER_CODE_DIR, g.DECOMPOSITION_JOB_SCRIPT)),
    PathKind.DECOMPOSITION_CELL: _Spec(_R, (g.DECOMPOSITION_DIR, g.DECOMPOSITION_CELL_TEMPLATE)),
    PathKind.DECOMPOSITION_SUMMARY: _Spec(_R, (g.DECOMPOSITION_SUMMARY,)),
    PathKind.SNAPT_JOB_SCRIPT: _Spec(Anchor.PROJECT, (g.CLUSTER_CODE_DIR, g.SNAPT_JOB_SCRIPT)),
    PathKind.SNAPT_CELL: _Spec(_R, (g.SNAPT_DIR, g.SNAPT_CELL_TEMPLATE)),
    PathKind.SNAPT_SUMMARY: _Spec(_R, (g.SNAPT_SUMMARY,)),
    PathKind.MOTION_REGRESSION_JOB_SCRIPT: _Spec(Anchor.PROJECT, (g.CLUSTER_CODE_DIR, g.MOTION_REGRESSION_JOB_SCRIPT)),
    PathKind.MOTION_REGRESSION_RESULT: _Spec(_R, (g.MOTION_REGRESSION_RESULT_TEMPLATE,)),
    PathKind.MOTION_REGRESSION_MOVIE: _Spec(_R, (g.MOTION_REGRESSION_MOVIE_TEMPLATE,)),
    PathKind.MOTION_REGRESSION_TRACES: _Spec(_R, (g.MOTION_REGRESSION_TRACES,)),
    PathKind.MOTION_REGRESSION_SUMMARY: _Spec(_R, (g.MOTION_REGRESSION_SUMMARY,)),
    PathKind.MOTION_COMPARISON: _Spec(_R, (g.MOTION_COMPARISON_TEMPLATE,)),
    PathKind.RUN_DIR: _Spec(Anchor.OUTPUT_ROOT, (g.RUN_DIR_TEMPLATE,)),
    PathKind.RUN_DIR_ATTEMPT: _Spec(Anchor.OUTPUT_ROOT, (g.RUN_DIR_ATTEMPT_TEMPLATE,)),
}


def path_for(kind: PathKind, anchor_path: str | Path, **fields) -> Path:
    """The path of `kind` under `anchor_path` (the folder its registry entry is anchored on). `fields` fill the placeholders of the name
    (cell=, group=, bin=, result_type=); a missing field is an error."""
    spec = _REGISTRY[kind]
    try:
        parts = [part.format(**fields) for part in spec.parts]
    except KeyError as exc:
        raise ValueError(f"{kind.name} needs the field {exc.args[0]!r}") from None
    return Path(anchor_path).joinpath(*parts)


def channel_file_name(channel: str | None, name: str) -> str:
    """The name of a file of one channel of a 2-channel movie ("astro", "neuron"): "astro_<name>". A movie recorded in one channel (a 1P experiment) has no prefix: channel None gives `name`."""
    return name if channel is None else g.CHANNEL_FILE_TEMPLATE.format(channel=channel, name=name)


def onep_raw_movie(source_dir: str | Path) -> Path:
    """The camera movie of a 1P experiment: the one Image_*.raw in the experiment folder. A ValueError names the folder when there is none or more than one."""
    found = sorted(Path(source_dir).glob(g.ONEP_RAW_GLOB))
    if len(found) != 1:
        raise ValueError(f"A 1P experiment folder needs exactly one {g.ONEP_RAW_GLOB} movie; {source_dir} has {len(found)}.")
    return found[0]


def fov_images(source_dir: str | Path) -> dict[str, list[Path]]:
    """The widefield images of the FOV folder above a 1P experiment folder: {blue_slm (the blue SLM patterns), widefield}, each a sorted list of tifs (empty when there are none)."""
    fov = Path(source_dir).parent
    return {"blue_slm": sorted(fov.glob(g.FOV_BLUE_SLM_GLOB)), "widefield": sorted(fov.glob(g.FOV_WIDEFIELD_GLOB))}


def laser_mat_file(source_dir: str | Path) -> Path | None:
    """The LaserWaveform_*.mat the MATLAB script saved: in the experiment folder, else in the FOV folder above it; None when there is none. A ValueError names the files when one folder has several."""
    home = Path(source_dir)
    found = sorted(home.glob(g.LASER_MAT_GLOB)) or sorted(home.parent.glob(g.LASER_MAT_GLOB))
    if len(found) > 1:
        raise ValueError(f"Found several {g.LASER_MAT_GLOB} near {home}: {[f.name for f in found]}")
    return found[0] if found else None


def result_file_name(result_type: str) -> str:
    """File name of the cluster result of a result type ('all', 'anatomy', ...)."""
    return g.ALL_RESULT if result_type == g.ALL_GROUP else g.TYPED_RESULT_TEMPLATE.format(result_type=result_type)


def sta_dir_of_run(sta_run_dir: str | Path) -> Path:
    """<STA run folder> -> its sta-analysis folder."""
    return path_for(PathKind.STA_ANALYSIS, sta_run_dir)


def run_dir_of_sta_dir(sta_dir: str | Path) -> Path:
    """<STA run folder>/sta_algorithm_home/sta-analysis -> <STA run folder>."""
    return Path(sta_dir).parents[1]


def cell_dirs(parent: str | Path) -> dict[int, Path]:
    """{cell number: folder} of the cell_<N> folders inside an STA analysis folder or a spike run folder, ordered by number."""
    found = {}
    for path in Path(parent).glob(g.CELL_DIR_GLOB):
        suffix = path.name[len(g.CELL_DIR_PREFIX):]
        if path.is_dir() and suffix.isdigit():
            found[int(suffix)] = path
    return dict(sorted(found.items()))


def cells_with_anatomy_result(sta_dir: str | Path) -> list[int]:
    """The numbers of the cells of an STA analysis folder that have an anatomy result file, in order."""
    return [cell for cell in cell_dirs(sta_dir) if path_for(PathKind.ANATOMY_RESULT, sta_dir, cell=cell).exists()]


@dataclass(frozen=True)
class STAPaths:
    home_dir: Path
    sta_dir: Path
    pb_dir: Path
    mc_dir: Path
    astro_movie_path: Path
    suite2p_path: Path
    raw_movie_path: Path
    bad_segments_path: Path
    cache_home: Path  # the folder whose pipeline_results/pb_corrected holds the binned movies the STA job caches (the experiment folder, except for a run on another movie)


def resolve_sta_paths(home_dir: str | Path, sta_home_dir: str | Path | None = None, astro_movie_path: str | Path | None = None, cache_home: str | Path | None = None) -> STAPaths:
    """The paths of an STA run on the experiment folder `home_dir`. `astro_movie_path` and `cache_home` are for a run on another astro movie than the experiment's (the motion-regressed twin):
    the movie, and the folder its binned copies are cached in so they never replace the experiment's own."""
    home_dir = Path(home_dir)
    sta_home = Path(sta_home_dir) if sta_home_dir is not None else home_dir
    if path_for(PathKind.STA_ALGORITHM_HOME, sta_home).exists():
        sta_home = path_for(PathKind.STA_ALGORITHM_HOME, sta_home)
    return STAPaths(
        home_dir=home_dir,
        sta_dir=sta_home / g.STA_ANALYSIS_DIR,
        pb_dir=path_for(PathKind.PB_CORRECTED_DIR, home_dir),
        mc_dir=path_for(PathKind.MOTION_CORRECTED_DIR, home_dir),
        astro_movie_path=Path(astro_movie_path) if astro_movie_path else path_for(PathKind.ASTRO_PB_MOVIE, home_dir),
        cache_home=Path(cache_home) if cache_home else home_dir,
        suite2p_path=path_for(PathKind.SUITE2P_PLANE0, home_dir),
        raw_movie_path=home_dir / g.RAW_MOVIE,
        bad_segments_path=path_for(PathKind.BAD_SEGMENTS, home_dir),
    )
