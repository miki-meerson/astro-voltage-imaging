"""File and folder names shared across the app, the cluster jobs and the tools. Constants only (no imports, no logic), so the cluster jobs can use it.

A name that is used in more than one place is defined here once; everything else imports it. Paths are BUILT from these names in
utils/paths_utils.py (one registry, see PathKind there); nothing else builds paths.
"""

# ---- experiment folder layout -------------------------------------------------------------------------------------------------------------
PIPELINE_RESULTS_DIR = "pipeline_results"
QC_DIR = "qc"
PB_CORRECTED_DIR = "pb_corrected"
MOTION_CORRECTED_DIR = "motion_corrected"
FOR_SUITE2P_DIR = "for_suite2p"
SUITE2P_DIR = "suite2p"
PLANE0_DIR = "plane0"
ASTRO_PB_MOVIE = "astro_photobleaching_corrected.tif"
NEURON_PB_MOVIE = "neuron_photobleaching_corrected.tif"
BAD_SEGMENTS = "bad_segments.json"
EXCLUDED_SEGMENTS = "excluded_segments.json"  # <experiment>/pipeline_results/qc/: [start, end) frames of the analysed movie the analysis leaves out (the movie is not cut)
RAW_MOVIE = "Image_scan_1_region_0_0.tif"
STA_MOVIES_TIF_DIR = "sta_movies_tif"  # <experiment>/sta_movies_tif/<hypothesis>/cell_<N>/sta_<group>_bin<B>.tif (Fiji copies of the STA movies)
HYPOTHESIS_DIR_TEMPLATE = "{hypothesis}"

# ---- an STA run folder: <run>/sta_algorithm_home/sta-analysis/cell_<N>/... -----------------------------------------------------------------
STA_ALGORITHM_HOME_DIR = "sta_algorithm_home"
STA_ANALYSIS_DIR = "sta-analysis"
CELL_DIR_TEMPLATE = "cell_{cell}"
POOLED_CELL_ID = -1  # the cell id of the one result of a pooled hypothesis (the spikes of all cells as one list of events): its folder is cell_-1
CELL_DIR_GLOB = "cell_*"
CELL_DIR_PREFIX = "cell_"

# result files of one cell (cell folder)
ANATOMY_RESULT = "astro_sta_cluster_permutation_anatomy.npz"
ALL_RESULT = "astro_sta_cluster_permutation.npz"  # result type 'all'
TYPED_RESULT_TEMPLATE = "astro_sta_cluster_permutation_{result_type}.npz"  # every other result type
RESULT_PREFIX = "astro_sta_cluster_permutation"
RESULT_GLOB = RESULT_PREFIX + "*.npz"  # every cluster result of a cell
STA_MOVIE_NPY_PREFIX = "astro_sta_movie"  # binned STA movie the job saves as .npy only when its .tif could not be written: astro_sta_movie[_<group>]_bin<B>.npy
MOTION_STA = "motion_sta.npz"
# per-cell motion status, decided once by the STA job (column "motion_status" of the STA summary csv)
MOTION_STATUS_COLUMN = "motion_status"
MOTION_OK = "ok"
MOTION_SUSPECTED = "motion_suspected"
MOTION_NOT_TESTED = "not_tested"
ANATOMY_GROUP = "anatomy"  # name of the anatomy spike group / result type
ANATOMY_PART_TEMPLATE = "anatomy_part{part}"  # the result type of the anatomy around the 2nd, 3rd, ... part of a merged ROI (part 1 is plain "anatomy")
ALL_GROUP = "all"
STA_MOVIE_TIF_TEMPLATE = "sta_{group}_bin{bin}.tif"

# files of the STA analysis folder
STA_SUMMARY_CSV = "sta_maps_batch_summary.csv"
CLUSTER_MAP_SUMMARY = "cluster_map_summary.json"  # <STA analysis folder>/: every significant cluster of every result type, with its place in the field of view and its trace
GROUP_TEST = "anatomy_group_test.json"
GROUP_TEST_RECORDS = "anatomy_group_records.json.gz"
ANATOMY_CROP_PARAMS = "anatomy_crop_params.npz"  # written by the Anatomy Crop step into <anatomy run>/sta-analysis/
BEHAVIOR_SEGMENTS = "behavioral_segements.npz"  # spelling as saved by the Behavior Split step

# ---- spike detection outputs (<spike run>/cell_<N>/...) ------------------------------------------------------------------------------------
SPIKE_LABELS = "spike_labels.npz"  # <spike run>/cell_N/: the spikes of a cell and their labels ("spike" or "exclude")
MANUAL_SPIKE_REVIEW = "manual_spike_review.json"

# ---- preprocessing: photobleaching QC files (<experiment>/pipeline_results/qc/), raw movie names, run-folder files -----------------------------
PB_QC_METRICS_TEMPLATE = "photobleaching_qc_{pb_kind}.json"  # pb_kind: astro / neuron
PB_QC_TRACE_TEMPLATE = "photobleaching_qc_trace_{pb_kind}.npz"
PB_QC_PLOT_TEMPLATE = "photobleaching_qc_plot_{pb_kind}.png"
PREPROCESSING_STATE_FILE = "preprocessing_state.json"  # <preprocessing run>/: which step is queued/running/done
PREPROCESSING_PARAMS_DIR = "pipeline_params"  # <preprocessing run>/
PREPROCESSING_PARAMS_TEMPLATE = "run_{run_id}_preprocessing_params.json"
CLUSTER_JOB_ID_FILE = "cluster_job_id.txt"  # <run>/: Slurm job id of the run
PREPROCESSING_SOURCE_DIR = ("preprocessing", "source", "pipeline_steps")  # under the project folder
PREPROCESSING_RUNNER_DIR = "cluster_runners_scripts"  # inside PREPROCESSING_SOURCE_DIR

# ---- preprocessing steps (preprocessing/source/pipeline_steps): the params file the app writes and the steps read ---------------------------------
PARAM_RAW_VIDEO_PATH_LINUX = "raw_video_path_linux"  # key of the params json: the movie, as the cluster sees the path
PARAM_GUI_TIME = "gui_time"  # key of the params json: the time stamp of the run
STEP_COMPLETED_MESSAGE = "Everything worked well. The Script finished to run."  # last line a preprocessing step prints; the Slurm monitor looks for it

# ---- preprocessing steps: files they write (<experiment>/pipeline_results/...) -----------------------------------------------------------------
CHANNEL_FILE_TEMPLATE = "{channel}_{name}"  # a file of one channel: neuron_mean_image.npy, astro_photobleaching_corrected.tif
SPLIT_DIR = "2ch_split"  # pipeline_results/: the movie split into its two channels
SPLIT_ASTRO_MOVIE = "2ch_split_astro.tif"
SPLIT_NEURON_MOVIE = "2ch_split_neuron.tif"
MC_MOVIE = "motion_corrected.tif"  # motion_corrected/, with a channel prefix
MEAN_IMAGE_FILE = "mean_image.npy"  # motion_corrected/, with a channel prefix (see ASTRO_MEAN_IMAGE_FILE)
MC_QC_FILE = "motion_correction_qc.json"  # qc/
PB_MOVIE = "photobleaching_corrected.tif"  # pb_corrected/ (with a channel prefix for 2-channel movies; see ASTRO_PB_MOVIE)
PB_FIT_FILE = "pb_corrected_fit_params.npz"  # pb_corrected/ (with a channel prefix for 2-channel movies)

# ---- 1P experiments: a second type of experiment (one channel recorded with the camera, a blue laser driven by a MATLAB script) with its own pipeline ----------
KIND_TWO_PHOTON = "two_photon"  # experiments.kind of every experiment of the original pipeline (two-photon, two channels, Suite2p)
KIND_ONE_PHOTON = "one_photon"  # experiments.kind of a 1P experiment: motion and photobleaching correction, then the laser waveform synced to the movie
ONEP_RAW_GLOB = "Image_*.raw"  # the camera movie in the experiment folder
ONEP_RAW_VIDEO = "raw_video.tif"  # pipeline_results/: the camera movie as a tif (written by the 1P motion correction step; CaImAn cannot read .raw)
LASER_MAT_GLOB = "LaserWaveform_*.mat"  # the laser waveform the MATLAB script saves, in the experiment folder or the FOV folder above it
ONEP_PB_QC_METRICS = "photobleaching_qc.json"  # qc/ (one channel: no suffix, as the plain-named files of the motion and photobleaching steps)
ONEP_PB_QC_TRACE = "photobleaching_qc_trace.npz"
ONEP_PB_QC_PLOT = "photobleaching_qc_plot.png"
LASER_DIR = "laser"  # pipeline_results/: the laser waveforms synced to the movie
LASER_WAVEFORMS_FILE = "laser_waveforms.npz"
LASER_SUMMARY_FILE = "laser_summary.json"
ONEP_MOVIE_KIND = "onep"  # the "kind" of the one movie of a 1P experiment in the movie and photobleaching-QC requests (a two-photon experiment has "astro" and "neuron")
ONEP_STEP_MOTION = "motion_correction_1p"  # the preprocessing steps of a 1P experiment (the step names of preprocessing_steps and of the params json)
ONEP_STEP_PHOTOBLEACHING = "photobleaching_correction_1p"
ONEP_STEP_LASER = "laser_sync"
ONEP_STEP_TRIM = "trim_start"  # the optional step after the laser sync: frames cut from the start of the movie, the laser waveform cut with them
ONEP_TRIM_KIND = "onep_trimmed"  # the "kind" of the trimmed movie in the movie requests (see ONEP_MOVIE_KIND)
PARAM_LASER_SOURCE = "laser_choice"  # key of the params json (and of the laser summary) of the laser sync step: LASER_SOURCE_AUTO (the laser ThorSync recorded, else the MATLAB waveform) or LASER_SOURCE_MATLAB
LASER_SOURCE_AUTO = "auto"
LASER_FROM_THORSYNC = "thorsync"  # "source" of the laser in the validation report of a 1P experiment: a digital laser channel of the ThorSync episode
LASER_FROM_MATLAB_FILE = "matlab_file"  # ... or the LaserWaveform_*.mat file
LASER_DIGITAL_CHANNEL_NAMES = ("488_Dig", "488Dig")  # the digital laser channel of the ThorSync episode on the old and the new microscope, in the order tried
ONEP_PREPROCESSING_CONFIG_KEY = "onep_preprocessing"  # key of `defaults` in the configuration: the default parameters of the preprocessing run of a 1P experiment
LASER_SOURCE_MATLAB = "matlab"  # the laser sync uses the LaserWaveform_*.mat, started at the DAQ trigger, even when ThorSync recorded the laser
PARAM_LASER_OFFSET = "laser_offset_seconds"  # key of the params json of the laser sync step: seconds to move the laser later (negative: earlier) on the movie, entered by hand
PARAM_TRIM_FRAMES = "trim_frames"  # key of the params json of the trim step: how many frames to cut from the start
TRIMMED_DIR = "trimmed"  # pipeline_results/: what the trim step writes (the laser waveform without the first frames; the movie itself is not copied)
ONEP_STA_STEP = "onep_sta"  # the stim-triggered average of a 1P experiment (utils/onep_sta.py): a run step started by hand; it is not one of STEPS, which would change what COMPLETED means for a two-photon experiment
FOV_BLUE_SLM_GLOB = "blue?slm?*.tif"  # (the microscope writes "blue_slm_001.tif" or "blue-slm_001.tif": the separators may be - or _) the FOV folder above a 1P experiment: the widefield image of the blue SLM patterns (the cells the laser is directed at), over the whole FOV
FOV_WIDEFIELD_GLOB = "WF_*.tif"  # ... and the widefield images of the red channel, over the whole FOV (one per z)
ONEP_TRACE_STEP = "onep_roi_traces"  # the traces of the ROIs in the whole corrected movie (utils/onep_roi_traces.py): a cluster run step started by hand, after the ROIs; not one of STEPS either
ONEP_ROI_TRACES_FILE = "onep_roi_traces.npz"  # <run>/: the mean of the movie over each ROI of each group, frame by frame
ONEP_TRACE_JOB_SCRIPT = "run_onep_roi_traces.sh"  # in CLUSTER_CODE_DIR: the sbatch script of that step
ONEP_F0_SECONDS = 10.0  # the baseline F0 of the ROI traces of a 1P experiment is their mean over this many seconds from the start of the recording
ONEP_ROI_STEP = "onep_rois"  # the PCA / ICA ROIs of the STA movies of a 1P experiment (utils/onep_rois.py): a local run step started by hand, after the STA; not one of STEPS either
ONEP_ROI_SUMMARY_FILE = "onep_rois_summary.json"  # <run>/: the settings, the STA run it was made from and, per group of stims, the ROIs found and the p values
ONEP_RELIABLE_HIT_RATE = 0.5  # a ROI is reliable when its response goes the same way (up: depolarizing, or down: hyperpolarizing) in at least this share of the stims (and the sign-flip test over the stims is significant)
ONEP_ROI_SPLIT_TEMPLATE = "onep_rois_split_{group}.npz"  # <run>/: the ROIs of the split-half test of one group (found in one half of the stims, tested in the other), their shapes and traces in both halves
ONEP_ROI_GROUP_TEMPLATE = "onep_rois_group_{group}.npz"  # <run>/: the ROIs of one group of stims, their traces, the control traces and the null
ONEP_STA_JOB_SCRIPT = "run_onep_sta.sh"  # in CLUSTER_CODE_DIR: the sbatch script of that step
ONEP_STA_SUMMARY_FILE = "onep_sta_summary.json"  # <run>/: the settings, the stims and their groups, the windows and what the average was made of
ONEP_STA_BACKGROUND_FILE = "onep_sta_background.npz"  # <run>/: the mean image, the background mask and trace, the slope of every pixel on it
ONEP_STA_GROUP_TEMPLATE = "onep_sta_group_{group}.npz"  # <run>/: the stim-triggered average movies (with and without the background regressed) of one group of stims
THORSYNC_SAMPLING_RATE_HZ = 30000  # samples per second of the ThorSync recording (laser waveform, FrameOut, DAQ trigger)

# ---- experiment registry (experiments service): files the validation looks for in the experiment folder, runtime folders --------------------
EXPERIMENT_XML = "Experiment.xml"  # the microscope's settings file of an experiment (frame rate, ...)
IMAGING_CSV_GLOB = "imaging_*.csv"  # behavior recorded as a CSV next to the movie
TS_DIR_PREFIX = "ts"  # ThorSync folders of the experiment (compared in lower case)
THOR_SETTINGS_XML = "ThorRealTimeDataSettings.xml"  # inside a ThorSync folder
PREPROCESSING_STEP = "preprocessing"  # names of the base pipeline steps (the step of a run; the STA steps are STA_STEP_PREFIX + hypothesis name)
SPIKE_STEP = "spike"
BEHAVIOR_STEP = "behavior"
ANATOMY_STEP = "anatomy"
DECOMPOSITION_STEP = "decomposition"  # the PCA / ICA of the STA movies (utils/sta_decomposition.py): started by hand, reads the newest completed STA run of DECOMPOSITION_HYPOTHESIS
DECOMPOSITION_HYPOTHESIS = "fast"  # the one hypothesis whose STA movies are decomposed
SNAPT_STEP = "snapt"  # the propagation maps (utils/snapt.py): started by hand, reads the newest completed STA run of DECOMPOSITION_HYPOTHESIS and the newest completed decomposition
MOTION_REGRESSION_STEP = "motion_regression"  # the motion control (utils/motion_regression.py): started by hand, reads the preprocessed movies and the applied shifts of the experiment
MOTION_REGRESSION_LAGS = 3  # the motion traces are also used shifted by up to this many frames each way
MOTION_REGRESSION_BIN = 8  # the spatial bin of the movies the registration quality of a frame is taken from (the full-resolution movie is too large for a per-frame correlation)
MOTION_REGRESSION_NEURON_SIDE = "neuron_side"  # variant: the shifts and the registration quality of the neuron movie
MOTION_REGRESSION_WITH_ASTRO = "with_astro"  # variant: the same and the registration quality of the astro movie, which holds the astro signal itself
MOTION_REGRESSION_VARIANTS = (MOTION_REGRESSION_NEURON_SIDE, MOTION_REGRESSION_WITH_ASTRO)
MOTION_REGRESSION_TWIN_VARIANT = MOTION_REGRESSION_NEURON_SIDE  # the variant whose cleaned movie the motion-regressed STA runs on, and whose R2 map the pages show
MOTION_COMPARISON_STEP = "motion_comparison"  # which clusters of a hypothesis stay with the motion regressed out (utils/motion_comparison.py): reads the newest completed STA run of each motion-controlled hypothesis and its twin
MOTION_COMPARISON_MIN_IOU = 0.3  # a cluster of the twin is the same cluster as one of the original run when they have the same sign and their footprints overlap by at least this fraction of their union
MOTION_COMPARISON_WEAKENED_FRACTION = 0.5  # a matched cluster is weakened when the mass of its twin is below this fraction of its own
MOTION_KEPT, MOTION_WEAKENED, MOTION_LOST, MOTION_NEW = "kept", "weakened", "lost", "new"  # what became of an original cluster (the first three) and of a cluster only the twin has (the last)
MOTION_STATUSES = (MOTION_KEPT, MOTION_WEAKENED, MOTION_LOST, MOTION_NEW)
MOTION_ALL_TYPES = "all_types"  # the key of the counts of the comparison that adds up every result type
MOTION_PAIRS_PARAM = "pairs"  # the parameter of the comparison step that gives the STA run and its twin of every hypothesis
POSITIVE_SIGN = "positive"  # the signs of a cluster as saved by the STA job
NEGATIVE_SIGN = "negative"
STA_STEP_PREFIX = "sta:"  # the pipeline step of a hypothesis is STA_STEP_PREFIX + its name (for example "sta:fast"); see utils/hypotheses.py
STA_MOTION_STEP_PREFIX = "sta_motion:"  # the twin of that step, the same STA on the astro movie with the motion regressed out (the motion regression step): STA_MOTION_STEP_PREFIX + the hypothesis name
HYPOTHESES_FILE = "hypotheses.yml"  # <project folder>/: the hypothesis catalogue of the user
HYPOTHESES_EXAMPLE_FILE = "hypotheses.example.yml"  # <project folder>/: the tracked catalogue that is used when there is no hypotheses.yml
RUNTIME_DIR = "runtime"  # under the project folder: database, outputs, logs

# ---- area 5 (utils / cluster jobs / tools): Suite2p outputs (<experiment>/pipeline_results/for_suite2p/suite2p/plane0/), motion-correction outputs, STA job files
SUITE2P_ISCELL_FILE = "iscell.npy"
SUITE2P_STAT_FILE = "stat.npy"
SUITE2P_F_FILE = "F.npy"
SUITE2P_OPS_FILE = "ops.npy"
SUITE2P_FNEU_FILE = "Fneu.npy"
SUITE2P_SPKS_FILE = "spks.npy"
SUITE2P_MERGE_BACKUP_DIR = "plane0_before_group_merge"  # <experiment>/pipeline_results/for_suite2p/suite2p/: the Suite2p result as it was before the ROI groups were merged (utils/roi_groups.py)
ROI_GROUPS_MERGED_FILE = "roi_groups_merged.json"  # in the ROI groups folder: which ROIs were merged into which, when the groups were confirmed
ASTRO_MEAN_IMAGE_FILE = "astro_mean_image.npy"  # <experiment>/pipeline_results/motion_corrected/
NEURON_MEAN_IMAGE_FILE = "neuron_mean_image.npy"
MOTION_SHIFTS_DIR = "shifts"  # <experiment>/pipeline_results/motion_corrected/shifts/
MOTION_SHIFTS_FILE = "motion_corrected_shifts.mat"
ROI_CLASS_DIR = "roi_classification"  # <experiment>/pipeline_results/: the soma / dendrite labels of the Suite2p ROIs (utils/roi_classification.py)
ROI_CLASS_SETTINGS = "roi_classification"  # the key of the thresholds in the config defaults
ROI_LABEL_DATASET_FILE = "roi_label_dataset.json"  # <data root> (the folder the experiments are in): the soma / dendrite labels set by hand, of every experiment, kept for training a classifier
ROI_GROUP_DIR = "roi_groups"  # <experiment>/pipeline_results/: the groups of Suite2p ROIs with alike traces (utils/roi_groups.py)
ROI_GROUPS_FILE = "roi_groups.json"  # the groups of the accepted ROIs, by cell number: the one file the Find groups action writes
ROI_CLASSES_FILE = "roi_classes.json"  # the soma / dendrite labels of the accepted ROIs, by original ROI index: the one file the automatic classification and the manual corrections change
MOTION_SHIFTS_MAT_KEY = "motion_corrected_shifts"  # the variable inside that .mat file
MOTION_PATCH_EXTENT_MAT_KEY = "motion_corrected_patch_extent"  # a non-rigid run only: per frame (dy max, dy min, dx max, dx min) over the patches, in the same file
BINNED_ASTRO_MOVIE_TEMPLATE = "astro_photobleaching_corrected_gevi_flipped_bin{bin}.npy"  # <experiment>/pipeline_results/pb_corrected/ (cache of the STA job)
BEHAVIORAL_BINNED_MOVIE_TEMPLATE = "astro_photobleaching_corrected_gevi_flipped_behavioral_{group}_bin{bin}.npy"  # <run>/sta-analysis/
BEHAVIORAL_BINNED_FRAMES_TEMPLATE = "astro_photobleaching_corrected_gevi_flipped_behavioral_{group}_bin{bin}.frames.npy"
STA_USED_PARAMETERS_JSON = "sta_maps_used_parameters.json"  # STA analysis folder: the parameters the job really used
STA_USED_PARAMETERS_NPZ = "sta_maps_used_parameters.npz"
MOTION_SERIES_FILE = "motion_series.npz"  # STA analysis folder
GLOBAL_TRENDS_FILE = "global_trends.npz"  # STA analysis folder: the traces and amplitude maps of the signals the whole field shares (utils/global_trends.py)
MEAN_ASTRO_BINNED_FILE = "mean_astro_binned.npy"  # STA analysis folder of an Anatomy Crop run
BASELINE_AVERAGE_MOVIE_FILE = "baseline_average_movie.npy"  # the STA job's moving mean of the movie over the baseline frames; in a temporary folder, deleted at the end of the run
STA_SKIPPED_BEHAVIORAL_GROUPS = "sta_maps_skipped_behavioral_groups.json"
NEURON_STA_TEMPLATE = "neuron_sta{suffix}.npz"  # cell folder of an STA run
PEAK_DETECTION_PARAMS_FILE = "peak_detection_params.npz"  # cell folder of a spike run and of an STA run

# ---- area 4 (cells / spikes) ---------------------------------------
STA_MOVIE_NPY_TEMPLATE = "{name}_bin{bin}.npy"  # name = STA_MOVIE_NPY_PREFIX or STA_MOVIE_NPY_PREFIX_<group>; cell folder of an STA run

# ---- area 3 (runs / monitoring / adapters): files of an app run folder, cluster-code scripts ----------------------------------------------
RUN_STDOUT_LOG = "stdout.log"  # <run>/: what the adapter process printed
RUN_STDERR_LOG = "stderr.log"
CLUSTER_STDOUT_LOG = "cluster_stdout.log"  # <run>/: output of the Slurm job of the run
CLUSTER_STDERR_LOG = "cluster_stderr.log"
RUN_METRICS_JSON = "metrics.json"  # <run>/: small summary every adapter writes
BEHAVIOR_SPEED_PNG = "behavior_speed_summary.png"  # <behavior run>/
PREPROCESSING_STEP_LOG_TEMPLATE = "preprocessing_{step}.log"  # <preprocessing run>/: local copy of the Slurm log of a preprocessing step
PREPROCESSING_STEP_LOG_GLOB = "preprocessing_*.log"
SPIKE_REVIEW_PNG = "automatic_spike_classification_review.png"  # <spike run>/cell_<N>/
ANATOMY_CROP_PREVIEW_PNG = "anatomy_crop_preview.png"  # <anatomy run>/
STA_JOB_PARAMS_EFFECTIVE = "sta_maps_job_params.effective.json"  # <STA run>/: the parameters file the cluster job reads
GROUP_TEST_STDOUT_LOG = "group_test_stdout.log"  # <STA run>/: log of the anatomy group test job
GROUP_TEST_JOB_ID_FILE = "cluster_group_test_job_id.txt"  # <STA run>/: Slurm job id of the anatomy group test
DATA_SHARE_NAME = "Adam-Lab-Shared"  # the folder of the lab share that the cluster mounts at cluster.path_map.to_cluster
CLUSTER_CODE_DIR = "cluster-code"  # under the project folder: the scripts the Slurm jobs run
STA_JOB_SCRIPT = "run_sta_maps.sh"  # in CLUSTER_CODE_DIR: the sbatch script of the STA Maps job
STA_ALGORITHM_SCRIPT = "sta_maps_sparse.py"  # in CLUSTER_CODE_DIR: the STA Maps algorithm
GROUP_TEST_JOB_SCRIPT = "run_anatomy_group_test.sh"  # in CLUSTER_CODE_DIR: the sbatch script of the anatomy group test
DECOMPOSITION_JOB_SCRIPT = "run_decomposition.sh"  # in CLUSTER_CODE_DIR: the sbatch script of the decomposition step
DECOMPOSITION_DIR = "decomposition"  # <decomposition run>/: the result of every cell
DECOMPOSITION_CELL_TEMPLATE = "cell_{cell}.npz"  # in DECOMPOSITION_DIR: PCA and ICA of the whole-field STA movie of one cell
DECOMPOSITION_SUMMARY = "decomposition_summary.json"  # <decomposition run>/: the STA run it used, its settings, the cells done and the cells left out with the reason
SNAPT_JOB_SCRIPT = "run_snapt.sh"  # in CLUSTER_CODE_DIR: the sbatch script of the SNAPT step
SNAPT_DIR = "snapt"  # <snapt run>/: the result of every cell
SNAPT_CELL_TEMPLATE = "cell_{cell}.npz"  # in SNAPT_DIR: the propagation maps of one cell, for each sign of its clusters
SNAPT_SUMMARY = "snapt_summary.json"  # <snapt run>/: the runs it used, its settings, the cells done and the cells left out with the reason
MOTION_REGRESSION_JOB_SCRIPT = "run_motion_regression.sh"  # in CLUSTER_CODE_DIR: the sbatch script of the motion regression step
MOTION_REGRESSION_RESULT_TEMPLATE = "motion_regression_{variant}.npz"  # <motion regression run>/: the variance explained by motion in every pixel, for one variant
MOTION_REGRESSION_MOVIE_TEMPLATE = "motion_regression_{variant}_cleaned.tif"  # <motion regression run>/: the astro movie with what the motion explains taken out, for one variant (same polarity as the astro photobleaching-corrected movie)
MOTION_REGRESSION_TRACES = "motion_regression_traces.npz"  # <motion regression run>/: the motion traces the regressors were made from
MOTION_REGRESSION_SUMMARY = "motion_regression_summary.json"  # <motion regression run>/: the regressors and the variance explained, per variant
MOTION_COMPARISON_TEMPLATE = "motion_comparison_{hypothesis}.json"  # <motion comparison run>/: the clusters of one hypothesis before and after the motion regression
RUN_DIR_TEMPLATE = "{canonical_id}__cell_{cell}__{step}__run_{run_id}"  # <outputs root>/: the folder of one app run (the fields are made file-name safe by the caller)
RUN_DIR_ATTEMPT_TEMPLATE = RUN_DIR_TEMPLATE + "__attempt_{attempt}"  # when the folder above exists already
ANATOMY_RADIUS_UM = 25.0  # the default half-size of the window around a ROI, in micrometres: the same piece of tissue at any zoom (about 64 pixels at 0.4 um per pixel)
