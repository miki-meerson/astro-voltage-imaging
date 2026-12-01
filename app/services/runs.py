"""Analysis runs: create, launch and execute one step of the pipeline for an experiment (locally, or by submitting a cluster job)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from app.db import run_repository
from app.settings import PROJECT_ROOT, Settings
from utils import globals_utils as g
from utils.hypotheses import Hypothesis, catalogue_file, hypothesis_name, is_motion_sta_step, is_sta_step, load_hypotheses, motion_sta_step, sta_step
from utils.paths_utils import PathKind, path_for

BASE_STEPS = (g.PREPROCESSING_STEP, g.SPIKE_STEP, g.BEHAVIOR_STEP, g.ANATOMY_STEP, g.DECOMPOSITION_STEP, g.SNAPT_STEP)
BASE_ADAPTER_MODULES = {
    g.PREPROCESSING_STEP: "preprocessing_adapter",
    g.SPIKE_STEP: "spike_adapter",
    g.BEHAVIOR_STEP: "behavior_adapter",
    g.ANATOMY_STEP: "anatomy_adapter",
    g.MOTION_REGRESSION_STEP: "motion_regression_adapter",
    g.MOTION_COMPARISON_STEP: "motion_comparison_adapter",
    g.DECOMPOSITION_STEP: "decomposition_adapter",
    g.SNAPT_STEP: "snapt_adapter",
}
STA_ADAPTER_MODULE = "sta_adapter"  # the adapter of every hypothesis step
MOTION_STA_ADAPTER_MODULE = "motion_sta_adapter"  # the adapter of the motion-regressed twin of every hypothesis step
ONEP_ANALYSIS_STEPS = (g.ONEP_STA_STEP, g.ONEP_ROI_STEP, g.ONEP_TRACE_STEP)  # the steps of a 1P experiment after its preprocessing: not in STEPS, which is what COMPLETED means for a two-photon experiment
ONEP_ADAPTER_MODULES = {g.ONEP_STA_STEP: "onep_sta_adapter", g.ONEP_ROI_STEP: "onep_rois_adapter", g.ONEP_TRACE_STEP: "onep_roi_traces_adapter"}


def build_steps(hypotheses: tuple[Hypothesis, ...]) -> tuple[str, ...]:
    """The steps of the pipeline: the base steps, then one STA step (sta:<name>) for each hypothesis, in catalogue order. When some hypothesis has the motion control: the motion regression (before the
    STA steps), the motion-regressed twin (sta_motion:<name>) of each such hypothesis, and the comparison of their clusters (last)."""
    controlled = [h.name for h in hypotheses if h.motion_control]
    control = (g.MOTION_REGRESSION_STEP,) if controlled else ()
    return (*BASE_STEPS, *control, *(sta_step(h.name) for h in hypotheses), *(motion_sta_step(name) for name in controlled), *((g.MOTION_COMPARISON_STEP,) if controlled else ()))


def build_adapter_modules(steps: tuple[str, ...]) -> dict[str, str]:
    """{step: adapter module name} for the given steps."""
    return {step: STA_ADAPTER_MODULE if is_sta_step(step) else MOTION_STA_ADAPTER_MODULE if is_motion_sta_step(step) else BASE_ADAPTER_MODULES[step] for step in steps}


HYPOTHESES = load_hypotheses(catalogue_file(PROJECT_ROOT))  # the catalogue is read once, when the app starts
STEPS = build_steps(HYPOTHESES)
ADAPTER_MODULES = {**build_adapter_modules(STEPS), **ONEP_ADAPTER_MODULES}
CLUSTER_ENV_VARS = {
    "ssh_host": "ASTRO_CLUSTER_HOST",
    "ssh_port": "ASTRO_CLUSTER_PORT",
    "ssh_username": "ASTRO_CLUSTER_USER",
    "ssh_password": "ASTRO_CLUSTER_PASSWORD",
    "ssh_key_filename": "ASTRO_CLUSTER_KEY",
}
STEPS_THAT_FEED_STA = {g.SPIKE_STEP, g.BEHAVIOR_STEP, g.ANATOMY_STEP}
ACTIVE_STATUSES = ("waiting", "pending", "queued", "running")  # a run in one of these is not finished and not failed
_EXECUTOR_LOCK = threading.Lock()
_EXECUTOR: ThreadPoolExecutor | None = None
_EXECUTOR_SIZE = 0


def sta_steps() -> tuple[str, ...]:
    """The STA step of every hypothesis, in catalogue order."""
    return tuple(step for step in STEPS if is_sta_step(step))


def motion_sta_steps() -> tuple[str, ...]:
    """The motion-regressed twin of the STA step of every hypothesis that has the motion control, in catalogue order."""
    return tuple(step for step in STEPS if is_motion_sta_step(step))


def step_status(settings: Settings, experiment_id: int, step: str) -> dict:
    """{experiment_id, status (of the newest run of the step, or 'not_run'), run_id} of a step that is started by hand (the decomposition, SNAPT)."""
    newest = run_repository.latest_run(settings, int(experiment_id), step, status=None)
    return {"experiment_id": int(experiment_id), "status": newest["status"] if newest else "not_run", "run_id": int(newest["id"]) if newest else None}


def default_sta_step() -> str:
    """The STA step whose results every page shows until the pages can choose a hypothesis: the first one of the catalogue."""
    steps = sta_steps()
    if not steps:
        raise ValueError("The pipeline has no STA step: the hypothesis catalogue is empty.")
    return steps[0]


def hypothesis_for(step: str) -> Hypothesis:
    """The catalogue entry of an STA step."""
    name = hypothesis_name(step)
    for hypothesis in HYPOTHESES:
        if hypothesis.name == name:
            return hypothesis
    raise ValueError(f"Step {step} is not in the hypothesis catalogue ({catalogue_file(PROJECT_ROOT).name}).")


BEHAVIORAL_RESULT = "behavioral"  # the result type that needs the behavior split
STA_RESULT_TYPES = [  # the result types a run can be asked for (name, label on the page), in the order they are run
    (g.ALL_GROUP, "All"),
    (g.ANATOMY_GROUP, "Anatomy"),
    (BEHAVIORAL_RESULT, "Behavioral"),
]


def feeding_steps(result_types) -> set[str]:
    """The steps whose outputs an STA run of these result types reads: spike always, behavior only when the behavioral result type is marked (without it the
    run just reads the behavior run if one exists), and anatomy when that result type is marked."""
    return {g.SPIKE_STEP} | ({g.BEHAVIOR_STEP} if BEHAVIORAL_RESULT in result_types else set()) | ({g.ANATOMY_STEP} if g.ANATOMY_GROUP in result_types else set())


def steps_needed(step: str, params: dict) -> set[str]:
    """The steps that must have completed before a waiting run of `step` (with its parameters) can start: the motion-regressed twin waits for the motion regression, the motion comparison for
    every twin, an STA run for the steps that feed it."""
    if is_motion_sta_step(step):
        return {g.MOTION_REGRESSION_STEP}
    if step == g.MOTION_COMPARISON_STEP:
        return set(motion_sta_steps())
    return feeding_steps(list(params.get("result_types", [])))


def pipeline_status(latest: dict[str, str], steps: tuple[str, ...] | None = None) -> dict:
    """The status of an experiment from the status of the newest real run of each step ({step: status}).

    'completed' only when EVERY step of the pipeline (STEPS, the one list of steps: the base steps and one STA step per hypothesis) has a newest
    run that completed; a failed rerun after an earlier success counts as failed. Otherwise the first of running / pending (waiting, pending or
    queued) / failed (steps in alphabetical order) wins; 'partial' = some steps completed and none is active or failed; 'none' = no step completed."""
    steps = STEPS if steps is None else steps
    latest = {s: st for s, st in latest.items() if s in steps}  # rows of steps that are no longer in the pipeline are ignored
    done = [s for s in steps if latest.get(s) == "completed"]
    status, step = "none", ""
    for name, wanted in (("running", ("running",)), ("pending", ("waiting", "pending", "queued")), ("failed", ("failed",))):
        hits = sorted(s for s, st in latest.items() if st in wanted)
        if hits:
            status, step = name, hits[0]
            break
    else:
        if len(done) == len(steps):
            status = "completed"
        elif done:
            status = "partial"
    return {"job_status": status, "job_step": step, "completed_steps": len(done), "total_steps": len(steps)}


def _safe_name(value: str) -> str:
    keep = []
    for ch in str(value):
        if ch.isalnum() or ch in {"-", "_"}:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_")[:120] or "experiment"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def create_run(settings: Settings, experiment_id: int, step: str, params: dict, backend: str = "local", neuron_id: int | None = None, is_test: bool = False,
               status: str = "pending") -> int:
    if step not in STEPS and step not in ONEP_ANALYSIS_STEPS:
        raise ValueError(f"Unknown step: {step}")
    return run_repository.insert_run(settings, experiment_id, step, params, backend, neuron_id, is_test, status)


def _run_folder_fields(row) -> dict:
    """The name fields of a run's folder (file-name safe); a run without a cell is 'all'."""
    cell_id = row["pipeline_neuron_id"] if row["pipeline_neuron_id"] is not None else "all"
    return {"canonical_id": _safe_name(row["canonical_id"]), "cell": _safe_name(cell_id), "step": _safe_name(row["step"]), "run_id": row["id"]}


def run_dir(settings: Settings, run_id: int, is_test: bool = False) -> Path:
    root = settings.test_output_root if is_test else settings.output_root
    row = run_repository.run_folder_row(settings, run_id)
    if row is None:
        raise ValueError(f"Run {run_id} is not in the database.")
    formatted = path_for(PathKind.RUN_DIR, root, **_run_folder_fields(row))
    candidates = []
    if row["output_dir"]:
        candidates.append(Path(row["output_dir"]))
    if row["stdout_path"]:
        candidates.append(Path(row["stdout_path"]).parent)
    candidates.append(formatted)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if row["output_dir"]:
        return Path(row["output_dir"])
    return formatted


def output_manifest(out: Path) -> list[dict]:
    """Every file under a run folder as {path (relative to the outputs root), type, size}; [] when the folder is missing."""
    if not out.exists():
        return []
    return [{"path": str(p.relative_to(out.parent)), "type": p.suffix.lower().lstrip(".") or "file", "size": p.stat().st_size} for p in out.rglob("*") if p.is_file()]


def _allocate_run_dir(settings: Settings, run) -> Path:
    root = settings.test_output_root if run["is_test"] else settings.output_root
    if run["output_dir"]:
        return Path(run["output_dir"])
    fields = _run_folder_fields(run)
    candidate = path_for(PathKind.RUN_DIR, root, **fields)
    attempt = 2
    while candidate.exists():
        candidate = path_for(PathKind.RUN_DIR_ATTEMPT, root, **fields, attempt=attempt)
        attempt += 1
    return candidate


def resume_pending_runs(settings: Settings) -> int:
    """After a restart: launch every pending run, and start the waiting runs whose feeding steps have completed in the meantime."""
    run_ids = run_repository.pending_run_ids(settings)
    for run_id in run_ids:
        launch_run(settings, run_id)
    for experiment_id in sorted({int(run["experiment_id"]) for run in run_repository.waiting_runs(settings)}):
        run_ids += launch_waiting_runs(settings, experiment_id)
    return len(run_ids)


def rerun_failed_steps(settings: Settings, step: str | None = None) -> list[int]:
    if step is not None and step not in STEPS:
        raise ValueError(f"Unknown step: {step}")
    created: list[int] = []
    for run in run_repository.latest_failed_runs(settings, step):
        backend = "cluster" if is_sta_step(run["step"]) else (run["backend"] or "local")
        run_id = create_run(settings, int(run["experiment_id"]), str(run["step"]), json.loads(run["parameters_json"]),backend=backend, neuron_id=run["neuron_id"], is_test=False)
        launch_run(settings, run_id)
        created.append(run_id)
    return created


def launch_run(settings: Settings, run_id: int) -> None:
    global _EXECUTOR, _EXECUTOR_SIZE
    local_workers = int(settings.raw.get("local", {}).get("max_workers", 1))
    cluster_workers = int(settings.cluster.get("max_workers", 1))
    size = max(1, local_workers + cluster_workers)
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None or _EXECUTOR_SIZE != size:
            _EXECUTOR = ThreadPoolExecutor(max_workers=size, thread_name_prefix="astro-run")
            _EXECUTOR_SIZE = size
        executor = _EXECUTOR
    executor.submit(_execute_run, settings, run_id)


# ---- one run -------------------------------------------------------------------------------------------------------------------------------

def _execute_run(settings: Settings, run_id: int) -> None:
    """Run one step: build its command, run it, record the outcome. A cluster run only submits the job here; the cluster monitor finishes it."""
    run = run_repository.run_for_execution(settings, run_id)
    if run["backend"] == "cluster" and not settings.cluster.get("enabled", False):
        run_repository.update_run(settings, run_id, {"status": "failed", "ended_at": _now(), "command_json": json.dumps({"error": "Cluster backend disabled."})})
        return
    out = _allocate_run_dir(settings, run)
    out.mkdir(parents=True, exist_ok=False)
    stdout, stderr = path_for(PathKind.RUN_STDOUT_LOG, out), path_for(PathKind.RUN_STDERR_LOG, out)
    where = {"stdout_path": str(stdout), "stderr_path": str(stderr), "log_path": str(stdout), "output_dir": str(out)}
    runs_sta_job = is_sta_step(run["step"]) or is_motion_sta_step(run["step"])
    if runs_sta_job and run["backend"] == "cluster" and _latest_completed_output(settings, int(run["experiment_id"]), g.SPIKE_STEP) is None:
        warning = "STA requires a completed spike run for the same experiment."
        stderr.write_text(f"{warning}\n", encoding="utf-8")
        now = _now()
        run_repository.update_run(settings, run_id, {"status": "failed", "started_at": now, "ended_at": now, "exit_code": 1, **where, "command_json": json.dumps({"error": warning})})
        return
    builder = _sta_command if runs_sta_job else _COMMAND_BUILDERS.get(run["step"])
    cmd = builder(settings, run, out) if builder else _adapter_command(run, out, run["parameters_json"])
    run_repository.update_run(settings, run_id, {"status": "running", "started_at": _now(), **where, "command_json": json.dumps(cmd)})
    code = _run_process(settings, cmd, stdout, stderr)
    _record_outcome(settings, run, out, cmd, code, where)
    if code == 0 and run["step"] in STEPS_THAT_FEED_STA and not run["is_test"]:
        launch_waiting_runs(settings, int(run["experiment_id"]))
    if code == 0 and run["step"] == g.ONEP_ROI_STEP and not run["is_test"]:
        _launch_roi_traces(settings, int(run["experiment_id"]))


def _adapter_command(run, out: Path, params_json: str, extra_args: tuple[str, ...] = ()) -> list[str]:
    adapter = ADAPTER_MODULES[run["step"]]
    return [sys.executable, "-u", "-m", f"app.pipelines.{adapter}", "--experiment", run["source_path"], "--output", str(out), "--params-json", params_json, *extra_args]


def _preprocessing_command(settings: Settings, run, out: Path) -> list[str]:
    return _adapter_command(run, out, run["parameters_json"], ("--run-id", str(run["id"])))


def _sta_command(settings: Settings, run, out: Path) -> list[str]:
    """A cluster STA run also gets the runs it reads from and the cluster settings; a local one is a plain adapter call."""
    if run["backend"] != "cluster":
        return _adapter_command(run, out, run["parameters_json"])
    experiment_id = int(run["experiment_id"])
    spike_run = _latest_completed_output(settings, experiment_id, g.SPIKE_STEP)
    params = json.loads(run["parameters_json"])
    params["spike_run"] = str(spike_run)
    if is_motion_sta_step(run["step"]):  # the twin reads the movie the motion regression made, with the settings of the newest original run: both are written down, to tell later whether it is still the twin of the newest ones
        regression_run = _latest_completed_output(settings, experiment_id, g.MOTION_REGRESSION_STEP)
        original_run = _latest_completed_output(settings, experiment_id, sta_step(hypothesis_name(run["step"])))
        params["motion_regression_run"] = "" if regression_run is None else str(regression_run)
        params["original_run"] = "" if original_run is None else str(original_run)
    for step, key in ((g.BEHAVIOR_STEP, "behavior_run"), (g.ANATOMY_STEP, "anatomy_run")):
        found = _latest_completed_output(settings, experiment_id, step)
        if found is not None:
            params[key] = str(found)
    # the cluster settings once, without the credentials: those reach the adapter through the environment (_process_env)
    params["cluster"] = {key: value for key, value in settings.cluster.items() if key not in CLUSTER_ENV_VARS}
    return _adapter_command(run, out, json.dumps(params))


def _reads_runs_command(inputs: dict[str, str]):
    """The command builder of a cluster step that reads the newest completed runs of other steps: `inputs` is {adapter parameter: step}. The parameter holds the run folder (empty when
    there is none: the adapter says what to run first), and the cluster settings are added (without the credentials: those reach the adapter through the environment)."""
    def build(settings: Settings, run, out: Path) -> list[str]:
        found = {key: _latest_completed_output(settings, int(run["experiment_id"]), step) for key, step in inputs.items()}
        params = {**json.loads(run["parameters_json"]), **{key: "" if path is None else str(path) for key, path in found.items()},
                  "cluster": {key: value for key, value in settings.cluster.items() if key not in CLUSTER_ENV_VARS}}
        return _adapter_command(run, out, json.dumps(params))
    return build


def _motion_comparison_command(settings: Settings, run, out: Path) -> list[str]:
    """The command of the motion comparison: the newest completed STA run of each motion-controlled hypothesis and of its twin (empty when there is none: the adapter says what to run first)."""
    def folder(step: str) -> str:
        found = _latest_completed_output(settings, int(run["experiment_id"]), step)
        return "" if found is None else str(found)
    pairs = {hypothesis_name(twin): {"original": folder(sta_step(hypothesis_name(twin))), "twin": folder(twin)} for twin in motion_sta_steps()}
    return _adapter_command(run, out, json.dumps({**json.loads(run["parameters_json"]), g.MOTION_PAIRS_PARAM: pairs}))


# step -> function(settings, run, out) giving the command line; a step that is not listed is a plain adapter call
_COMMAND_BUILDERS = {
    g.PREPROCESSING_STEP: _preprocessing_command,
    g.MOTION_REGRESSION_STEP: _reads_runs_command({}),  # reads the files of the experiment folder: the adapter gets the cluster settings only
    g.MOTION_COMPARISON_STEP: _motion_comparison_command,
    g.DECOMPOSITION_STEP: _reads_runs_command({"sta_run": sta_step(g.DECOMPOSITION_HYPOTHESIS)}),
    g.SNAPT_STEP: _reads_runs_command({"sta_run": sta_step(g.DECOMPOSITION_HYPOTHESIS), "decomposition_run": g.DECOMPOSITION_STEP}),
    g.ONEP_STA_STEP: _reads_runs_command({}),  # reads the files of the experiment folder: the adapter gets the cluster settings only
    g.ONEP_ROI_STEP: _reads_runs_command({"sta_run": g.ONEP_STA_STEP}),
    g.ONEP_TRACE_STEP: _reads_runs_command({"roi_run": g.ONEP_ROI_STEP}),
}


def _process_env(settings: Settings) -> dict:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(settings.project_root) + os.pathsep + env.get("PYTHONPATH", "")
    cluster = settings.cluster
    for key, env_key in CLUSTER_ENV_VARS.items():
        value = cluster.get(key)
        if value not in (None, ""):
            env[env_key] = str(value)
    return env


def _run_process(settings: Settings, cmd: list[str], stdout: Path, stderr: Path) -> int:
    """Run the command with its output in the two log files; exit code 1 when it could not be started (the reason goes to the stderr log)."""
    try:
        with stdout.open("w", encoding="utf-8") as so, stderr.open("w", encoding="utf-8") as se:
            return subprocess.run(cmd, cwd=settings.project_root, env=_process_env(settings), text=True, stdout=so, stderr=se).returncode
    except (OSError, ValueError) as exc:  # not startable (missing interpreter, bad arguments)
        stderr.write_text(str(exc), encoding="utf-8")
        return 1


def prune_superseded_runs(settings: Settings, run_id: int) -> None:
    """Delete the output folders of the runs that the completed run `run_id` replaces (older runs of the same experiment, cell and step): their results are out of date and only take up space.
    The rows stay in the database, so the run lists still show them. A folder outside the outputs root is never touched."""
    for old in run_repository.superseded_runs(settings, run_id):
        folder = run_dir(settings, int(old["id"]), bool(old["is_test"]))
        root = settings.test_output_root if old["is_test"] else settings.output_root
        if folder.exists() and folder.resolve().parent == Path(root).resolve():
            shutil.rmtree(folder)


def _record_outcome(settings: Settings, run, out: Path, cmd: list[str], code: int, where: dict) -> None:
    """A cluster run whose adapter submitted a job stays 'queued' (the cluster monitor completes it); everything else ends now."""
    submitted = run["backend"] == "cluster" and code == 0 and path_for(PathKind.CLUSTER_JOB_ID, out).exists()
    manifest = output_manifest(out)
    fields = {
        "status": "queued" if submitted else ("completed" if code == 0 else "failed"),
        "ended_at": None if submitted else _now(),
        "exit_code": None if submitted else code,
        "stdout_path": where["stdout_path"], "stderr_path": where["stderr_path"], "log_path": where["log_path"],
        "command_json": json.dumps(cmd), "output_manifest_json": json.dumps(manifest),
    }
    run_repository.finish_run(settings, int(run["id"]), fields, manifest, int(run["experiment_id"]), mark_preprocessing_running=submitted and run["step"] == g.PREPROCESSING_STEP)
    if fields["status"] == "completed":
        prune_superseded_runs(settings, int(run["id"]))


def _newest_completed(settings: Settings, experiment_id: int, step: str) -> bool:
    row = run_repository.latest_run(settings, experiment_id, step, status=None)
    return row is not None and row["status"] == "completed"


def launch_waiting_runs(settings: Settings, experiment_id: int) -> list[int]:
    """Start the WAITING runs of an experiment whose steps have all completed (steps_needed); returns the ids it launched.

    Called when a step that others wait for completes. It creates no run (start_analysis and start_motion_control do), and it leaves a waiting run alone while another run of
    the same step is pending, queued or running. A run of the motion control waits for the NEWEST run of each step it needs (an older completed one does not count: it is being redone)."""
    completed = run_repository.steps_with_status(settings, experiment_id, ("completed",))
    busy = run_repository.steps_with_status(settings, experiment_id, ("pending", "queued", "running"))
    launched: list[int] = []
    for run in run_repository.waiting_runs(settings, experiment_id):
        run_id = int(run["id"])
        needed = steps_needed(run["step"], json.loads(run["parameters_json"]))
        motion = is_motion_sta_step(run["step"]) or run["step"] == g.MOTION_COMPARISON_STEP
        if run["step"] in busy or not (all(_newest_completed(settings, experiment_id, step) for step in needed) if motion else needed <= completed):
            continue
        if run_repository.release_waiting_run(settings, run_id):
            launch_run(settings, run_id)
            busy.add(run["step"])
            launched.append(run_id)
    return launched


def _launch_roi_traces(settings: Settings, experiment_id: int) -> int | None:
    """The whole-movie traces of the ROIs are always wanted: start them (on the cluster) as soon as the ROIs of a 1P experiment are found, over the newest completed ROI run. Returns the run id,
    None when a traces run of the experiment is already pending, queued or running (its job reads the ROIs when it starts, so it is left alone)."""
    if g.ONEP_TRACE_STEP in run_repository.steps_with_status(settings, experiment_id, ACTIVE_STATUSES):
        return None
    run_id = create_run(settings, experiment_id, g.ONEP_TRACE_STEP, {}, backend="cluster")
    launch_run(settings, run_id)
    return run_id


def _latest_completed_output(settings: Settings, experiment_id: int, step: str) -> Path | None:
    row = run_repository.latest_run(settings, experiment_id, step)
    return None if row is None else run_dir(settings, int(row["id"]), bool(row["is_test"]))
