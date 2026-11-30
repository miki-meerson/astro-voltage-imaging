"""Database access for analysis runs (the analysis_runs and artifacts tables). The only place the run code (app/services/runs.py) touches SQL."""
from __future__ import annotations

import json

from app.db.core import connect, tx
from app.db.experiment_repository import STAGE_PREPROCESSING_REVIEW, STAGE_PREPROCESSING_RUNNING
from app.settings import Settings
from utils import globals_utils as g

# columns update_run may set (the names are put into the SQL text, so only these are accepted)
RUN_COLUMNS = frozenset({
    "status", "started_at", "ended_at", "exit_code", "stdout_path", "stderr_path", "log_path", "output_dir", "command_json", "output_manifest_json",
    "review_note",
})


def next_run_id(conn) -> int:
    conn.execute("INSERT OR IGNORE INTO run_id_sequence(id,next_id) VALUES(1,1)")
    conn.execute(
        """
        UPDATE run_id_sequence
        SET next_id = MAX(next_id, (SELECT COALESCE(MAX(id), 0) + 1 FROM analysis_runs))
        WHERE id=1
        """
    )
    row = conn.execute(
        """
        UPDATE run_id_sequence
        SET next_id = next_id + 1
        WHERE id=1
        RETURNING next_id - 1 AS run_id
        """
    ).fetchone()
    return int(row["run_id"])


def insert_run(settings: Settings, experiment_id: int, step: str, params: dict, backend: str, neuron_id: int | None, is_test: bool, status: str = "pending") -> int:
    with tx(settings) as conn:
        run_id = next_run_id(conn)
        conn.execute(
            "INSERT INTO analysis_runs(id,experiment_id,neuron_id,step,backend,status,is_test,parameters_json) VALUES(?,?,?,?,?,?,?,?)",
            (run_id, experiment_id, neuron_id, step, backend, status, int(is_test), json.dumps(params)),
        )
        return run_id


def run_folder_row(settings: Settings, run_id: int):
    """What run_dir needs to find a run's folder (None when the run is unknown)."""
    with tx(settings) as conn:
        return conn.execute(
            """
            SELECT r.id,r.step,r.neuron_id,r.output_dir,r.stdout_path,e.canonical_id,n.pipeline_neuron_id
            FROM analysis_runs r
            JOIN experiments e ON e.id=r.experiment_id
            LEFT JOIN neurons n ON n.id=r.neuron_id
            WHERE r.id=?
            """,
            (run_id,),
        ).fetchone()


def run_for_execution(settings: Settings, run_id: int):
    """The run row with its experiment's source folder and the cell's pipeline number."""
    with tx(settings) as conn:
        return conn.execute(
            """
            SELECT r.*,e.source_path,e.canonical_id,n.pipeline_neuron_id
            FROM analysis_runs r
            JOIN experiments e ON e.id=r.experiment_id
            LEFT JOIN neurons n ON n.id=r.neuron_id
            WHERE r.id=?
            """,
            (run_id,),
        ).fetchone()


def update_run(settings: Settings, run_id: int, fields: dict) -> None:
    unknown = set(fields) - RUN_COLUMNS
    if unknown:
        raise ValueError(f"Unknown analysis_runs columns: {sorted(unknown)}")
    assignments = ",".join(f"{name}=?" for name in fields)
    with tx(settings) as conn:
        conn.execute(f"UPDATE analysis_runs SET {assignments} WHERE id=?", (*fields.values(), run_id))


def _replace_artifacts(conn, run_id: int, manifest: list[dict]) -> None:
    """Make the artifacts table of a run match its manifest."""
    conn.execute("DELETE FROM artifacts WHERE run_id=?", (run_id,))
    for item in manifest:
        conn.execute("INSERT INTO artifacts(run_id,artifact_type,relative_path,size_bytes) VALUES(?,?,?,?)", (run_id, item["type"], item["path"], item["size"]))


def finish_run(settings: Settings, run_id: int, fields: dict, manifest: list[dict], experiment_id: int, mark_preprocessing_running: bool) -> None:
    """Final state of a run: its columns, its artifacts and, for a submitted preprocessing job, the experiment's stage - in one transaction."""
    unknown = set(fields) - RUN_COLUMNS
    if unknown:
        raise ValueError(f"Unknown analysis_runs columns: {sorted(unknown)}")
    assignments = ",".join(f"{name}=?" for name in fields)
    with tx(settings) as conn:
        conn.execute(f"UPDATE analysis_runs SET {assignments} WHERE id=?", (*fields.values(), run_id))
        _replace_artifacts(conn, run_id, manifest)
        if mark_preprocessing_running:
            conn.execute("UPDATE experiments SET workflow_stage=?,updated_at=CURRENT_TIMESTAMP WHERE id=?", (STAGE_PREPROCESSING_RUNNING, experiment_id))


def pending_run_ids(settings: Settings) -> list[int]:
    with tx(settings) as conn:
        return [int(row["id"]) for row in conn.execute("SELECT id FROM analysis_runs WHERE status='pending' ORDER BY id")]


def superseded_runs(settings: Settings, run_id: int) -> list[dict]:
    """The runs that a completed run replaces: the older runs (id, is_test) of the same experiment, cell and step that are not waiting, pending, queued or running."""
    with connect(settings) as conn:
        rows = conn.execute(
            """
            SELECT old.id, old.is_test
            FROM analysis_runs old
            JOIN analysis_runs new ON new.id=? AND old.experiment_id=new.experiment_id AND old.step=new.step AND old.is_test=new.is_test AND old.neuron_id IS new.neuron_id
            WHERE old.id<new.id AND old.status NOT IN ('waiting','pending','queued','running')
            """,
            (run_id,),
        )
        return [dict(row) for row in rows]


def latest_failed_runs(settings: Settings, step: str | None, kind: str = g.KIND_TWO_PHOTON) -> list[dict]:
    """The newest run of each experiment of type `kind` and step (real runs only) when it failed and no run of that step is waiting, pending, queued or running."""
    params: list[object] = [kind]
    step_filter = ""
    if step is not None:
        step_filter = "AND r.step=?"
        params.append(step)
    with tx(settings) as conn:
        return [
            dict(row)
            for row in conn.execute(
                f"""
                SELECT r.*
                FROM analysis_runs r
                JOIN experiments e ON e.id=r.experiment_id AND e.kind=?
                JOIN (
                    SELECT experiment_id,step,MAX(id) AS run_id
                    FROM analysis_runs
                    WHERE is_test=0
                    GROUP BY experiment_id,step
                ) latest ON latest.run_id=r.id
                WHERE r.status='failed'
                  AND NOT EXISTS (
                    SELECT 1
                    FROM analysis_runs active
                    WHERE active.experiment_id=r.experiment_id
                      AND active.step=r.step
                      AND active.is_test=0
                      AND active.status IN ('waiting','pending','queued','running')
                )
                {step_filter}
                ORDER BY r.experiment_id,r.step
                """,
                params,
            )
        ]


def latest_run(settings: Settings, experiment_id: int, step: str, status: str | None = "completed", conn=None) -> dict | None:
    """The newest real (not test) run row of a step of an experiment (all columns) with this status (None: any status); None when there is none.
    Pass `conn` to look inside the caller's own connection."""
    status_filter, args = ("AND status=?", (experiment_id, step, status)) if status is not None else ("", (experiment_id, step))
    sql = f"SELECT * FROM analysis_runs WHERE experiment_id=? AND step=? AND is_test=0 {status_filter} ORDER BY id DESC LIMIT 1"
    if conn is not None:
        row = conn.execute(sql, args).fetchone()
    else:
        with connect(settings) as own:
            row = own.execute(sql, args).fetchone()
    return dict(row) if row is not None else None


def steps_with_status(settings: Settings, experiment_id: int, statuses: tuple[str, ...]) -> set[str]:
    """The steps of an experiment that have a real (not test) run in one of `statuses`."""
    marks = ",".join("?" for _ in statuses)
    with connect(settings) as conn:
        rows = conn.execute(f"SELECT DISTINCT step FROM analysis_runs WHERE experiment_id=? AND is_test=0 AND status IN ({marks})", (experiment_id, *statuses))
        return {str(row["step"]) for row in rows}


def waiting_runs(settings: Settings, experiment_id: int | None = None) -> list[dict]:
    """The real runs that wait for the steps that feed them (id, experiment_id, step, parameters_json), oldest first; of one experiment, or of all."""
    where, args = ("AND experiment_id=?", (experiment_id,)) if experiment_id is not None else ("", ())
    with connect(settings) as conn:
        rows = conn.execute(f"SELECT id,experiment_id,step,parameters_json FROM analysis_runs WHERE status='waiting' AND is_test=0 {where} ORDER BY id", args)
        return [dict(row) for row in rows]


def release_waiting_run(settings: Settings, run_id: int) -> bool:
    """Turn a waiting run into a pending one; True when this call did it (so only one caller launches the run)."""
    with tx(settings) as conn:
        return conn.execute("UPDATE analysis_runs SET status='pending' WHERE id=? AND status='waiting'", (run_id,)).rowcount == 1


def latest_step_statuses(settings: Settings) -> dict[int, dict[str, str]]:
    """{experiment id: {step: status of that step's newest real (not test) run}}. The rule that turns this into an experiment status is runs.pipeline_status."""
    result: dict[int, dict[str, str]] = {}
    with tx(settings) as conn:
        for r in conn.execute(
            """
            SELECT r.experiment_id, r.step, r.status
            FROM analysis_runs r
            JOIN (SELECT experiment_id,step,MAX(id) AS run_id FROM analysis_runs WHERE is_test=0 GROUP BY experiment_id,step) latest ON latest.run_id=r.id
            """
        ):
            result.setdefault(int(r["experiment_id"]), {})[r["step"]] = r["status"]
    return result


# ---- what the Slurm monitor (app/services/slurm_monitor.py) reads and writes -------------------------------------------------------------

def active_cluster_runs(settings: Settings, step_pattern: str) -> list[dict]:
    """The cluster runs that are queued or running, of the steps matching `step_pattern` (a step name, or a prefix ending in %):
    id, status, output_dir, stderr_path, experiment_id (oldest first)."""
    with connect(settings) as conn:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT id,status,output_dir,stderr_path,experiment_id FROM analysis_runs WHERE step LIKE ? AND backend='cluster' AND status IN ('queued','running') ORDER BY id",
                (step_pattern,),
            )
        ]


def set_run_status(settings: Settings, run_id: int, status: str) -> None:
    with tx(settings) as conn:
        conn.execute("UPDATE analysis_runs SET status=? WHERE id=?", (status, run_id))


def finish_cluster_run(settings: Settings, run_id: int, status: str, ended_at: str, exit_code: int | None, manifest: list[dict], note: str) -> None:
    """A cluster run that the monitor saw end: status, end time, exit code, note, and its artifacts."""
    with tx(settings) as conn:
        conn.execute(
            "UPDATE analysis_runs SET status=?,ended_at=?,exit_code=?,output_manifest_json=?,review_note=? WHERE id=?",
            (status, ended_at, exit_code, json.dumps(manifest), note, run_id),
        )
        _replace_artifacts(conn, run_id, manifest)


def fail_run_with_note(settings: Settings, run_id: int, ended_at: str, note: str) -> None:
    with tx(settings) as conn:
        conn.execute("UPDATE analysis_runs SET status='failed',ended_at=?,exit_code=1,review_note=? WHERE id=?", (ended_at, note, run_id))


def preprocessing_step_rows(settings: Settings, run_id: int) -> list[dict]:
    """The steps of a preprocessing run in order: step_name, status, slurm_job_id, slurm_log_path, submitted_at, ended_at, message."""
    with connect(settings) as conn:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT step_name,status,slurm_job_id,slurm_log_path,submitted_at,ended_at,message FROM preprocessing_steps WHERE run_id=? ORDER BY step_order",
                (run_id,),
            )
        ]


def mark_preprocessing_step_active(settings: Settings, run_id: int, step_name: str, status: str, started_at: str | None) -> None:
    """The step the monitor saw queued or running: the step and its run get that status; the step's start time is kept once set."""
    with tx(settings) as conn:
        conn.execute("UPDATE analysis_runs SET status=? WHERE id=?", (status, run_id))
        conn.execute(
            "UPDATE preprocessing_steps SET status=?,started_at=COALESCE(started_at,?) WHERE run_id=? AND step_name=?",
            (status, started_at, run_id, step_name),
        )


def fail_preprocessing_step(settings: Settings, run_id: int, experiment_id: int, step_name: str, ended_at: str, note: str, manifest: list[dict]) -> None:
    """A preprocessing step failed: the step, the run and the experiment's stage."""
    with tx(settings) as conn:
        conn.execute("UPDATE preprocessing_steps SET status='failed',ended_at=?,exit_code=1,message=? WHERE run_id=? AND step_name=?", (ended_at, note, run_id, step_name))
        conn.execute(
            "UPDATE analysis_runs SET status='failed',ended_at=?,exit_code=1,output_manifest_json=?,review_note=? WHERE id=?",
            (ended_at, json.dumps(manifest), note, run_id),
        )
        conn.execute("UPDATE experiments SET workflow_stage='preprocessing_failed',updated_at=CURRENT_TIMESTAMP WHERE id=?", (experiment_id,))


def complete_preprocessing_step(settings: Settings, run_id: int, step_name: str, ended_at: str) -> None:
    with tx(settings) as conn:
        conn.execute("UPDATE preprocessing_steps SET status='completed',ended_at=?,exit_code=0 WHERE run_id=? AND step_name=?", (ended_at, run_id, step_name))


def claim_preprocessing_step(settings: Settings, run_id: int, step_name: str) -> bool:
    """Mark a pending step that has no Slurm job yet as 'submitting'; True when this call got it (so only one submitter proceeds)."""
    with tx(settings) as conn:
        updated = conn.execute(
            "UPDATE preprocessing_steps SET status='submitting' WHERE run_id=? AND step_name=? AND status='pending' AND COALESCE(slurm_job_id, '')=''",
            (run_id, step_name),
        ).rowcount
    return updated == 1


def complete_preprocessing_run(settings: Settings, run_id: int, experiment_id: int, ended_at: str, manifest: list[dict]) -> None:
    """The last preprocessing step finished: the run is completed and the experiment waits for the preprocessing review."""
    with tx(settings) as conn:
        conn.execute("UPDATE analysis_runs SET status='completed',ended_at=?,exit_code=0,output_manifest_json=? WHERE id=?", (ended_at, json.dumps(manifest), run_id))
        _replace_artifacts(conn, run_id, manifest)
        conn.execute(
            "UPDATE experiments SET workflow_stage=?,preprocessing_review_state='unreviewed',updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (STAGE_PREPROCESSING_REVIEW, experiment_id),
        )


# ---- run pages ----------------------------------------------------------------------------------------------------------------------------

def run_with_experiment(settings: Settings, run_id: int) -> dict | None:
    """One run with its experiment's canonical_id and source_path (None when unknown)."""
    with connect(settings) as conn:
        row = conn.execute("SELECT r.*,e.canonical_id,e.source_path FROM analysis_runs r JOIN experiments e ON e.id=r.experiment_id WHERE r.id=?", (run_id,)).fetchone()
    return dict(row) if row is not None else None


def run_row(settings: Settings, run_id: int) -> dict | None:
    with connect(settings) as conn:
        row = conn.execute("SELECT * FROM analysis_runs WHERE id=?", (run_id,)).fetchone()
    return dict(row) if row is not None else None
