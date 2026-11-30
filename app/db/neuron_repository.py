"""Database access for the cell (neuron) pages: the cell with its experiment, the runs of its experiment.

Every function takes plain arguments and returns plain data (dicts, lists); none returns a connection or a cursor.
"""
from __future__ import annotations

from app.db import run_repository
from app.db.core import connect
from app.settings import Settings


def neuron_row(settings: Settings, neuron_id: int) -> dict | None:
    """The cell joined with its experiment: the neurons columns plus canonical_id, source_path and experiment_id; None when the cell is unknown."""
    with connect(settings) as conn:
        return _neuron_row(conn, neuron_id)


def _neuron_row(conn, neuron_id: int) -> dict | None:
    row = conn.execute(
        "SELECT n.*,e.canonical_id,e.source_path,e.id AS experiment_id FROM neurons n JOIN experiments e ON e.id=n.experiment_id WHERE n.id=?",
        (neuron_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def neuron_with_latest_run(settings: Settings, neuron_id: int, step: str) -> tuple[dict | None, dict | None]:
    """(cell with its experiment, latest completed run of `step` of its experiment); (None, None) when the cell is unknown."""
    with connect(settings) as conn:
        neuron = _neuron_row(conn, neuron_id)
        if neuron is None:
            return None, None
        return neuron, run_repository.latest_run(settings, int(neuron["experiment_id"]), step, conn=conn)
