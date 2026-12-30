"""
The database of training runs, one SQLite file.

Every run keeps its settings, its loss per epoch, the recorded weights, its
predictions on the test part, its forecast and its scores, so old runs can be
looked at and compared long after they were trained.
"""

import json
import sqlite3
import time
from contextlib import contextmanager

LOCK_TIMEOUT_SECONDS = 30
QUEUED, RUNNING, FINISHED = "queued", "running", "finished"
FAILED, STOPPED = "failed", "stopped"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    network       TEXT NOT NULL,           -- key of catalog.NETWORKS
    language      TEXT NOT NULL,           -- 'c' or 'py'
    dataset       TEXT NOT NULL,
    task          TEXT NOT NULL,           -- 'forecast', 'logic', 'direction'
    options       TEXT NOT NULL,           -- JSON object
    note          TEXT NOT NULL DEFAULT '',
    imported_from TEXT UNIQUE,             -- parameter file, if imported
    status        TEXT NOT NULL,
    error         TEXT,
    epoch         INTEGER,                 -- epochs trained so far
    epochs        INTEGER,                 -- epochs the run will train
    created_at    REAL NOT NULL,           -- seconds since 1970
    started_at    REAL,
    finished_at   REAL,
    test_start    INTEGER,                 -- first position of the test part
    accuracy      REAL,
    samples       INTEGER,                 -- samples behind accuracy
    history       TEXT,                    -- header of the history file
    log           TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS epochs (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    epoch  INTEGER NOT NULL,
    loss REAL, validation_loss REAL, accuracy REAL, validation_accuracy REAL,
    PRIMARY KEY (run_id, epoch)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS snapshots (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    epoch  INTEGER NOT NULL,
    record TEXT NOT NULL,                  -- line of the history file
    PRIMARY KEY (run_id, epoch)
);
CREATE TABLE IF NOT EXISTS predictions (
    run_id    INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    position  INTEGER NOT NULL,            -- of the predicted value
    previous  REAL NOT NULL,               -- the value before it
    actual    REAL NOT NULL,
    predicted REAL,                        -- NULL if not finite
    PRIMARY KEY (run_id, position)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS forecasts (
    run_id   INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    value    REAL,
    PRIMARY KEY (run_id, position)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS classes (
    run_id    INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    actual    TEXT NOT NULL,
    predicted TEXT NOT NULL,
    count     INTEGER NOT NULL,
    PRIMARY KEY (run_id, actual, predicted)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS moves (       -- in the last tenth of the series
    run_id    INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    horizon   INTEGER NOT NULL,            -- steps ahead
    actual    TEXT NOT NULL,               -- 'up' or 'down'
    predicted TEXT NOT NULL,               -- 'up', 'down' or 'none'
    count     INTEGER NOT NULL,
    PRIMARY KEY (run_id, horizon, actual, predicted)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS scores (
    run_id        INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    horizon       INTEGER NOT NULL,        -- steps ahead
    mae REAL, rmse REAL,
    baseline_rmse REAL,                    -- of repeating the last value
    direction     REAL,                    -- share of moves in the right way
    positions     INTEGER NOT NULL,        -- forecasts behind the scores
    PRIMARY KEY (run_id, horizon)
) WITHOUT ROWID;
"""

EPOCH_FIELDS = ("loss", "validation_loss", "accuracy", "validation_accuracy")
# Fields of a run that lists leave out because they can be long.
LONG_FIELDS = ("log", "history")


class Database:
    """Access to the SQLite file; every call opens its own connection."""

    def __init__(self, path):
        """
        Open the database, creating it if needed.

        Purpose: prepare the tables and tidy up after a server that was
        stopped while runs were going.

        Args:
            path: SQLite file.
        """
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)
            # An interrupted import can simply be repeated.
            db.execute("DELETE FROM runs WHERE imported_from IS NOT NULL "
                       "AND status IN (?, ?)", (QUEUED, RUNNING))
            db.execute(
                "UPDATE runs SET status = ?, finished_at = ?, "
                "error = 'The server stopped during this run' "
                "WHERE status IN (?, ?)",
                (FAILED, time.time(), QUEUED, RUNNING))

    @contextmanager
    def connect(self):
        """
        Open a connection for one group of changes.

        Purpose: the server and the trainer work in several threads, and
        SQLite connections belong to one thread each. The changes are saved
        together, or not at all if an error occurs.

        Returns:
            Context manager that gives the connection.
        """
        db = sqlite3.connect(self.path, timeout=LOCK_TIMEOUT_SECONDS)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def add_run(self, **fields):
        """
        Add a run.

        Purpose: called when a run is requested or imported.

        Args:
            **fields: columns of the table runs; options may be a dict.

        Returns:
            The id of the run.
        """
        fields = {"created_at": time.time(), **fields,
                  "options": json.dumps(fields["options"])}
        names = ", ".join(fields)
        marks = ", ".join("?" * len(fields))
        with self.connect() as db:
            return db.execute(f"INSERT INTO runs ({names}) VALUES ({marks})",
                              tuple(fields.values())).lastrowid

    def update_run(self, run_id, **fields):
        """
        Change columns of a run.

        Purpose: progress and final state.

        Args:
            run_id: the run.
            **fields: columns of the table runs with their new values.
        """
        changes = ", ".join(f"{name} = ?" for name in fields)
        with self.connect() as db:
            db.execute(f"UPDATE runs SET {changes} WHERE id = ?",
                       (*fields.values(), run_id))

    def add_epochs(self, run_id, records, snapshots=()):
        """
        Save the scores of some epochs, and the weights if recorded.

        Purpose: called again and again while a run is going.

        Args:
            run_id: the run.
            records: dicts with epoch and any of EPOCH_FIELDS.
            snapshots: (epoch, line of the history file) pairs.
        """
        with self.connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO epochs VALUES (?, ?, ?, ?, ?, ?)",
                [(run_id, record["epoch"],
                  *(record.get(name) for name in EPOCH_FIELDS))
                 for record in records])
            db.executemany(
                "INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?)",
                [(run_id, epoch, line) for epoch, line in snapshots])

    def add_rows(self, table, run_id, rows):
        """
        Save results of a run.

        Purpose: predictions, forecasts, classes, moves and scores.

        Args:
            table: name of the table.
            run_id: the run.
            rows: list of tuples with the columns after run_id.
        """
        if not rows:
            return
        marks = ", ".join("?" * (len(rows[0]) + 1))
        with self.connect() as db:
            db.executemany(f"INSERT INTO {table} VALUES ({marks})",
                           [(run_id, *row) for row in rows])

    def delete_run(self, run_id):
        """
        Remove a run and everything saved about it.

        Purpose: the delete button.

        Args:
            run_id: the run.
        """
        with self.connect() as db:
            db.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def runs(self):
        """
        List all runs with their scores, newest first.

        Purpose: the history page, the ranking and the overview.

        Returns:
            List of dicts without the long fields.
        """
        with self.connect() as db:
            scores = self._by_run(db, "scores", "horizon")
            moves = self._by_run(db, "moves", "horizon")
            rows = db.execute("SELECT * FROM runs "
                              "ORDER BY created_at DESC, id DESC")
            return [self._run(row, scores.get(row["id"], []),
                              moves.get(row["id"], []), LONG_FIELDS)
                    for row in rows]

    @staticmethod
    def _by_run(db, table, order):
        """
        Read a table of results of all runs.

        Purpose: the list of runs needs them all at once.

        Args:
            db: open connection.
            table: name of the table.
            order: column to sort by.

        Returns:
            Dict from run id to a list of dicts without run_id.
        """
        found = {}
        for row in db.execute(f"SELECT * FROM {table} ORDER BY {order}"):
            item = dict(row)
            found.setdefault(item.pop("run_id"), []).append(item)
        return found

    def run(self, run_id):
        """
        Read one run with its scores, epochs and class counts.

        Purpose: the page of a run.

        Args:
            run_id: the run.

        Returns:
            Dict, or None if there is no such run.
        """
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id = ?",
                             (run_id,)).fetchone()
            if not row:
                return None
            scores = self._select(db, "scores", run_id, "horizon")
            moves = self._select(db, "moves", run_id, "horizon")
            return {**self._run(row, scores, moves, ("history",)),
                    "has_history": row["history"] is not None,
                    "curve": self._select(db, "epochs", run_id, "epoch"),
                    "classes": self._select(db, "classes", run_id, "actual")}

    @staticmethod
    def _run(row, scores, moves, hidden):
        """
        Turn a row of the table runs into a dict for the page.

        Purpose: shared by runs and run.

        Args:
            row: database row.
            scores: its scores.
            moves: its counts of real and predicted moves.
            hidden: columns to leave out.

        Returns:
            The dict.
        """
        item = {key: row[key] for key in row.keys() if key not in hidden}
        return {**item, "options": json.loads(row["options"]),
                "scores": scores, "moves": moves}

    @staticmethod
    def _select(db, table, run_id, order):
        """
        Read the rows of a run from one table.

        Purpose: shared by the methods that read results.

        Args:
            db: open connection.
            table: name of the table.
            run_id: the run.
            order: column to sort by.

        Returns:
            List of dicts without run_id.
        """
        rows = db.execute(f"SELECT * FROM {table} WHERE run_id = ? "
                          f"ORDER BY {order}", (run_id,))
        return [{key: row[key] for key in row.keys() if key != "run_id"}
                for row in rows]

    def predictions(self, run_id):
        """
        Read the predictions and the forecast of a run.

        Purpose: the time-series charts and the scores.

        Args:
            run_id: the run.

        Returns:
            (predictions, forecast): lists of tuples, (position, previous,
            actual, predicted) and (position, value).
        """
        with self.connect() as db:
            predictions = db.execute(
                "SELECT position, previous, actual, predicted FROM "
                "predictions WHERE run_id = ? ORDER BY position", (run_id,))
            forecast = db.execute(
                "SELECT position, value FROM forecasts WHERE run_id = ? "
                "ORDER BY position", (run_id,))
            return ([tuple(row) for row in predictions],
                    [tuple(row) for row in forecast])

    def history(self, run_id):
        """
        Read the recorded training of a run.

        Purpose: the replay of the changing weights.

        Args:
            run_id: the run.

        Returns:
            (header, snapshots) as JSON texts, or None if not recorded.
        """
        with self.connect() as db:
            row = db.execute("SELECT history FROM runs WHERE id = ?",
                             (run_id,)).fetchone()
            if not row or row["history"] is None:
                return None
            records = db.execute("SELECT record FROM snapshots WHERE "
                                 "run_id = ? ORDER BY epoch", (run_id,))
            return row["history"], [record["record"] for record in records]
