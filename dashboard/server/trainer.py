"""
Running the networks and saving what they produce.

A run is one start of a network's own program, exactly as from a terminal.
It writes into a folder of its own, dashboard/runs/<id>, while this module
follows its output and its history file. When it has finished, its results
and scores go into the database.
"""

import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

import evaluation
import result_files
from catalog import (FORECAST, LOGIC, NETWORKS, ROOT, check_options,
                     languages)
from common.timeseries import load_series
from database import FAILED, FINISHED, QUEUED, RUNNING, STOPPED

DASHBOARD = ROOT / "dashboard"
BUILD_FOLDER = DASHBOARD / "build"
RUNS_FOLDER = DASHBOARD / "runs"
RUNS_AT_ONCE = 2   # default; the server has an option for it
POLL_SECONDS = 0.4
# Enough to see the training evolve, few enough for a browser to hold.
SNAPSHOTS_PER_RUN = 60
MAX_LOG_CHARACTERS = 100_000
NICENESS = 10
STOP_SECONDS = 5
NOT_RANKED = ("Not ranked: it trained on part of the last tenth of the "
              "series, which decides the ranking")


class RunError(Exception):
    """A run that cannot go on, with a message for the user."""


def compile_program(entry, folder=BUILD_FOLDER):
    """
    Compile the C version of a network if its sources changed.

    Purpose: the user does not have to compile anything first.

    Args:
        entry: description from catalog.NETWORKS.
        folder: where compiled programs are kept.

    Returns:
        Path of the program.
    """
    common = ROOT / "common"
    sources = [ROOT / entry["folder"] / f"{entry['program']}.c",
               *(common / f"{name}.c" for name in entry["sources"])]
    program = folder / entry["program"]
    newest = max(path.stat().st_mtime
                 for path in [*sources, *common.glob("*.h")])
    if program.exists() and program.stat().st_mtime > newest:
        return program

    folder.mkdir(parents=True, exist_ok=True)
    try:
        done = subprocess.run(
            ["gcc", "-std=c99", "-O2", *map(str, sources), "-o",
             str(program), "-lm"],
            capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise RunError("gcc was not found; install it or choose Python")
    if done.returncode != 0:
        raise RunError(f"The C program does not compile:\n{done.stderr}")
    return program


def program_command(entry, language):
    """
    Build the start of the command line of a network.

    Purpose: make both versions print each line at once, so that progress
    can be followed.

    Args:
        entry: description from catalog.NETWORKS.
        language: "c" or "py".

    Returns:
        List of words.
    """
    if language == "py":
        return [sys.executable, "-u", f"{entry['program']}.py"]
    program = str(compile_program(entry))
    return (["stdbuf", "-oL", program] if shutil.which("stdbuf")
            else [program])


def option_words(entry, options, data, history):
    """
    Build the options of a network's command line.

    Purpose: translate a run into what the program understands.

    Args:
        entry: description from catalog.NETWORKS.
        options: checked options of the run.
        data: data file.
        history: file to record the training in.

    Returns:
        List of words.
    """
    is_logic = entry["task"] == LOGIC
    words = [*entry["arguments"], "--logic" if is_logic else "--data",
             str(data)]
    for name, value in options.items():
        words += [f"--{name}", str(value)]
    if entry["history"]:
        interval = entry["interval"] or math.ceil(
            options["epochs"] / SNAPSHOTS_PER_RUN)
        words += ["--history", str(history), "--history-every",
                  str(interval)]
    test_samples = data.with_name(f"{data.stem}_test.csv")
    if is_logic and test_samples.exists():
        words += ["--predict", str(test_samples)]
    return words


class Progress:
    """Follows a program that is training and saves what it reports."""

    def __init__(self, database, run_id, folder, has_history):
        """
        Follow the files of one run.

        Purpose: the page shows the loss and the weights while they change.

        Args:
            database: Database to save in.
            run_id: the run.
            folder: folder of the run.
            has_history: whether the program records a history. If so, its
                printed epochs, which are fewer, are not needed.
        """
        self.database = database
        self.run_id = run_id
        self.has_history = has_history
        self.output = result_files.FileTail(folder / "output.log")
        self.history = result_files.FileTail(folder / "history.jsonl")
        self.log = ""
        self.has_header = False

    def update(self):
        """
        Save everything new.

        Purpose: called every POLL_SECONDS and once after the program ends.
        """
        changes = {}
        records = []
        snapshots = []

        lines = self.output.new_lines()
        if lines:
            self.log = (self.log + "\n".join(lines)
                        + "\n")[-MAX_LOG_CHARACTERS:]
            changes["log"] = self.log
        if not self.has_history:
            for line in lines:
                found = result_files.printed_epoch(line)
                if found:
                    records.append(found[0])
                    changes["epochs"] = found[1]

        for line in self.history.new_lines():
            if not line:
                continue
            record = result_files.history_record(line)
            if self.has_header:
                records.append(record)
                snapshots.append((record["epoch"], line))
            else:
                self.has_header = True
                changes.update(history=line, epochs=record["epochs"])

        if records:
            changes["epoch"] = records[-1]["epoch"]
            self.database.add_epochs(self.run_id, records, snapshots)
        if changes:
            self.database.update_run(self.run_id, **changes)


class Trainer:
    """Starts requested runs, a few at a time, and saves their results."""

    def __init__(self, database, datasets, runs_folder=RUNS_FOLDER,
                 runs_at_once=RUNS_AT_ONCE):
        """
        Start the worker threads.

        Purpose: requests return at once while the training goes on.

        Args:
            database: Database to save in.
            datasets: Datasets to look data files up in.
            runs_folder: where every run gets its folder.
            runs_at_once: how many runs may train at the same time.
        """
        self.database = database
        self.datasets = datasets
        self.runs_folder = runs_folder
        self.waiting = queue.Queue()
        self.lock = threading.Lock()
        self.processes = {}
        self.stopped = set()
        self.compiling = threading.Lock()
        for _ in range(runs_at_once):
            threading.Thread(target=self._work, daemon=True).start()

    def request(self, network, language, dataset, options):
        """
        Queue a new run.

        Purpose: the Start button.

        Args:
            network: key of catalog.NETWORKS.
            language: "c" or "py".
            dataset: name of a data set.
            options: dict of options.

        Returns:
            The id of the run.

        Raises:
            ValueError: naming what is wrong with the request.
        """
        entry = NETWORKS.get(network)
        if not entry:
            raise ValueError(f"unknown network: {network}")
        if language not in languages(entry):
            raise ValueError(f"{entry['label']} has no version in "
                             f"'{language}'")
        path = self.datasets.paths().get(dataset)
        description = path and self.datasets.describe(path)
        if not description:
            raise ValueError(f"unknown data set: {dataset}")
        if (description["kind"] == "logic") != (entry["task"] == LOGIC):
            raise ValueError(f"{entry['label']} cannot learn {path.name}")

        run_id = self.database.add_run(
            network=network, language=language, dataset=dataset,
            task=entry["task"], options=check_options(entry, options),
            status=QUEUED)
        self.waiting.put(run_id)
        return run_id

    def stop(self, run_id):
        """
        Stop a run that is waiting or going.

        Purpose: the Stop button. What was recorded so far is kept.

        Args:
            run_id: the run.
        """
        with self.lock:
            self.stopped.add(run_id)
            process = self.processes.get(run_id)
        if process:
            process.terminate()

    def stop_all(self):
        """
        Stop every program that is going.

        Purpose: leave nothing running when the server ends.
        """
        with self.lock:
            running = list(self.processes)
        for run_id in running:
            self.stop(run_id)

    def delete(self, run_id):
        """
        Delete a run and its folder.

        Purpose: the Delete button.

        Args:
            run_id: the run, which must not be waiting or going.
        """
        self.database.delete_run(run_id)
        shutil.rmtree(self.runs_folder / str(run_id), ignore_errors=True)

    def _work(self):
        """
        Train one run after another.

        Purpose: the body of a worker thread. A run that fails must not end
        the thread, whatever the reason.
        """
        while True:
            run_id = self.waiting.get()
            result = {"status": FINISHED}
            try:
                self._train(run_id)
            except RunError as error:
                result = {"status": FAILED, "error": str(error)}
            except Exception as error:  # reported to the user, see above
                result = {"status": FAILED,
                          "error": f"{type(error).__name__}: {error}"}
            with self.lock:
                if run_id in self.stopped:
                    self.stopped.discard(run_id)
                    result = {"status": STOPPED}
            self.database.update_run(run_id, finished_at=time.time(),
                                     **result)

    def _train(self, run_id):
        """
        Train one run and save its results.

        Purpose: everything between the queue and the final status.

        Args:
            run_id: the run.
        """
        with self.lock:
            if run_id in self.stopped:
                return
        run = self.database.run(run_id)
        entry = NETWORKS[run["network"]]
        data = self.datasets.paths()[run["dataset"]]
        folder = self.runs_folder / str(run_id)
        folder.mkdir(parents=True, exist_ok=True)
        self.database.update_run(run_id, status=RUNNING,
                                 started_at=time.time())

        with self.compiling:
            command = program_command(entry, run["language"])
        command += option_words(entry, run["options"], data,
                                folder / "history.jsonl")
        progress = Progress(self.database, run_id, folder, entry["history"])
        code = self._run_program(run_id, command, ROOT / entry["folder"],
                                 folder, progress)
        with self.lock:
            if run_id in self.stopped:
                return
        if code != 0:
            lines = progress.log.strip().splitlines()
            raise RunError(lines[-1] if lines
                           else f"The program ended with code {code}")
        message = save_results(self.database, run_id, entry, folder,
                               find_run_name(folder), data)
        if message:
            self.database.update_run(run_id, note=message)

    def _run_program(self, run_id, command, cwd, folder, progress):
        """
        Run a program until it ends, following its progress.

        Purpose: part of _train.

        Args:
            run_id: the run.
            command: the command line.
            cwd: folder the program is started in.
            folder: folder of the run, which receives all files.
            progress: Progress of the run.

        Returns:
            The exit code.
        """
        environment = {**os.environ, "NEURAL_RESULTS_DIR": str(folder),
                       "MPLBACKEND": "Agg"}   # plots must not open windows
        with open(folder / "output.log", "w", encoding="utf-8") as output:
            process = subprocess.Popen(
                ["nice", "-n", str(NICENESS), *command], cwd=cwd,
                stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, env=environment)
        with self.lock:
            self.processes[run_id] = process
            if run_id in self.stopped:   # stopped while it was starting
                process.terminate()
        try:
            while process.poll() is None:
                progress.update()
                with self.lock:
                    stopping = run_id in self.stopped
                if stopping:
                    self._wait_or_kill(process)
                else:
                    time.sleep(POLL_SECONDS)
            progress.update()
        finally:
            with self.lock:
                del self.processes[run_id]
            if process.poll() is None:
                process.kill()
        return process.returncode

    @staticmethod
    def _wait_or_kill(process):
        """
        Give a stopped program a moment to end, then end it.

        Purpose: a program may ignore the request to stop.

        Args:
            process: the program.
        """
        try:
            process.wait(STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def find_run_name(folder):
    """
    Find the name the program gave its result files.

    Purpose: every program saves <name>_params.txt, and a run's folder holds
    the files of that run only.

    Args:
        folder: folder of a run.

    Returns:
        The name.
    """
    ending = "_params.txt"
    found = next(iter(folder.glob(f"*{ending}")), None)
    if not found:
        raise RunError("The program saved no parameters")
    return found.name[:-len(ending)]


def save_results(database, run_id, entry, folder, name, data):
    """
    Read the result files of a run into the database.

    Purpose: shared by finished runs and imported ones.

    Args:
        database: Database to save in.
        run_id: the run.
        entry: description from catalog.NETWORKS.
        folder: folder with the result files.
        name: name the files start with.
        data: data file the run learned.

    Returns:
        A note about scores that could not be computed, or "".
    """
    if entry["task"] != LOGIC:
        ahead = database.run(run_id)["options"].get("ahead", 1)
        database.add_rows("moves", run_id, evaluation.count_called_moves(
            result_files.read_calls(folder / f"{name}_predictions.csv"),
            load_series(data), ahead))
    if entry["task"] == FORECAST:
        return save_forecasts(database, run_id, folder, name, data)

    path = folder / f"{name}_predictions.csv"
    start, note = 0, ""
    if entry["task"] == LOGIC:
        # A gate is better judged on its 100 test samples than on its 4 rows.
        on_tests = folder / f"{name}_on_{data.stem}_test_predictions.csv"
        if on_tests.exists():
            path = on_tests
        else:
            note = "Scored only on the rows it learned, not on test samples"
    else:
        first, last = result_files.index_range(path)
        start = evaluation.scored_start(last + 1)
        if first > start:
            start, note = first, NOT_RANKED

    counts = result_files.read_classes(path, start)
    accuracy, samples = result_files.accuracy(counts)
    database.add_rows("classes", run_id,
                      [(*pair, count) for pair, count in counts.items()])
    database.update_run(run_id, samples=samples,
                        accuracy=None if note == NOT_RANKED else accuracy)
    return note


def save_forecasts(database, run_id, folder, name, data):
    """
    Save and score the results of a forecasting network.

    Purpose: the forecasting part of save_results.

    Args:
        database: Database to save in.
        run_id: the run.
        folder: folder with the result files.
        name: name the files start with.
        data: data file the run learned.

    Returns:
        A note about scores that could not be computed, or "".
    """
    predictions = result_files.read_predictions(
        folder / f"{name}_predictions.csv")
    if not predictions:
        raise RunError("The predictions file is empty")
    database.add_rows("predictions", run_id, predictions)
    forecast = folder / f"{name}_forecast.csv"
    if forecast.exists():
        database.add_rows("forecasts", run_id,
                          result_files.read_forecast(forecast))
    database.update_run(run_id, test_start=predictions[0][0])

    start = evaluation.scored_start(predictions[-1][0] + 1)
    if predictions[0][0] > start:
        return NOT_RANKED
    first = evaluation.one_step_scores(predictions, start)
    if not first:
        return "Not ranked: some predictions are not finite"
    rows, moves, message = evaluation.score_in_process(
        folder / f"{name}_params.txt", data)
    database.add_rows("scores", run_id, [first, *rows])
    database.add_rows("moves", run_id, moves)
    return message


def describe_settings(folder, name):
    """
    Read the settings saved in a parameter file.

    Purpose: show with what settings an imported run was trained.

    Args:
        folder: folder with the result files.
        name: name the files start with.

    Returns:
        Dict of the entries that hold one whole number, such as window.
    """
    settings = {}
    with open(folder / f"{name}_params.txt", encoding="utf-8") as file:
        for line in file:
            words = line.split()
            if len(words) == 2 and words[1].isdigit():
                settings[words[0].replace("_", "-")] = int(words[1])
    return settings
