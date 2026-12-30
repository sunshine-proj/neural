"""
Importing earlier runs from the results folder.

Programs started in a terminal leave their parameters, predictions and
forecasts in results/. Importing copies them into the database, so they can
be compared with runs of the dashboard. The files are only read. They do not
say how the loss went, so imported runs have no training curve.
"""

import threading

from catalog import NETWORKS, ROOT
from database import FAILED, FINISHED, QUEUED
from trainer import describe_settings, save_results

RESULTS_FOLDER = ROOT / "results"
PARAMS_ENDING = "_params.txt"
# The deep network's built-in table has two outputs; it is not data/xor.csv.
BUILT_IN_TABLE = "xor_and"
# Entries of NETWORKS that share the file names of another entry.
SAME_FILES = {"mlp": "mlp_direction", "dnn": "dnn_direction"}


def split_run_name(name, datasets):
    """
    Work out what a run was from the name of its files.

    Purpose: names are <network>_<language>_<data set>, and the data set may
    be followed by a word of the user's own, as in market_data_02_best.

    Args:
        name: name of the run.
        datasets: descriptions of the data sets, by name.

    Returns:
        (network, language, dataset, note), or None if the network or the
        data set is not known.
    """
    prefixes = sorted(((entry["run_prefix"], key)
                       for key, entry in NETWORKS.items()
                       if key not in SAME_FILES.values()),
                      key=lambda pair: -len(pair[0]))
    for prefix, network in prefixes:
        for language in ("c", "py"):
            start = f"{prefix}_{language}_"
            if not name.startswith(start):
                continue
            rest = name[len(start):]
            known = [dataset for dataset in datasets
                     if rest == dataset or rest.startswith(f"{dataset}_")]
            if not known or rest == BUILT_IN_TABLE:
                return None
            dataset = max(known, key=len)
            if datasets[dataset]["kind"] == "series":
                network = SAME_FILES.get(network, network)
            return (network, language, dataset,
                    rest[len(dataset):].strip("_"))
    return None


class Importer:
    """Imports the results folder in the background."""

    def __init__(self, database, datasets, folder=RESULTS_FOLDER):
        """
        Remember where to read and write.

        Purpose: the tests use folders of their own.

        Args:
            database: Database to save in.
            datasets: Datasets to look data files up in.
            folder: folder with the result files.
        """
        self.database = database
        self.datasets = datasets
        self.folder = folder
        self.lock = threading.Lock()

    def start(self):
        """
        Import every run that is not in the database yet.

        Purpose: the Import button. Scoring takes a while, so it goes on in
        a thread and the runs show up one after another.

        Returns:
            Dict with the number of runs that will be imported and the names
            of those whose network or data set is unknown.
        """
        with self.lock:
            known = {run["imported_from"] for run in self.database.runs()}
            datasets = {item["name"]: item for item in self.datasets.all()}
            jobs, unknown = [], []
            for path in sorted(self.folder.glob(f"*{PARAMS_ENDING}")):
                name = path.name[:-len(PARAMS_ENDING)]
                saved_at = path.stat().st_mtime
                source = f"{path.name}@{int(saved_at)}"
                if source in known:
                    continue
                parts = split_run_name(name, datasets)
                if not parts:
                    unknown.append(name)
                    continue
                network, language, dataset, note = parts
                run_id = self.database.add_run(
                    network=network, language=language, dataset=dataset,
                    task=NETWORKS[network]["task"],
                    options=describe_settings(self.folder, name),
                    note=note, imported_from=source, status=QUEUED,
                    created_at=saved_at)
                jobs.append((run_id, name, network, dataset, note, saved_at))
        threading.Thread(target=self._import, args=(jobs,),
                         daemon=True).start()
        return {"imported": len(jobs), "unknown": unknown}

    def _import(self, jobs):
        """
        Read and score the runs one after another.

        Purpose: the body of the thread. A run with bad files is marked as
        failed and the others go on.

        Args:
            jobs: list of (run_id, name, network, dataset, note, saved_at).
        """
        paths = self.datasets.paths()
        for run_id, name, network, dataset, note, saved_at in jobs:
            result = {"status": FINISHED}
            try:
                message = save_results(
                    self.database, run_id, NETWORKS[network], self.folder,
                    name, paths[dataset])
                result["note"] = ". ".join(filter(None, (note, message)))
            except Exception as error:  # shown to the user with the run
                result = {"status": FAILED, "error": str(error)}
            self.database.update_run(run_id, finished_at=saved_at, **result)
