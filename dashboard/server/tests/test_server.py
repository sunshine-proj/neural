"""
Tests of the dashboard server.

They use a small series and folders of their own, so they never touch the
real database or results. Run from the project root:
    python -m unittest discover dashboard/server/tests
"""

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from math import sin
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import catalog  # noqa: E402
import evaluation  # noqa: E402
import result_files  # noqa: E402
import series  # noqa: E402
import trainer as trainer_module  # noqa: E402
from database import Database  # noqa: E402
from importer import Importer, split_run_name  # noqa: E402
from server import Api, make_handler  # noqa: E402

VALUES = 1200
WAIT_SECONDS = 60


class PureTests(unittest.TestCase):
    """Tests that need no files or programs."""

    def test_options_get_defaults_and_limits(self):
        """Purpose: nothing unchecked may reach a command line."""
        entry = catalog.NETWORKS["gru"]
        self.assertEqual(catalog.check_options(entry, {})["epochs"], 30)
        for bad in ({"epochs": 0}, {"epochs": 1.5}, {"epochs": "5"},
                    {"epochs": True}, {"epochs": float("nan")},
                    {"load": "x"}, []):
            with self.assertRaises(ValueError):
                catalog.check_options(entry, bad)

    def test_run_names(self):
        """Purpose: result files must be matched to the right data set."""
        datasets = {"or": {"kind": "logic"}, "xor": {"kind": "logic"},
                    "ts": {"kind": "series"}, "ts_2": {"kind": "series"}}
        cases = {
            "mlp_c_or": ("mlp", "c", "or", ""),
            "mlp_c_ts": ("mlp_direction", "c", "ts", ""),
            "mlp_optimized_py_ts_2": ("mlp_optimized", "py", "ts_2", ""),
            "transformer_py_ts_best": ("transformer", "py", "ts", "best"),
            "dnn_value_c_ts": ("dnn_value", "c", "ts", ""),
            "dnn_c_xor_and": None, "lstm_c_other": None, "what": None,
        }
        for name, expected in cases.items():
            self.assertEqual(split_run_name(name, datasets), expected, name)

    def test_one_step_scores(self):
        """Purpose: the ranking rests on these numbers."""
        rows = [(8, 0.0, 9.0, 0.0), (9, 1.0, 3.0, 2.0), (10, 3.0, 2.0, 4.0)]
        horizon, mae, rmse, baseline, direction, count = (
            evaluation.one_step_scores(rows, 9))
        self.assertEqual((horizon, count, direction), (1, 2, 0.5))
        self.assertAlmostEqual(mae, 1.5)
        self.assertAlmostEqual(rmse, 2.5 ** 0.5)
        self.assertAlmostEqual(baseline, 2.5 ** 0.5)
        self.assertIsNone(evaluation.one_step_scores(rows, 7))
        self.assertIsNone(
            evaluation.one_step_scores([(9, 0.0, 1.0, None)], 9))

    def test_count_moves(self):
        """Purpose: flat steps do not count, a missing call spoils all."""
        # The last tenth begins at position 18.
        values = np.array([0.0] * 16 + [1.0, 2.0, 2.0, 3.0, 1.0])
        calls = {17: 1.0, 18: 1.0, 19: -0.5, 20: -0.5}
        self.assertEqual(evaluation.count_called_moves(calls, values, 1),
                         [(1, "down", "down", 1), (1, "up", "down", 1)])
        self.assertEqual(evaluation.count_called_moves(calls, values, 2),
                         [(2, "down", "down", 1), (2, "up", "down", 1)])
        del calls[20]
        self.assertEqual(evaluation.count_called_moves(calls, values, 1), [])

    def test_thinning_keeps_extremes(self):
        """Purpose: a spike or a large error must stay visible."""
        rows = [(i, 0.0, 0.0, 0.0) for i in range(1000)]
        rows[500] = (500, 0.0, 9.0, 9.0)
        rows[700] = (700, 0.0, 0.0, -5.0)
        thin = series.thin_predictions(rows, 60)
        self.assertLessEqual(len(thin), 60)
        self.assertIn(rows[500], thin)
        self.assertIn(rows[700], thin)
        self.assertEqual(thin, sorted(thin))

    def test_tail_keeps_partial_lines(self):
        """Purpose: a line may be read while it is being written."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log"
            tail = result_files.FileTail(path)
            self.assertEqual(tail.new_lines(), [])
            path.write_text("one\ntw")
            self.assertEqual(tail.new_lines(), ["one"])
            with open(path, "a", encoding="utf-8") as file:
                file.write("o\n")
            self.assertEqual(tail.new_lines(), ["two"])

    def test_printed_epoch(self):
        """Purpose: the only source of the transformer's curve."""
        record, epochs = result_files.printed_epoch(
            "Epoch   5/30 | train MSE: 0.5 | test MSE: nan")
        self.assertEqual(epochs, 30)
        self.assertEqual(record, {"epoch": 5, "loss": 0.5,
                                  "validation_loss": None})
        self.assertIsNone(result_files.printed_epoch("Saved x"))


class ServerTests(unittest.TestCase):
    """Tests that train small networks through real HTTP requests."""

    @classmethod
    def setUpClass(cls):
        """Purpose: start one server for all tests of this class."""
        cls.temporary = tempfile.TemporaryDirectory()
        folder = Path(cls.temporary.name)
        cls.folder = folder
        (folder / "data").mkdir()
        (folder / "results").mkdir()
        wave = "".join(f"{i},{sin(i / 9) + sin(i / 5):.6f}\n"
                       for i in range(VALUES))
        (folder / "data" / "wave.csv").write_text("t,value\n" + wave)
        (folder / "data" / "or.csv").write_text(
            "x1,x2,target\n0,0,0\n0,1,1\n1,0,1\n1,1,1\n")

        cls.database = Database(folder / "runs" / "test.db")
        datasets = catalog.Datasets([folder / "data"])
        cls.trainer = trainer_module.Trainer(cls.database, datasets,
                                             folder / "runs")
        api = Api(cls.database, datasets, cls.trainer,
                  Importer(cls.database, datasets, folder / "results"))
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), None)
        cls.port = cls.server.server_address[1]
        cls.server.RequestHandlerClass = make_handler(
            api, folder / "page", cls.port)
        threading.Thread(target=cls.server.serve_forever,
                         daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        """Purpose: leave nothing running and no files behind."""
        cls.trainer.stop_all()
        cls.server.shutdown()
        cls.server.server_close()
        cls.temporary.cleanup()

    def call(self, path, method="GET", body=None, headers=None):
        """
        Send a request.

        Purpose: shared by the tests.

        Args:
            path: path of the request.
            method: HTTP method.
            body: what to send as JSON.
            headers: headers to use instead of the usual ones.

        Returns:
            (status, answer).
        """
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", method=method,
            data=None if method == "GET" else json.dumps(body).encode(),
            headers=headers or {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    def start(self, network, dataset, language="c", **options):
        """
        Start a run that must be accepted.

        Purpose: shared by the tests.

        Args:
            network: key of the network.
            dataset: name of the data set.
            language: "c" or "py".
            **options: options, with _ instead of -.

        Returns:
            The id of the run.
        """
        status, answer = self.call("/api/runs", "POST", {
            "network": network, "language": language, "dataset": dataset,
            "options": {name.replace("_", "-"): value
                        for name, value in options.items()}})
        self.assertEqual(status, 200, answer)
        return answer["id"]

    def wait(self, run_id, *statuses):
        """
        Wait until a run has one of some states.

        Purpose: training goes on in the background.

        Args:
            run_id: the run.
            *statuses: the states to wait for.

        Returns:
            The run.
        """
        end = time.time() + WAIT_SECONDS
        while time.time() < end:
            run = self.call(f"/api/runs/{run_id}")[1]
            if run["status"] in statuses:
                return run
            time.sleep(0.1)
        self.fail(f"run {run_id} is still {run['status']}")

    def test_forecasting_run(self):
        """Purpose: training, scores, series and history end to end."""
        run_id = self.start("mlp_optimized", "wave", epochs=3, forecast=20)
        run = self.wait(run_id, "finished", "failed")
        self.assertEqual(run["status"], "finished", run["error"])
        self.assertEqual([point["epoch"] for point in run["curve"]],
                         [0, 1, 2, 3])
        self.assertEqual([score["horizon"] for score in run["scores"]],
                         [1, 5, 10, 20, 50])
        data = self.call(f"/api/runs/{run_id}/series")[1]
        self.assertEqual(data["predictions"][0]["position"], 1080)
        self.assertEqual(data["forecast"][0]["position"], VALUES)
        self.assertEqual(len(data["forecast"]), 20)
        part = self.call(f"/api/runs/{run_id}/series?first=1100&last=1109")
        self.assertEqual(part[1]["in_range"], 10)
        history = self.call(f"/api/runs/{run_id}/history")[1]
        self.assertEqual(len(history["snapshots"]), 4)

    def test_moves_of_all_kinds(self):
        """Purpose: forecasts and classifiers are scored on the same moves."""
        forecasts = [self.start("linear_ar_optimized", "wave"),
                     self.start("gru", "wave", epochs=1)]
        classifiers = [self.start(network, "wave", language, epochs=1,
                                  ahead=10)
                       for network in ("mlp_direction", "dnn_direction")
                       for language in ("c", "py")]
        totals = set()
        for run_id in forecasts + classifiers:
            run = self.wait(run_id, "finished", "failed")
            self.assertEqual(run["status"], "finished", run["error"])
            totals.add(tuple(
                sum(item["count"] for item in run["moves"]
                    if item["horizon"] == 10 and item["actual"] == actual)
                for actual in ("up", "down")))
        self.assertEqual(len(totals), 1, totals)
        self.assertGreater(min(totals.pop()), 0)

    def test_late_split_is_not_ranked(self):
        """Purpose: a run that saw the scored values must not compete."""
        forecast = self.start("linear_ar_optimized", "wave",
                              train_ratio=0.95)
        classes = self.start("mlp_direction", "wave", epochs=1,
                             train_ratio=0.95)
        for run_id in (forecast, classes):
            run = self.wait(run_id, "finished", "failed")
            self.assertEqual(run["status"], "finished", run["error"])
            self.assertIn("Not ranked", run["note"])
            self.assertEqual((run["scores"], run["accuracy"]), ([], None))

    def test_logic_run_and_delete(self):
        """Purpose: classifiers, and that deleting removes everything."""
        run_id = self.start("perceptron", "or")
        run = self.wait(run_id, "finished", "failed")
        self.assertEqual((run["accuracy"], run["samples"]), (1.0, 4))
        self.assertEqual(self.call(f"/api/runs/{run_id}", "DELETE")[0], 200)
        self.assertEqual(self.call(f"/api/runs/{run_id}")[0], 404)
        self.assertFalse((self.folder / "runs" / str(run_id)).exists())
        self.assertIsNone(self.database.history(run_id))

    def test_stop(self):
        """Purpose: a stopped run ends soon and keeps what it recorded."""
        run_id = self.start("tcn_optimized", "wave", "py", epochs=10000)
        self.wait(run_id, "running")
        self.assertEqual(self.call(f"/api/runs/{run_id}", "DELETE")[0], 409)
        self.assertEqual(
            self.call(f"/api/runs/{run_id}/stop", "POST")[0], 200)
        self.wait(run_id, "stopped")
        self.assertNotIn(run_id, self.trainer.processes)

    def test_failed_program_is_reported(self):
        """Purpose: the user must learn why a run failed."""
        run_id = self.start("transformer", "wave", epochs=1, patch=7)
        run = self.wait(run_id, "failed", "finished")
        self.assertEqual(run["status"], "failed")
        self.assertIn("patch", (run["error"] + run["log"]).lower())

    def test_import(self):
        """Purpose: files are read once and left as they are."""
        results = self.folder / "results"
        (results / "perceptron_c_or_params.txt").write_text(
            "network perceptron\nweights 1 1\n")
        (results / "perceptron_c_or_predictions.csv").write_text(
            "x1,x2,real_class,predicted_class,output\n0,0,0,1,1\n"
            "0,1,1,1,1\n")
        (results / "perceptron_c_other_params.txt").write_text("")
        answer = self.call("/api/import", "POST")[1]
        self.assertEqual(answer, {"imported": 1,
                                  "unknown": ["perceptron_c_other"]})
        run_id = next(run["id"] for run in self.call("/api/runs")[1]
                      if run["imported_from"])
        self.assertEqual(self.wait(run_id, "finished")["accuracy"], 0.5)
        self.assertEqual(
            self.call("/api/import", "POST")[1]["imported"], 0)

    def test_bad_requests(self):
        """Purpose: wrong and foreign requests are refused."""
        good = {"network": "gru", "language": "c", "dataset": "wave"}
        for change in ({"network": "x"}, {"language": "java"},
                       {"dataset": "../wave"}, {"dataset": "or"},
                       {"options": {"epochs": -1}}, {"network": None}):
            status, answer = self.call("/api/runs", "POST",
                                       {**good, **change})
            self.assertEqual(status, 400, change)
            self.assertIn("error", answer)
        self.assertEqual(self.call("/api/runs", "POST", good, {
            "Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.call("/api/runs", headers={
            "Host": "evil.example"})[0], 403)
        self.assertEqual(self.call("/../server.py")[0], 404)
        self.assertEqual(self.call("/api/nothing")[0], 404)


if __name__ == "__main__":
    unittest.main()
