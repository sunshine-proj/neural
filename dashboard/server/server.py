"""
The server of the dashboard.

It answers the requests of the web page under /api and serves the built page
itself. It listens on this computer only, because its requests start
programs. Start it from the project root:
    python dashboard/server/server.py
"""

import argparse
import json
import mimetypes
import re
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import catalog
import series
from database import QUEUED, RUNNING, Database
from importer import Importer
from trainer import DASHBOARD, RUNS_AT_ONCE, Trainer

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_DATABASE = DASHBOARD / "runs" / "dashboard.db"
PAGE_FOLDER = DASHBOARD / "web" / "dist"
MAX_REQUEST_BYTES = 100_000
MAX_CHART_POINTS = 5000


class RequestError(Exception):
    """A request that cannot be answered."""

    def __init__(self, status, message):
        """
        Describe the problem.

        Purpose: carry the HTTP status along with the message.

        Args:
            status: HTTP status code.
            message: text for the user.
        """
        super().__init__(message)
        self.status = status


class Api:
    """The answers to the requests of the page, without any HTTP."""

    def __init__(self, database, datasets, trainer, importer):
        """
        Connect the parts of the server.

        Purpose: made once in main, and by the tests.

        Args:
            database: Database with the runs.
            datasets: Datasets that can be learned.
            trainer: Trainer that starts runs.
            importer: Importer of the results folder.
        """
        self.database = database
        self.datasets = datasets
        self.trainer = trainer
        self.importer = importer
        # Method and path pattern of every request, and what answers it.
        self.routes = [
            ("GET", r"/api/catalog", self.catalog),
            ("GET", r"/api/runs", self.runs),
            ("POST", r"/api/runs", self.start),
            ("POST", r"/api/import", self.import_results),
            ("GET", r"/api/runs/(\d+)", self.run),
            ("DELETE", r"/api/runs/(\d+)", self.delete),
            ("POST", r"/api/runs/(\d+)/stop", self.stop),
            ("GET", r"/api/runs/(\d+)/series", self.series),
            ("GET", r"/api/runs/(\d+)/history", self.history),
        ]

    def answer(self, method, path, query, body):
        """
        Answer one request.

        Purpose: find the method for a path.

        Args:
            method: HTTP method.
            path: path of the request.
            query: dict from name to value.
            body: parsed JSON of the request, or None.

        Returns:
            The answer, ready for JSON.
        """
        for route_method, pattern, handler in self.routes:
            match = re.fullmatch(pattern, path)
            if match and route_method == method:
                numbers = [int(group) for group in match.groups()]
                return handler(*numbers, query=query, body=body)
        raise RequestError(404, "No such address")

    def existing(self, run_id):
        """
        Read a run that must exist.

        Purpose: one message for every request about a missing run.

        Args:
            run_id: the run.

        Returns:
            The run, see Database.run.
        """
        run = self.database.run(run_id)
        if not run:
            raise RequestError(404, f"There is no run {run_id}")
        return run

    def catalog(self, **_):
        """
        List networks and data sets.

        Purpose: the training form and all labels of the page.

        Returns:
            Dict with networks and datasets.
        """
        return {"networks": catalog.public_networks(),
                "datasets": self.datasets.all()}

    def runs(self, **_):
        """
        List all runs.

        Purpose: overview, history and ranking.

        Returns:
            List of runs.
        """
        return self.database.runs()

    def run(self, run_id, **_):
        """
        Describe one run.

        Purpose: the page of a run.

        Args:
            run_id: the run.

        Returns:
            The run.
        """
        return self.existing(run_id)

    def start(self, body, **_):
        """
        Start a run.

        Purpose: the training form.

        Args:
            body: dict with network, language, dataset and options.

        Returns:
            Dict with the id of the new run.
        """
        if not isinstance(body, dict):
            raise RequestError(400, "The request must be a JSON object")
        wanted = [body.get(name) for name in ("network", "language",
                                              "dataset")]
        if not all(isinstance(value, str) for value in wanted):
            raise RequestError(400, "network, language and dataset are "
                                    "needed")
        try:
            return {"id": self.trainer.request(*wanted,
                                               body.get("options", {}))}
        except ValueError as error:
            raise RequestError(400, str(error))

    def stop(self, run_id, **_):
        """
        Stop a run.

        Purpose: the Stop button.

        Args:
            run_id: the run.

        Returns:
            Empty dict.
        """
        run = self.existing(run_id)
        if run["status"] not in (QUEUED, RUNNING) or run["imported_from"]:
            raise RequestError(409, "This run is not training")
        self.trainer.stop(run_id)
        return {}

    def delete(self, run_id, **_):
        """
        Delete a run.

        Purpose: the Delete button.

        Args:
            run_id: the run.

        Returns:
            Empty dict.
        """
        if self.existing(run_id)["status"] in (QUEUED, RUNNING):
            raise RequestError(409, "Stop the run before deleting it")
        self.trainer.delete(run_id)
        return {}

    def import_results(self, **_):
        """
        Import runs from the results folder.

        Purpose: the Import button.

        Returns:
            See Importer.start.
        """
        return self.importer.start()

    def series(self, run_id, query, **_):
        """
        Send predictions and forecast of a run for a chart.

        Purpose: time-series charts, whole or zoomed in.

        Args:
            run_id: the run.
            query: may hold first, last and points.

        Returns:
            See series.chart_series.
        """
        self.existing(run_id)
        try:
            first, last, points = (
                int(query[name]) if name in query else None
                for name in ("first", "last", "points"))
        except ValueError:
            raise RequestError(400, "first, last and points must be whole "
                                    "numbers")
        points = min(points or series.DEFAULT_POINTS, MAX_CHART_POINTS)
        return series.chart_series(*self.database.predictions(run_id),
                                   first, last, max(1, points))

    def history(self, run_id, **_):
        """
        Send the recorded training of a run.

        Purpose: the replay of the changing weights.

        Args:
            run_id: the run.

        Returns:
            Dict with header and snapshots.
        """
        found = self.database.history(run_id)
        if not found:
            raise RequestError(404, "This run recorded no history")
        header, records = found
        return {"header": json.loads(header),
                "snapshots": [json.loads(record) for record in records]}


def make_handler(api, page_folder, port):
    """
    Build the class that handles HTTP connections.

    Purpose: http.server creates its handlers itself, so what they need has
    to be part of the class.

    Args:
        api: Api that answers requests under /api.
        page_folder: folder of the built page.
        port: port of the server.

    Returns:
        The class.
    """
    # Another web site may point its own name at this computer; its requests
    # then carry that name and are refused.
    own_names = {f"{name}:{port}" for name in ("localhost", HOST)}

    class Handler(BaseHTTPRequestHandler):
        """Handles one connection."""

        protocol_version = "HTTP/1.1"

        def do_GET(self):
            """Answer a GET request. Purpose: called by http.server."""
            self.handle_request()

        def do_POST(self):
            """Answer a POST request. Purpose: called by http.server."""
            self.handle_request()

        def do_DELETE(self):
            """Answer a DELETE request. Purpose: called by http.server."""
            self.handle_request()

        def handle_request(self):
            """
            Answer any request.

            Purpose: turn every problem into a message the page can show.
            """
            address = urlsplit(self.path)
            try:
                if self.headers.get("Host") not in own_names:
                    raise RequestError(403, "Open the dashboard as "
                                            f"http://localhost:{port}")
                if not address.path.startswith("/api/"):
                    self.send_page(address.path)
                    return
                query = {name: values[0] for name, values
                         in parse_qs(address.query).items()}
                answer = api.answer(self.command, address.path, query,
                                    self.read_body())
                self.send_json(200, answer)
            except RequestError as error:
                self.send_json(error.status, {"error": str(error)})
            except BrokenPipeError:
                pass   # the browser left before the answer was sent
            except Exception as error:   # keep serving other requests
                self.log_error("%s: %s", type(error).__name__, error)
                self.send_json(500, {"error": "The server failed: "
                                              f"{error}"})

        def read_body(self):
            """
            Read the JSON of a request that changes something.

            Purpose: insisting on a JSON content type also keeps other web
            sites from sending such requests, because browsers ask first
            before they send that type to another site.

            Returns:
                The parsed JSON, or None for a GET request.
            """
            if self.command == "GET":
                return None
            if self.headers.get_content_type() != "application/json":
                self.close_connection = True
                raise RequestError(415, "Send JSON")
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 <= length <= MAX_REQUEST_BYTES:
                    self.close_connection = True
                    raise RequestError(413, "The request is too long")
                return json.loads(self.rfile.read(length) or b"null")
            except ValueError:
                raise RequestError(400, "The request is not valid JSON")

        def send_page(self, path):
            """
            Send a file of the built page.

            Purpose: one server is enough for normal use.

            Args:
                path: path of the request.
            """
            name = path.lstrip("/") or "index.html"
            file = (page_folder / name).resolve()
            if self.command != "GET":
                self.close_connection = True
                raise RequestError(405, "Only GET is possible here")
            if not file.is_relative_to(page_folder.resolve()) \
                    or not file.is_file():
                hint = ("" if (page_folder / "index.html").exists() else
                        " Build it first: npm install && npm run build in "
                        "dashboard/web")
                raise RequestError(404, f"There is no page {path}.{hint}")
            kind = mimetypes.guess_type(file.name)[0]
            self.send_bytes(200, kind or "application/octet-stream",
                            file.read_bytes())

        def send_json(self, status, answer):
            """
            Send an answer as JSON.

            Purpose: shared by answers and error messages.

            Args:
                status: HTTP status code.
                answer: what to send.
            """
            text = json.dumps(answer, allow_nan=False,
                              separators=(",", ":"))
            self.send_bytes(status, "application/json", text.encode())

        def send_bytes(self, status, kind, content):
            """
            Send a complete answer.

            Purpose: shared by files and JSON.

            Args:
                status: HTTP status code.
                kind: content type.
                content: the bytes.
            """
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)

        def log_request(self, code="-", size="-"):
            """
            Print only requests that failed.

            Purpose: the page asks for news every second.

            Args:
                code: HTTP status of the answer.
                size: size of the answer, not used.
            """
            if int(code) >= 400:
                super().log_request(code, size)

    return Handler


def main():
    """
    Read the options and serve until interrupted.

    Purpose: the program.
    """
    parser = argparse.ArgumentParser(
        description="Dashboard for training and comparing the networks.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE,
                        help="SQLite file with the runs; the files of each "
                             "run are kept in the same folder")
    parser.add_argument("--runs-at-once", type=int, default=RUNS_AT_ONCE,
                        help="how many runs may train at the same time")
    args = parser.parse_args()
    if args.runs_at_once < 1:
        parser.error("--runs-at-once must be at least 1")

    # Take the port first: a second server must not touch the runs of one
    # that is still going.
    try:
        server = ThreadingHTTPServer((HOST, args.port), None)
    except OSError as error:
        sys.exit(f"port {args.port}: {error}")
    database = Database(args.database)
    datasets = catalog.Datasets()
    trainer = Trainer(database, datasets, args.database.resolve().parent,
                      args.runs_at_once)
    api = Api(database, datasets, trainer, Importer(database, datasets))
    server.RequestHandlerClass = make_handler(api, PAGE_FOLDER, args.port)
    print(f"Dashboard: http://localhost:{args.port}")
    # Being asked to end must also stop the programs that are training.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping")
    finally:
        trainer.stop_all()
        server.server_close()


if __name__ == "__main__":
    main()
