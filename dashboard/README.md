# Dashboard

A web page for training the networks of this repository, following the
training, and comparing the results. Every run is kept in a database.

## Start

From the project root, with the virtual environment of the
[main README](../README.md#requirements) (NumPy and PyTorch) and Node.js 22.18
or later:

```sh
cd dashboard/web && npm install && npm run build && cd ../..
.venv/bin/python dashboard/server/server.py
```

Then open <http://localhost:8765>. The page has to be built only once, and
again after changes. C programs are compiled when they are first used, which
needs GCC.

To see runs that were started from a terminal, press **Import results
folder** on the History page. It reads the files in `results/` and does not
change them.

| Option of `server.py` | Meaning | Default |
| --- | --- | --- |
| `--port N` | port of the page | 8765 |
| `--runs-at-once N` | how many runs may train at the same time | 2 |
| `--database FILE` | SQLite file; the files of each run are kept beside it | `dashboard/runs/dashboard.db` |

The server can be reached from this computer only, because its requests start
programs. Ending it also ends the runs that are training.

## Pages

| Page | Content |
| --- | --- |
| Overview | progress bars and loss of the current runs; for one data set the best models, shares of runs and training time, and the best forecast |
| Train | choose data set, network, program (C or Python) and options |
| History | every run, with filters; tick up to six to compare |
| A run | predictions and forecast, scores, training curves, the evolution of its weights, settings and output |
| Compare | scores, curves, predictions and settings of several runs |
| Best models | the best run of each network on a data set, 1 to 50 steps ahead |

The **Evolution** tab replays how the weights changed, like the
[viewer](../README.md#watching-a-network-learn), and also while the run is
still training. Space plays, the arrow keys step, Home and End jump.

Data sets are the CSV files in `data/` and in the project root, in the
[formats](../README.md#time-series-files) the programs read. A new file shows
up when the page is loaded again.

## How runs are ranked

- **Forecasts** are scored on the last tenth of the series, the same
  positions for every run. The measure is how many times smaller the error
  (RMSE) is than that of repeating the last value: 1× is no better.
- **Classifiers** of a series are ranked by accuracy on the same tenth, each
  only at the distance it was trained for (option *Steps ahead*).
- **Up or down** ranks forecasts and classifiers together: how often the
  value 1 to 50 steps later was higher or lower as expected, on the same tenth.
  Positions without a change are left out, so guessing is right about half the
  time. A classifier counts as expecting the more probable of rise and fall,
  and "no rise" as down.
- **Gates** are ranked by accuracy on `data/<gate>_test.csv`.
- A run that trained on part of the last tenth is not ranked.

Limits:

- Linear autoregression and the transformer record no weights, so they have
  no evolution.
- Imported runs have no training curve, because their files do not hold it.
- The CNN is not included: it needs folders of images.

## Structure

| Path | Content |
| --- | --- |
| `server/catalog.py` | the networks, their options, the data sets |
| `server/trainer.py` | runs the programs and saves their results |
| `server/evaluation.py` | the scores |
| `server/importer.py` | reads `results/` |
| `server/database.py` | the SQLite tables |
| `server/series.py`, `server/result_files.py` | chart data; the programs' files |
| `server/server.py` | HTTP |
| `web/src/pages/` | one file per page |
| `web/src/components/` | charts, `evolution/`, and shared pieces |
| `web/src/components/ui/` | [coss ui](https://coss.com/ui) components, as installed |
| `runs/`, `build/` | database and files of the runs; compiled programs (not committed) |

## Development

```sh
.venv/bin/python -m unittest discover dashboard/server/tests
cd dashboard/web
npm test                # code without drawing
npm run lint
npm run dev             # page with live reload; needs the server running
```
