/* Questions about runs that several pages ask. */

import type { Catalog, Family, Run, Score, Task } from "@/lib/api";

/* What runs are ranked by: the score of their task, or how often the
 * value moved the way they expected, which all networks of a series have. */
export type Measure = Task | "moves";

export const HORIZONS = [1, 5, 10, 20, 50];
/* An error of exactly zero would make the ratio infinite. */
const SMALLEST_ERROR = 1e-12;

/* Kinds of network in the fixed order of their colours. */
export const FAMILIES: { id: Family; label: string; color: string }[] = [
  { id: "linear", label: "Linear", color: "var(--series-1)" },
  { id: "dense", label: "Dense", color: "var(--series-2)" },
  { id: "recurrent", label: "Recurrent", color: "var(--series-3)" },
  { id: "convolutional", label: "Convolutional", color: "var(--series-4)" },
  { id: "attention", label: "Attention", color: "var(--series-5)" },
];

export const LANGUAGE_LABELS: Record<string, string> = {
  c: "C", py: "Python",
};

/*
 * Find the name of a run's network.
 *
 * Purpose: runs hold only the key of the network.
 *
 * Parameters:
 *   catalog - networks and data sets
 *   run     - the run
 *
 * Returns: the name, or the key if the network is no longer known.
 */
export function networkLabel(
  catalog: Catalog, run: Pick<Run, "network">,
): string {
  return catalog.networks.find((n) => n.id === run.network)?.label
    ?? run.network;
}

/*
 * Name a run so that it can be told from others.
 *
 * Purpose: legends and titles.
 *
 * Parameters:
 *   catalog - networks and data sets
 *   run     - the run
 *
 * Returns: text such as "#12 LSTM (C)".
 */
export function runLabel(catalog: Catalog, run: Run): string {
  const language = LANGUAGE_LABELS[run.language] ?? run.language;
  return `#${run.id} ${networkLabel(catalog, run)} (${language})`;
}

/*
 * Find the kind of a run's network.
 *
 * Purpose: the kind decides the colour.
 *
 * Parameters:
 *   catalog - networks and data sets
 *   run     - the run
 *
 * Returns: entry of FAMILIES.
 */
export function familyOf(catalog: Catalog, run: Pick<Run, "network">) {
  const family = catalog.networks.find((n) => n.id === run.network)?.family;
  return FAMILIES.find((item) => item.id === family) ?? FAMILIES[0];
}

/*
 * Work out how long a run trained.
 *
 * Purpose: imported runs do not know it.
 *
 * Parameters:
 *   run - the run
 *
 * Returns: seconds, or null.
 */
export function duration(run: Run): number | null {
  if (run.started_at === null) return null;
  return (run.finished_at ?? Date.now() / 1000) - run.started_at;
}

/*
 * Compare an error with that of repeating the last value.
 *
 * Purpose: the measure runs are ranked by. Unlike the error itself it means
 * the same on every data set: 1 is no better than doing nothing.
 *
 * Parameters:
 *   score - score of a run
 *
 * Returns: how many times smaller the run's error is.
 */
export function improvement(score: Score): number {
  return Math.max(score.baseline_rmse, SMALLEST_ERROR)
    / Math.max(score.rmse, SMALLEST_ERROR);
}

/*
 * Find the distance a run is judged at on its own.
 *
 * Purpose: a classifier may have learned a value further away.
 *
 * Parameters:
 *   run - the run
 *
 * Returns: steps ahead; 1 for all but such classifiers.
 */
export function mainHorizon(run: Run): number {
  return run.task === "direction" ? Number(run.options.ahead ?? 1) : 1;
}

/*
 * Work out how often a run expected the right move.
 *
 * Purpose: compares networks that predict values with classifiers.
 *
 * Parameters:
 *   run     - the run
 *   horizon - steps ahead
 *   actual  - count only real moves this way, "up" or "down"; both if left out
 *
 * Returns: the share that was right, or null if there are no moves.
 */
export function rightMoves(
  run: Run, horizon: number, actual?: string,
): number | null {
  const counted = run.moves.filter((item) =>
    item.horizon === horizon
    && (actual === undefined || item.actual === actual));
  const sum = (items: typeof counted) =>
    items.reduce((total, item) => total + item.count, 0);
  const all = sum(counted);
  return all === 0 ? null
    : sum(counted.filter((item) => item.actual === item.predicted)) / all;
}

/*
 * Judge a run by one number, larger is better.
 *
 * Purpose: ranking.
 *
 * Parameters:
 *   run     - the run
 *   horizon - steps ahead, for runs that learned a series
 *   measure - what to judge by
 *
 * Returns: improvement, accuracy or share of right moves, or null if the run
 * has no such score.
 */
export function merit(
  run: Run, horizon: number, measure: Measure = run.task,
): number | null {
  if (run.status !== "finished") return null;
  if (measure === "moves") return rightMoves(run, horizon);
  /* A classifier knows only the distance it was trained for. */
  if (run.task === "direction" && mainHorizon(run) !== horizon) return null;
  if (run.task !== "forecast") return run.accuracy;
  const score = run.scores.find((item) => item.horizon === horizon);
  return score ? improvement(score) : null;
}

/*
 * Sort runs from best to worst.
 *
 * Purpose: the ranking page and the overview.
 *
 * Parameters:
 *   runs    - runs on one data set, with one task unless ranked by moves
 *   horizon - steps ahead, for forecasting runs
 *   measure - what to rank by; the task of the runs if left out
 *
 * Returns: the runs that have a score, best first.
 */
export function rank(
  runs: Run[], horizon: number, measure?: Measure,
): Run[] {
  /* An accuracy on the 4 rows of a gate says less than one on its test
   * samples, so it does not compete with those. */
  const samples = Math.max(...runs.map((run) =>
    run.task === "logic" ? run.samples ?? 0 : 0), 0);
  return runs
    .filter((run) => merit(run, horizon, measure) !== null
      && (run.task !== "logic" || run.samples === samples))
    .sort((a, b) => merit(b, horizon, measure)!
      - merit(a, horizon, measure)!);
}

/*
 * Keep the best run of every network.
 *
 * Purpose: a chart of the best models, not of many runs of one model.
 *
 * Parameters:
 *   ranked - runs, best first
 *
 * Returns: at most one run per network, best first.
 */
export function bestPerNetwork(ranked: Run[]): Run[] {
  const seen = new Set<string>();
  return ranked.filter((run) => {
    if (seen.has(run.network)) return false;
    seen.add(run.network);
    return true;
  });
}
