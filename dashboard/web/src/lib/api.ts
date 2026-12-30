/*
 * The requests to the server and the shape of its answers.
 *
 * The types follow dashboard/server: catalog.py describes networks and data
 * sets, database.py the runs, and series.py the chart data.
 */

import { useCallback, useEffect, useRef, useState } from "react";

export type Task = "forecast" | "logic" | "direction";
export type Family =
  | "linear" | "dense" | "recurrent" | "convolutional" | "attention";
export type Status = "queued" | "running" | "finished" | "failed" | "stopped";
export type OptionValue = number | string;

export interface NumberOption {
  name: string;
  label: string;
  default: number;
  min: number;
  max: number;
  integer: boolean;
  hint: string;
}

export interface ChoiceOption {
  name: string;
  label: string;
  default: string;
  values: string[];
}

export interface Network {
  id: string;
  label: string;
  family: Family;
  task: Task;
  languages: string[];
  options: NumberOption[];
  choices: ChoiceOption[];
  history: boolean;
}

export interface Dataset {
  name: string;
  file: string;
  kind: "logic" | "series";
  count: number;
  rows?: number[][];
  preview?: number[];
}

export interface Catalog {
  networks: Network[];
  datasets: Dataset[];
}

export interface Score {
  horizon: number;
  mae: number;
  rmse: number;
  baseline_rmse: number;
  direction: number | null;
  positions: number;
}

export interface Run {
  id: number;
  network: string;
  language: string;
  dataset: string;
  task: Task;
  options: Record<string, OptionValue>;
  note: string;
  imported_from: string | null;
  status: Status;
  error: string | null;
  epoch: number | null;
  epochs: number | null;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  test_start: number | null;
  accuracy: number | null;
  samples: number | null;
  scores: Score[];
  moves: MoveCount[];
}

export interface EpochRecord {
  epoch: number;
  loss: number | null;
  validation_loss: number | null;
  accuracy: number | null;
  validation_accuracy: number | null;
}

export interface ClassCount {
  actual: string;
  predicted: string;
  count: number;
}

/* How often a run expected a move and which way it really went. */
export interface MoveCount extends ClassCount {
  horizon: number;
}

export interface RunDetail extends Run {
  log: string;
  has_history: boolean;
  curve: EpochRecord[];
  classes: ClassCount[];
}

export interface Series {
  first: number;
  last: number;
  in_range: number;
  predictions: {
    position: number;
    actual: number;
    predicted: number | null;
  }[];
  forecast: { position: number; value: number | null }[];
}

/*
 * Send a request to the server.
 *
 * Purpose: one place that turns failures into readable errors.
 *
 * Parameters:
 *   path   - address below /api, such as "/runs"
 *   method - HTTP method
 *   body   - what to send as JSON, or undefined
 *
 * Returns: the parsed answer. Throws an Error with the server's message.
 */
export async function request<T>(
  path: string, method = "GET", body?: unknown,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      ...(method === "GET" ? {} : {
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body ?? null),
      }),
    });
  } catch {
    throw new Error("The server does not answer. Is it still running?");
  }
  const answer = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(answer?.error ??
      `The server answered with status ${response.status}`);
  }
  return answer as T;
}

export interface Loaded<T> {
  data: T | undefined;
  error: string | null;
  reload: () => void;
}

/*
 * Load something from the server and keep it up to date.
 *
 * Purpose: used by every page. While a new answer is on its way the old one
 * stays, so charts do not flicker; it is dropped only when the path changes
 * to that of another thing (see keepAs).
 *
 * Parameters:
 *   path   - address below /api, or null to load nothing
 *   everyMs - time between updates, or null to load once
 *   keepAs - names the thing loaded; data stays while it is the same
 *
 * Returns: the data (undefined until it has arrived), the last error, and a
 * function that loads again at once.
 */
export function useApi<T>(
  path: string | null, everyMs: number | null = null,
  keepAs: string | null = path,
): Loaded<T> {
  const [state, setState] = useState<{
    key: string | null; data?: T; error: string | null;
  }>({ key: null, error: null });
  const [round, setRound] = useState(0);
  const latest = useRef(0);

  useEffect(() => {
    if (path === null) return;
    let timer: number | undefined;
    const mine = ++latest.current;

    const load = async () => {
      try {
        const data = await request<T>(path);
        if (latest.current !== mine) return;
        setState({ key: keepAs, data, error: null });
      } catch (error) {
        if (latest.current !== mine) return;
        setState((old) => ({
          ...(old.key === keepAs ? old : { key: keepAs }),
          error: (error as Error).message,
        }));
      }
      if (everyMs !== null) timer = window.setTimeout(load, everyMs);
    };
    load();
    return () => {
      latest.current++;
      window.clearTimeout(timer);
    };
  }, [path, everyMs, keepAs, round]);

  const reload = useCallback(() => setRound((n) => n + 1), []);
  const current = path !== null && state.key === keepAs;
  return {
    data: current ? state.data : undefined,
    error: current ? state.error : null,
    reload,
  };
}

/*
 * Tell whether a run has not ended yet.
 *
 * Purpose: such runs are asked for again and again.
 *
 * Parameters:
 *   run - the run
 *
 * Returns: true while it is waiting or training.
 */
export function isActive(run: Pick<Run, "status">): boolean {
  return run.status === "queued" || run.status === "running";
}

/*
 * Tell whether a run is waiting or training here.
 *
 * Purpose: unlike isActive this leaves out runs that are being imported.
 *
 * Parameters:
 *   run - the run
 *
 * Returns: true if its progress is worth showing.
 */
export function isTraining(
  run: Pick<Run, "status" | "imported_from">,
): boolean {
  return isActive(run) && run.imported_from === null;
}
