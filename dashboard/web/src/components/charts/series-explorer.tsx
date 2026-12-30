/* Real values, predictions and forecasts of one or more runs over time. */

import { useMemo, useState } from "react";

import {
  type LineSeries, LinePanel, type Point,
} from "@/components/charts/line-panel";
import { Choose, Nothing } from "@/components/common";
import { Skeleton } from "@/components/ui/skeleton";
import { Slider } from "@/components/ui/slider";
import { Spinner } from "@/components/ui/spinner";
import { type Loaded, type Series, useApi } from "@/lib/api";

const CLOSE_UP_POINTS = 200;
const MAX_RUNS = 6;

export interface SeriesRun { id: number; name: string; color: string }

/*
 * Load the series of up to MAX_RUNS runs.
 *
 * Purpose: hooks cannot be called in a loop of changing length, so there is
 * always one call per possible run.
 *
 * Parameters:
 *   runs  - the runs
 *   range - first and last position, or null for everything
 *
 * Returns: one entry per run.
 */
function useSeries(
  runs: SeriesRun[], range: [number, number] | null,
): Loaded<Series>[] {
  const query = range ? `?first=${range[0]}&last=${range[1]}` : "";
  const path = (i: number) =>
    runs[i] ? `/runs/${runs[i].id}/series${query}` : null;
  const keep = (i: number) => runs[i] ? String(runs[i].id) : null;
  const loaded = [
    useApi<Series>(path(0), null, keep(0)),
    useApi<Series>(path(1), null, keep(1)),
    useApi<Series>(path(2), null, keep(2)),
    useApi<Series>(path(3), null, keep(3)),
    useApi<Series>(path(4), null, keep(4)),
    useApi<Series>(path(5), null, keep(5)),
  ];
  return loaded.slice(0, Math.min(runs.length, MAX_RUNS));
}

/*
 * Join the series of several runs into the points of one chart.
 *
 * Purpose: every position has one real value but a prediction, a forecast
 * and an error per run.
 *
 * Parameters:
 *   all - the loaded series, in the order of the runs
 *
 * Returns: points sorted by position; the ids of the values of run i are
 * p<i>, f<i> and e<i>.
 */
function joinSeries(all: Series[]): Point[] {
  const points = new Map<number, Point>();
  const at = (position: number) => {
    const found = points.get(position) ?? { x: position };
    points.set(position, found);
    return found;
  };
  all.forEach((series, i) => {
    for (const row of series.predictions) {
      const point = at(row.position);
      point.actual = row.actual;
      point[`p${i}`] = row.predicted;
      point[`e${i}`] = row.predicted === null ? null
        : Math.abs(row.predicted - row.actual);
    }
    for (const row of series.forecast) at(row.position)[`f${i}`] = row.value;
  });
  return [...points.values()].sort((a, b) => a.x! - b.x!);
}

/*
 * Show predictions over time, with buttons and a slider to zoom.
 *
 * Purpose: the main chart of forecasting runs. Zooming asks the server
 * again, so a close-up shows every value.
 *
 * Parameters:
 *   runs   - runs on the same data set, at most MAX_RUNS
 *   height - height of the upper chart in pixels
 *   errors - whether to draw the errors below
 */
export function SeriesExplorer({ runs, height = 300, errors = true }: {
  runs: SeriesRun[]; height?: number; errors?: boolean;
}) {
  const [range, setRange] = useState<[number, number] | null>(null);
  /* Where the slider is while it is being dragged. */
  const [dragged, setDragged] = useState<[number, number] | null>(null);
  const loaded = useSeries(runs, range);
  const problem = loaded.find((item) => item.error)?.error;
  const series = loaded.map((item) => item.data);
  const isReady = series.every((item) => item !== undefined);
  const points = useMemo(
    () => isReady ? joinSeries(series as Series[]) : [],
    // The list is new on every call; its items change only when loaded.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [isReady, ...series, runs.length]);

  if (problem) return <Nothing text={problem} title="No predictions" />;
  if (!isReady) return <Skeleton className="w-full" style={{ height }} />;

  const all = series as Series[];
  const first = Math.min(...all.map((item) => item.first));
  const last = Math.max(...all.map((item) => item.last));
  if (points.length === 0 && !range)
    return <Nothing title="No predictions"
      text="This run saved no predictions." />;

  const hasForecast = all.some((item) => item.forecast.length > 0);
  const dataEnd = Math.max(...points.map((point) =>
    point.actual === undefined ? first : point.x!));
  const [from, to] = dragged ?? range ?? [first, last];
  const single = runs.length === 1;
  const lines: LineSeries[] = [
    { id: "actual", name: "Real value", color: "var(--chart-ink)",
      wide: true },
    ...runs.map((run, i) => ({
      id: `p${i}`, color: run.color,
      name: single ? "Predicted one step ahead" : run.name,
    })),
    ...(hasForecast ? runs.map((run, i) => ({
      id: `f${i}`, dashed: true, unlisted: !single,
      color: single ? "var(--series-2)" : run.color,
      name: single ? "Forecast" : `${run.name}: forecast`,
    })) : []),
  ];
  const presets = {
    all: null,
    start: [first, first + CLOSE_UP_POINTS] as [number, number],
    end: [Math.max(first, last - CLOSE_UP_POINTS), last] as [number, number],
  };
  const preset = (Object.keys(presets) as (keyof typeof presets)[]).find(
    (name) => String(presets[name]) === String(range)) ?? "";
  const shown = points.filter((point) => point.actual !== undefined).length;
  const inRange = Math.max(...all.map((item) => item.in_range));

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center gap-x-6 gap-y-3">
        <Choose
          label="Range"
          choices={[{ value: "all", label: "All" },
            { value: "start", label: "First 200" },
            { value: "end", label: "Last 200" }]}
          value={preset}
          onChange={(name) =>
            setRange(presets[name as keyof typeof presets])} />
        <div className="flex min-w-60 flex-1 items-center gap-3 text-xs
          tabular-nums">
          <span>{from.toLocaleString("en")}</span>
          <Slider
            getAriaLabel={(i) => i === 0 ? "First position" : "Last position"}
            max={last} min={first} value={[from, to]}
            onValueChange={(value) => setDragged(value as [number, number])}
            onValueCommitted={(value) => {
              setDragged(null);
              setRange(value as [number, number]);
            }} />
          <span>{to.toLocaleString("en")}</span>
        </div>
      </div>
      <LinePanel data={points} height={height} series={lines}
        xLabel="Position"
        marks={hasForecast && dataEnd >= from && dataEnd <= to
          ? [{ x: dataEnd, label: "end of data" }] : []} />
      {errors && (
        <div className="mt-6">
          <h4 className="mb-2 font-medium text-sm">
            Size of the error one step ahead
          </h4>
          <LinePanel data={points} height={130} table={false} xLabel="Position"
            zero series={runs.map((run, i) => ({
              id: `e${i}`, name: single ? "Error" : run.name,
              color: run.color,
            }))} />
        </div>
      )}
      <p className="mt-3 flex items-center gap-2 text-muted-foreground
        text-xs">
        {inRange > shown
          ? `${inRange.toLocaleString("en")} positions, thinned for the `
            + "chart; lows, highs and the largest errors are kept. "
            + "Zoom in to see every value."
          : `Every one of ${inRange.toLocaleString("en")} positions.`}
        {dragged && <Spinner className="size-3" />}
      </p>
    </div>
  );
}
