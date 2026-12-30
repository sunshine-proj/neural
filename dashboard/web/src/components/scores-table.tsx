/* The scores of runs side by side. */

import { Link } from "react-router-dom";

import { Swatch } from "@/components/charts/parts";
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import type { Run } from "@/lib/api";
import { formatDuration, formatNumber, formatPercent, formatRatio }
  from "@/lib/format";
import { duration, type Measure, merit, rightMoves, runLabel } from "@/lib/runs";
import { useStore } from "@/lib/store";

export interface ScoredRun { run: Run; color: string }

/*
 * List runs with all their scores.
 *
 * Purpose: the exact numbers behind the bars of the ranking and of a
 * comparison.
 *
 * Parameters:
 *   items   - the runs with their colours, in the order to show
 *   task    - the task of the runs, or "moves" for up or down
 *   horizon - steps ahead, for forecasts
 */
export function ScoresTable({ items, task, horizon }: {
  items: ScoredRun[]; task: Measure; horizon: number;
}) {
  const { catalog } = useStore();
  const titles = task === "moves"
    ? ["Right direction", "Rises found", "Falls found"]
    : task === "forecast"
    ? ["Better than repeating", "RMSE", "MAE", "Right direction"]
    : ["Accuracy", "Samples"];
  const cells = (run: Run) => {
    const value = merit(run, horizon, task);
    if (task === "moves")
      return [value, rightMoves(run, horizon, "up"),
        rightMoves(run, horizon, "down")]
        .map(formatPercent);
    if (task !== "forecast")
      return [formatPercent(value), run.samples ?? "—"];
    const score = run.scores.find((item) => item.horizon === horizon);
    return [value === null ? "—" : formatRatio(value),
      formatNumber(score?.rmse), formatNumber(score?.mae),
      formatPercent(score?.direction)];
  };
  return (
    <Table>
      <TableHeader>
        <TableRow>
          {["Run", ...titles, "Epochs", "Training time"].map((title) => (
            <TableHead key={title}>{title}</TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {items.map(({ run, color }) => (
          <TableRow key={run.id}>
            <TableCell>
              <Link className="flex items-center gap-2 font-medium
                hover:underline" to={`/runs/${run.id}`}>
                <Swatch color={color} shape="box" />
                {runLabel(catalog, run)}
              </Link>
            </TableCell>
            {[...cells(run), run.epoch?.toLocaleString("en") ?? "—",
              formatDuration(duration(run))].map((cell, i) => (
              <TableCell className="tabular-nums" key={i}>{cell}</TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
