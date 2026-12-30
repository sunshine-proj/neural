/* The chart of the best run of each network on a data set. */

import { useNavigate } from "react-router-dom";

import { BarPanel } from "@/components/charts/bar-panel";
import { Legend } from "@/components/charts/parts";
import { Nothing } from "@/components/common";
import type { Run } from "@/lib/api";
import { formatNumber, formatPercent } from "@/lib/format";
import {
  bestPerNetwork, FAMILIES, familyOf, LANGUAGE_LABELS, type Measure, merit,
  networkLabel, rank, rightMoves,
} from "@/lib/runs";
import { useStore } from "@/lib/store";

export const RANKING_TEXT: Record<Measure, string> = {
  moves: "How often the series was higher or lower that many steps later, as "
    + "the network expected, on the last tenth of the series. Positions "
    + "without a change are left out; guessing is right about half the time.",
  forecast: "How many times smaller the error is than that of repeating the "
    + "last value, on the last tenth of the series. 1× is no better.",
  logic: "Share of the test samples classified correctly.",
  direction: "Share of the test positions classified correctly.",
};

/*
 * Compare the best run of each network.
 *
 * Purpose: which model to use for a data set; clicking a bar opens the run.
 *
 * Parameters:
 *   runs    - runs on one data set, with one task unless ranked by moves
 *   measure - what to rank by
 *   horizon - steps ahead, for networks that learned a series
 */
export function BestModels({ runs, measure, horizon }: {
  runs: Run[]; measure: Measure; horizon: number;
}) {
  const { catalog } = useStore();
  const navigate = useNavigate();
  const best = bestPerNetwork(rank(runs, horizon, measure));
  if (best.length === 0)
    return <Nothing title="No scores yet"
      text={horizon > 1
        ? "No finished run has a score this many steps ahead."
        : "Train a network on this data set first."} />;

  const used = new Set(best.map((run) => familyOf(catalog, run).id));
  const items = best.map((run) => {
    const score = run.scores.find((item) => item.horizon === horizon);
    return {
      key: String(run.id), name: networkLabel(catalog, run),
      value: merit(run, horizon, measure)!, color: familyOf(catalog, run).color,
      details: [
        { name: "run", value: `#${run.id}, `
          + LANGUAGE_LABELS[run.language] },
        ...(measure === "moves" ? [
          { name: "rises found", value: formatPercent(rightMoves(run, horizon, "up")) },
          { name: "falls found",
            value: formatPercent(rightMoves(run, horizon, "down")) },
        ] : measure === "forecast" ? [
          { name: "RMSE", value: formatNumber(score?.rmse) },
          { name: "right direction", value: formatPercent(score?.direction) },
        ] : [{ name: "samples", value: run.samples }]),
      ],
    };
  });
  return (
    <div>
      <Legend shape="box" keys={FAMILIES.filter(({ id }) => used.has(id))
        .map(({ label, color }) => ({ name: label, color }))} />
      <BarPanel items={items} onPick={(key) => key
        && navigate(`/runs/${key}`)}
        mark={measure === "moves" ? 0.5 : undefined}
        measure={measure === "forecast" ? "ratio" : "share"}
        title={measure === "forecast" ? "times smaller error"
          : measure === "moves" ? "right direction" : "accuracy"} />
    </div>
  );
}
