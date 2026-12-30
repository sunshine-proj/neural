/* Which model is best on a data set. */

import { useSearchParams } from "react-router-dom";

import { BestModels, RANKING_TEXT } from "@/components/best-models";
import { Choose, Nothing, PageHeader, Panel, Pick }
  from "@/components/common";
import { ScoresTable } from "@/components/scores-table";
import { familyOf, HORIZONS, mainHorizon, type Measure, rank } from "@/lib/runs";
import { useStore } from "@/lib/store";

const LABELS: Record<Measure, string> = {
  moves: "Up or down",
  forecast: "Forecast", direction: "Classification", logic: "Logic gate",
};

/*
 * The page of the best models.
 *
 * Purpose: a chart with the best run of each network, and a table of all
 * ranked runs. The choices are part of the address, so it can be kept.
 */
export function RankingPage() {
  const { catalog, runs } = useStore();
  const [query, setQuery] = useSearchParams();
  const finished = runs.filter((run) => run.status === "finished");
  const names = [...new Set(finished.map((run) => run.dataset))].sort();
  if (names.length === 0)
    return <Nothing title="Nothing to rank yet"
      text="Train or import some runs first." />;

  const wanted = query.get("dataset");
  const dataset = wanted && names.includes(wanted) ? wanted
    : (finished.find((run) => run.scores.length > 0) ?? finished[0]).dataset;
  const mine = finished.filter((run) => run.dataset === dataset);
  const tasks = [...new Set(mine.map((run) => run.task))].sort(
    (a, b) => Number(b === "forecast") - Number(a === "forecast"));
  const measures: Measure[] = mine.some((run) => run.moves.length > 0)
    ? [...tasks, "moves"] : tasks;
  const task = measures.find((item) => item === query.get("task"))
    ?? measures[0];
  const horizon = Number(query.get("steps") ?? 1);
  /* A classifier competes only at the distance it was trained for. */
  const candidates = mine.filter((run) =>
    (task === "moves" || run.task === task)
    && (run.task !== "direction" || mainHorizon(run) === horizon));
  const ranked = rank(candidates, horizon, task);
  const choose = (changes: Record<string, string>) => setQuery({
    dataset, task, steps: String(horizon), ...changes,
  });

  return (
    <>
      <PageHeader title="Best models" text={RANKING_TEXT[task]}>
        <Pick label="Data set" value={dataset}
          choices={names.map((name) => ({ value: name, label: name }))}
          onChange={(name) => choose({ dataset: name })} />
        {measures.length > 1 && (
          <Choose label="Ranked by" value={task}
            choices={measures.map((value) =>
              ({ value, label: LABELS[value] }))}
            onChange={(value) => choose({ task: value })} />
        )}
        {task !== "logic" && (
          <Choose label="Steps ahead" value={String(horizon)}
            choices={HORIZONS.map((steps) => ({ value: String(steps),
              label: steps === 1 ? "1 step" : `${steps} steps` }))}
            onChange={(steps) => choose({ steps })} />
        )}
      </PageHeader>
      <Panel title={`Best run of each network on ${dataset}`}
        text={task === "direction"
          ? "The multilayer perceptron tells 2 classes apart and the deep "
            + "network 3, which is harder: compare them with care."
          : "Click a bar to open the run."}>
        <BestModels horizon={horizon} measure={task} runs={candidates} />
      </Panel>
      <Panel title="All ranked runs"
        text={ranked.length < candidates.length
          ? "Finished runs without a score here: "
            + `${candidates.length - ranked.length}. Their pages say why.`
          : undefined}>
        <ScoresTable horizon={horizon} task={task} items={ranked.map(
          (run) => ({ run, color: familyOf(catalog, run).color }))} />
      </Panel>
    </>
  );
}
