/* The first page: what is training, and what works best so far. */

import { DownloadIcon, PlayIcon } from "lucide-react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

import { BestModels, RANKING_TEXT } from "@/components/best-models";
import { LossPanel } from "@/components/charts/loss-panel";
import { PiePanel } from "@/components/charts/pie-panel";
import { SeriesExplorer } from "@/components/charts/series-explorer";
import {
  Figure, Nothing, PageHeader, Panel, Pick, RunProgress, StatusBadge,
} from "@/components/common";
import { useImport } from "@/components/import-button";
import { Button } from "@/components/ui/button";
import { isTraining, type Run, type RunDetail, useApi } from "@/lib/api";
import { formatDuration, formatPercent, formatRatio } from "@/lib/format";
import {
  duration, FAMILIES, familyOf, merit, networkLabel, rank, runLabel,
} from "@/lib/runs";
import { useStore } from "@/lib/store";

const LIVE_POLL_MS = 1000;

/*
 * Show the runs that are going, with the loss of the newest.
 *
 * Purpose: watch the training without opening a run.
 *
 * Parameters:
 *   runs - the runs that are waiting or training
 */
function TrainingNow({ runs }: { runs: Run[] }) {
  const { catalog } = useStore();
  const shown = runs.find((run) => run.status === "running") ?? runs[0];
  const { data } = useApi<RunDetail>(`/runs/${shown.id}`, LIVE_POLL_MS);
  return (
    <div className="grid gap-4 lg:grid-cols-5">
      <Panel className="lg:col-span-2" title="Training now">
        <ul className="space-y-5">
          {runs.map((run) => (
            <li key={run.id}>
              <RunProgress run={run} label={
                <Link className="hover:underline" to={`/runs/${run.id}`}>
                  {runLabel(catalog, run)} on {run.dataset}
                </Link>
              } />
            </li>
          ))}
        </ul>
      </Panel>
      <Panel className="lg:col-span-3" title={runLabel(catalog, shown)}
        text="Updated while it trains.">
        {data && data.curve.length > 0
          ? <LossPanel height={180} curves={[{ name: "",
            color: "var(--series-1)", records: data.curve }]} />
          : <Nothing title="Waiting for the first epoch" />}
      </Panel>
    </div>
  );
}

/*
 * The overview page.
 *
 * Purpose: progress of the current runs, then everything about one data
 * set, chosen at the top.
 */
export function OverviewPage() {
  const { catalog, runs } = useStore();
  const navigate = useNavigate();
  const { start: importRuns, busy: importing } = useImport();
  const [query, setQuery] = useSearchParams();

  if (runs.length === 0)
    return (
      <Nothing title="No runs yet"
        text="Train a network here, or import the runs whose files are in the
          results folder.">
        <div className="flex gap-2">
          <Button onClick={() => navigate("/train")}>
            <PlayIcon />Train a network
          </Button>
          <Button loading={importing} onClick={importRuns} variant="outline">
            <DownloadIcon />Import results
          </Button>
        </div>
      </Nothing>
    );

  const used = catalog.datasets.filter((item) =>
    runs.some((run) => run.dataset === item.name));
  /* Start with the data set of the newest forecast, the richest view. */
  const newest = runs.find((run) => run.scores.length > 0) ?? runs[0];
  const dataset = query.get("dataset") ?? newest.dataset;
  const mine = runs.filter((run) => run.dataset === dataset);
  const finished = mine.filter((run) => run.status === "finished");
  const tasks = (["forecast", "logic", "direction"] as const).filter(
    (task) => finished.some((run) => run.task === task));
  const task = tasks[0] ?? "forecast";
  const candidates = finished.filter((run) => run.task === task);
  const best = rank(candidates, 1)[0];
  const active = runs.filter(isTraining).reverse();
  const trainingTime = mine.reduce((sum, run) => sum + (duration(run) ?? 0),
    0);
  const perFamily = FAMILIES.map((family) => {
    const own = mine.filter((run) => familyOf(catalog, run).id === family.id);
    return { name: family.label, color: family.color, runs: own.length,
      time: own.reduce((sum, run) => sum + (duration(run) ?? 0), 0) };
  });

  return (
    <>
      <PageHeader title="Overview"
        text="Everything below is about the chosen data set, except what is
          training now.">
        <Pick label="Data set" value={dataset}
          choices={used.map(({ name }) => ({ value: name, label: name }))}
          onChange={(name) => setQuery({ dataset: name })} />
        <Button render={<Link to="/train" />}><PlayIcon />Train</Button>
      </PageHeader>

      {active.length > 0 && <TrainingNow runs={active} />}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Figure label="Best model"
          value={best ? networkLabel(catalog, best) : "—"}
          note={best && `run #${best.id}`} />
        <Figure label={task === "forecast" ? "Error one step ahead"
          : "Best accuracy"}
          value={!best ? "—" : task === "forecast"
            ? formatRatio(merit(best, 1)!) : formatPercent(best.accuracy)}
          note={task === "forecast"
            ? "smaller than repeating the last value"
            : "on data it did not train on"} />
        <Figure label="Runs" value={mine.length}
          note={`${finished.length} finished`} />
        <Figure label="Training time" value={formatDuration(trainingTime || null)}
          note="imported runs not counted" />
      </div>

      <div className="grid gap-4 lg:grid-cols-5">
        <Panel className="lg:col-span-3" title="Best models"
          text={RANKING_TEXT[task]}
          action={<Button size="sm" variant="ghost"
            render={<Link to={`/ranking?dataset=${dataset}`} />}>
            More</Button>}>
          <BestModels horizon={1} measure={task} runs={candidates} />
        </Panel>
        <div className="space-y-4 lg:col-span-2">
          <Panel title="Runs by kind of network">
            <PiePanel center={String(mine.length)} note="runs"
              slices={perFamily.map(({ name, color, runs: value }) =>
                ({ name, color, value }))} />
          </Panel>
          {trainingTime > 0 && (
            <Panel title="Training time by kind of network">
              <PiePanel center={formatDuration(trainingTime)} note="in total"
                show={formatDuration}
                slices={perFamily.map(({ name, color, time: value }) =>
                  ({ name, color, value }))} />
            </Panel>
          )}
        </div>
      </div>

      {best && task === "forecast" && (
        <Panel title={`Prediction and forecast of the best model: `
          + runLabel(catalog, best)}
          text="Real values of the test part, the prediction of each value
            from those before it, and the forecast after the end of the data.">
          <SeriesExplorer errors={false} key={best.id}
            runs={[{ id: best.id, name: runLabel(catalog, best),
              color: "var(--series-1)" }]} />
        </Panel>
      )}

      <Panel title="Latest runs">
        <ul className="divide-y">
          {mine.slice(0, 5).map((run) => (
            <li className="flex items-center justify-between gap-4 py-2.5
              text-sm" key={run.id}>
              <Link className="min-w-0 truncate font-medium hover:underline"
                to={`/runs/${run.id}`}>{runLabel(catalog, run)}</Link>
              <StatusBadge status={run.status} />
            </li>
          ))}
        </ul>
      </Panel>
    </>
  );
}
