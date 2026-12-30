/* Everything about one run. */

import {
  GitCompareArrowsIcon, InfoIcon, SquareIcon, Trash2Icon, TriangleAlertIcon,
} from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";

import { LossPanel } from "@/components/charts/loss-panel";
import { PiePanel } from "@/components/charts/pie-panel";
import { SeriesExplorer } from "@/components/charts/series-explorer";
import { Figure, Nothing, PageHeader, Panel, RunProgress, StatusBadge }
  from "@/components/common";
import { Evolution } from "@/components/evolution/evolution";
import { showProblem } from "@/components/import-button";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  AlertDialog, AlertDialogClose, AlertDialogDescription, AlertDialogFooter,
  AlertDialogHeader, AlertDialogPopup, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import { Tabs, TabsList, TabsPanel, TabsTab } from "@/components/ui/tabs";
import { isActive, request, type RunDetail, useApi } from "@/lib/api";
import {
  formatDate, formatDuration, formatNumber, formatPercent, formatRatio,
} from "@/lib/format";
import { duration, improvement, mainHorizon, merit, runLabel } from "@/lib/runs";
import { useStore } from "@/lib/store";

const LIVE_POLL_MS = 1000;
const CLASS_COLORS = ["var(--series-1)", "var(--series-2)",
  "var(--series-3)"];

/*
 * Show the buttons that change a run.
 *
 * Purpose: stop it while it trains, delete it afterwards.
 *
 * Parameters:
 *   run      - the run
 *   onChange - called after it was stopped
 */
function Actions({ run, onChange }: {
  run: RunDetail; onChange: () => void;
}) {
  const { reload } = useStore();
  const navigate = useNavigate();
  const [busy, setBusy] = useState(false);

  const stop = async () => {
    setBusy(true);
    try {
      await request(`/runs/${run.id}/stop`, "POST");
      onChange();
    } catch (error) {
      showProblem("The run was not stopped", error);
    }
    setBusy(false);
  };
  const remove = async () => {
    try {
      await request(`/runs/${run.id}`, "DELETE");
      reload();
      navigate("/runs");
    } catch (error) {
      showProblem("The run was not deleted", error);
    }
  };

  if (isActive(run))
    return run.imported_from ? null : (
      <Button loading={busy} onClick={stop} variant="outline">
        <SquareIcon />Stop
      </Button>
    );
  return (
    <>
      <Button render={<Link to={`/compare?runs=${run.id}`} />}
        variant="outline"><GitCompareArrowsIcon />Compare</Button>
      <AlertDialog>
        <AlertDialogTrigger render={<Button aria-label="Delete this run"
          size="icon" variant="outline" />}>
          <Trash2Icon />
        </AlertDialogTrigger>
        <AlertDialogPopup>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete run #{run.id}?</AlertDialogTitle>
            <AlertDialogDescription>
              Its training, predictions and scores are removed for good.
              {run.imported_from
                && " The files in the results folder stay."}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogClose render={<Button variant="ghost" />}>
              Keep it
            </AlertDialogClose>
            <Button onClick={remove} variant="destructive">Delete</Button>
          </AlertDialogFooter>
        </AlertDialogPopup>
      </AlertDialog>
    </>
  );
}

/*
 * Show how a classifier did for each class.
 *
 * Purpose: accuracy alone hides a class that is always missed.
 *
 * Parameters:
 *   run - a run whose task is not forecasting
 */
function ClassResults({ run }: { run: RunDetail }) {
  const names = [...new Set(run.classes.flatMap((item) =>
    [item.actual, item.predicted]))].sort();
  const count = (actual: string, predicted: string) => run.classes.find(
    (item) => item.actual === actual && item.predicted === predicted)
    ?.count ?? 0;
  const total = (field: "actual" | "predicted", name: string) =>
    run.classes.filter((item) => item[field] === name)
      .reduce((sum, item) => sum + item.count, 0);
  const slices = (field: "actual" | "predicted") => names.map((name, i) => ({
    name, value: total(field, name), color: CLASS_COLORS[i % 3],
  }));
  if (names.length === 0)
    return <Nothing title="No results yet"
      text="They are saved when the run has finished." />;
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Panel title="Real classes">
        <PiePanel center={String(run.samples)} note="samples"
          slices={slices("actual")} />
      </Panel>
      <Panel title="Predicted classes">
        <PiePanel center={String(run.samples)} note="samples"
          slices={slices("predicted")} />
      </Panel>
      <Panel className="lg:col-span-2" title="Real against predicted"
        text="Numbers on the diagonal are right.">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Really</TableHead>
              {names.map((name) => (
                <TableHead key={name}>predicted {name}</TableHead>
              ))}
              <TableHead>Found</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {names.map((actual) => (
              <TableRow key={actual}>
                <TableCell className="font-medium">{actual}</TableCell>
                {names.map((predicted) => (
                  <TableCell key={predicted} className={actual === predicted
                    ? "font-semibold tabular-nums"
                    : "text-muted-foreground tabular-nums"}>
                    {count(actual, predicted).toLocaleString("en")}
                  </TableCell>
                ))}
                <TableCell className="tabular-nums">
                  {total("actual", actual) ? formatPercent(
                    count(actual, actual) / total("actual", actual)) : "—"}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Panel>
    </div>
  );
}

/*
 * List the scores of a forecasting run for every distance.
 *
 * Purpose: the "Scores" part of the results.
 *
 * Parameters:
 *   run - the run
 */
function HorizonScores({ run }: { run: RunDetail }) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          {["Steps ahead", "RMSE", "RMSE of repeating the last value",
            "Better by", "MAE", "Right direction", "Forecasts scored"]
            .map((title) => <TableHead key={title}>{title}</TableHead>)}
        </TableRow>
      </TableHeader>
      <TableBody>
        {run.scores.map((score) => (
          <TableRow className="tabular-nums" key={score.horizon}>
            {[score.horizon, formatNumber(score.rmse),
              formatNumber(score.baseline_rmse),
              formatRatio(improvement(score)), formatNumber(score.mae),
              formatPercent(score.direction),
              score.positions.toLocaleString("en")].map((cell, i) => (
              <TableCell key={i}>{cell}</TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

/*
 * The page of a run.
 *
 * Purpose: progress while it trains, then results, training, the replay of
 * its weights, its settings and its output.
 */
export function RunPage() {
  const { id } = useParams();
  const { catalog, runs } = useStore();
  const listed = runs.find((run) => String(run.id) === id);
  const active = listed ? isActive(listed) : false;
  const { data: run, error, reload } = useApi<RunDetail>(
    `/runs/${id}`, active ? LIVE_POLL_MS : null);

  if (error) return <Nothing text={error} title="This run cannot be shown" />;
  if (!run) return <Skeleton className="h-96 w-full" />;

  const live = isActive(run);
  const isForecast = run.task === "forecast";
  const score = merit(run, mainHorizon(run));
  const lastLoss = run.curve.at(-1)?.loss;

  return (
    <>
      <PageHeader text={`${run.dataset}, ${formatDate(run.created_at)}`}
        title={<span className="flex flex-wrap items-center gap-3">
          {runLabel(catalog, run)}<StatusBadge status={run.status} />
        </span>}>
        <Actions onChange={reload} run={run} />
      </PageHeader>
      {run.error && (
        <Alert variant="error">
          <TriangleAlertIcon />
          <AlertTitle>This run failed</AlertTitle>
          <AlertDescription className="whitespace-pre-wrap">
            {run.error}
          </AlertDescription>
        </Alert>
      )}
      {run.note && (
        <Alert variant="info">
          <InfoIcon /><AlertTitle>{run.note}</AlertTitle>
        </Alert>
      )}
      {live && (
        <Panel title="Progress"><RunProgress label="Training" run={run} />
        </Panel>
      )}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Figure label={isForecast ? "Error one step ahead" : "Accuracy"}
          value={score === null ? "—" : isForecast ? formatRatio(score)
            : formatPercent(score)}
          note={isForecast ? "smaller than repeating the last value"
            : run.samples ? `on ${run.samples.toLocaleString("en")} samples`
              : "known when it has finished"} />
        <Figure label="Training loss" value={formatNumber(lastLoss)}
          note="after the last recorded epoch" />
        <Figure label="Epochs"
          value={run.epoch?.toLocaleString("en") ?? "—"}
          note={run.epochs ? `of ${run.epochs.toLocaleString("en")}`
            : "fitted in one go, or not recorded"} />
        <Figure label="Training time"
          value={run.imported_from ? "—" : formatDuration(duration(run))}
          note={run.imported_from ? "imported from the results folder"
            : "with scoring"} />
      </div>
      {/* Mounted anew when the run ends, so it opens on the results. */}
      <Tabs defaultValue={live ? "training" : "results"}
        key={live ? "live" : "done"}>
        <TabsList className="max-w-full justify-start overflow-x-auto">
          <TabsTab value="results">Results</TabsTab>
          <TabsTab value="training">Training</TabsTab>
          <TabsTab value="evolution">Evolution</TabsTab>
          <TabsTab value="details">Settings and output</TabsTab>
        </TabsList>
        <TabsPanel className="space-y-4 pt-2" value="results">
          {!isForecast ? <ClassResults run={run} />
            : run.test_start === null
              ? <Nothing title="No results yet"
                text="They are saved when the run has finished." />
              : (
                <>
                  <Panel title="Test part and forecast"
                    text="The network never trained on these values.">
                    <SeriesExplorer runs={[{ id: run.id, name: "",
                      color: "var(--series-1)" }]} />
                  </Panel>
                  {run.scores.length > 0 && (
                    <Panel title="Scores"
                      text="On the last tenth of the series.">
                      <HorizonScores run={run} />
                    </Panel>
                  )}
                </>
              )}
        </TabsPanel>
        <TabsPanel className="pt-2" value="training">
          <Panel title="Training curve">
            {live && run.curve.length === 0
              ? <Nothing title="Waiting for the first epoch" />
              : <LossPanel curves={[{ name: "", color: "var(--series-1)",
                records: run.curve }]} />}
          </Panel>
        </TabsPanel>
        <TabsPanel className="pt-2" value="evolution">
          {run.has_history
            ? <Evolution live={live} runId={run.id} />
            : <Nothing title="No recorded weights"
              text={live ? "Nothing has been recorded yet." : "Linear "
                + "autoregression, the transformer and imported runs do not "
                + "record their weights during training."} />}
        </TabsPanel>
        <TabsPanel className="grid gap-4 pt-2 lg:grid-cols-3"
          value="details">
          <Panel title="Settings">
            <dl className="grid grid-cols-2 gap-y-2 text-sm">
              {Object.entries(run.options).map(([name, value]) => (
                <div className="contents" key={name}>
                  <dt className="text-muted-foreground">{name}</dt>
                  <dd className="text-right tabular-nums">{value}</dd>
                </div>
              ))}
            </dl>
          </Panel>
          <Panel className="lg:col-span-2" title="Output of the program">
            <pre className="max-h-96 overflow-auto whitespace-pre-wrap
              text-xs">
              {run.log || "Nothing recorded."}
            </pre>
          </Panel>
        </TabsPanel>
      </Tabs>
    </>
  );
}
