/* Several runs side by side. */

import { InfoIcon, XIcon } from "lucide-react";
import { useState } from "react";
import { useSearchParams } from "react-router-dom";

import { LinePanel, type Point } from "@/components/charts/line-panel";
import { LossPanel } from "@/components/charts/loss-panel";
import { Swatch } from "@/components/charts/parts";
import { SeriesExplorer } from "@/components/charts/series-explorer";
import { Choose, Nothing, PageHeader, Panel, Pick }
  from "@/components/common";
import { type ScoredRun, ScoresTable } from "@/components/scores-table";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import { type RunDetail, useApi } from "@/lib/api";
import { HORIZONS, merit, runLabel } from "@/lib/runs";
import { useStore } from "@/lib/store";

const COLORS = ["var(--series-1)", "var(--series-2)", "var(--series-3)",
  "var(--series-4)", "var(--series-5)", "var(--series-6)"];
export const MAX_COMPARED = COLORS.length;
const ADD = "add";

/*
 * Load the details of the compared runs.
 *
 * Purpose: the training curves. Hooks cannot be called in a loop of changing
 * length, so there is one call per colour.
 *
 * Parameters:
 *   slots - run ids by colour, null where a colour is free
 *
 * Returns: the details, undefined while they load.
 */
function useDetails(slots: (number | null)[]): (RunDetail | undefined)[] {
  const path = (i: number) => slots[i] ? `/runs/${slots[i]}` : null;
  return [
    useApi<RunDetail>(path(0)).data, useApi<RunDetail>(path(1)).data,
    useApi<RunDetail>(path(2)).data, useApi<RunDetail>(path(3)).data,
    useApi<RunDetail>(path(4)).data, useApi<RunDetail>(path(5)).data,
  ];
}

/*
 * Compare how well runs forecast one or many steps ahead.
 *
 * Purpose: a network can be best one step ahead and poor at fifty.
 *
 * Parameters:
 *   items - the runs with their colours
 */
function HorizonPanel({ items }: { items: ScoredRun[] }) {
  const { catalog } = useStore();
  const scored = items.filter(({ run }) => run.scores.length > 0);
  const data: Point[] = HORIZONS.map((horizon) => ({
    x: horizon,
    ...Object.fromEntries(scored.map(({ run }) =>
      [`r${run.id}`, merit(run, horizon)])),
  }));
  if (scored.length === 0)
    return <Nothing title="No scores"
      text="None of these runs has been scored." />;
  return (
    <LinePanel data={data} log xLabel="Steps ahead"
      series={scored.map(({ run, color }) => ({
        id: `r${run.id}`, name: runLabel(catalog, run), color,
      }))} />
  );
}

/*
 * List the settings of the runs, one column per run.
 *
 * Purpose: see what was done differently. Settings that differ are bold.
 *
 * Parameters:
 *   items - the runs with their colours
 */
function SettingsTable({ items }: { items: ScoredRun[] }) {
  const names = [...new Set(items.flatMap(({ run }) =>
    Object.keys(run.options)))];
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Setting</TableHead>
          {items.map(({ run, color }) => (
            <TableHead key={run.id}>
              <span className="flex items-center gap-2">
                <Swatch color={color} shape="box" />#{run.id}
              </span>
            </TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {names.map((name) => {
          const values = items.map(({ run }) => run.options[name]);
          const differs = new Set(values).size > 1;
          return (
            <TableRow key={name}>
              <TableCell>{name}</TableCell>
              {values.map((value, i) => (
                <TableCell className={differs ? "font-semibold"
                  : "text-muted-foreground"} key={items[i].run.id}>
                  {value ?? "—"}
                </TableCell>
              ))}
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}

/*
 * The comparison page.
 *
 * Purpose: scores, curves, predictions and settings of up to six runs. The
 * address lists the runs by colour, as in /compare?runs=4,,9; a free place
 * stays free, so that removing a run does not recolour the others.
 */
export function ComparePage() {
  const { catalog, runs } = useStore();
  const [query, setQuery] = useSearchParams();
  const [steps, setSteps] = useState("1");
  const slots = (query.get("runs") ?? "").split(",").slice(0, MAX_COMPARED)
    .map((text) => runs.find((run) => String(run.id) === text)?.id ?? null);
  const details = useDetails(slots);
  const items: ScoredRun[] = slots.flatMap((id, i) => {
    const run = runs.find((item) => item.id === id);
    return run ? [{ run, color: COLORS[i] }] : [];
  });
  const change = (next: (number | null)[]) =>
    setQuery({ runs: next.map((id) => id ?? "").join(",") });
  const remove = (id: number) =>
    change(slots.map((other) => other === id ? null : other));
  const add = (text: string) => {
    const free = slots.indexOf(null);
    change(free < 0 ? [...slots, Number(text)]
      : slots.map((id, i) => i === free ? Number(text) : id));
  };

  const first = items[0]?.run;
  const others = runs.filter((run) => run.status === "finished"
    && !slots.includes(run.id)
    && (!first || (run.dataset === first.dataset && run.task === first.task)));
  const comparable = items.every(({ run }) =>
    run.dataset === first.dataset && run.task === first.task);
  const curves = slots.flatMap((id, i) => {
    const detail = details[i];
    return id && detail && detail.curve.length > 0
      ? [{ name: runLabel(catalog, detail), color: COLORS[i],
        records: detail.curve }] : [];
  });
  const withSeries = items.filter(({ run }) => run.test_start !== null);

  return (
    <>
      <PageHeader title="Compare"
        text={first ? `Runs on ${first.dataset}`
          : "Choose runs here or tick them in the history."}>
        {items.length < MAX_COMPARED && others.length > 0 && (
          <Pick className="w-64" label="Add a run" value={ADD}
            choices={[{ value: ADD, label: "Add a run…" },
              ...others.map((run) => ({ value: String(run.id),
                label: first ? runLabel(catalog, run)
                  : `${runLabel(catalog, run)}, ${run.dataset}` }))]}
            onChange={(value) => value !== ADD && add(value)} />
        )}
      </PageHeader>
      {items.length === 0 ? (
        <Nothing title="Nothing to compare yet"
          text="Add a run at the top right." />
      ) : (
        <>
          <ul className="flex flex-wrap gap-2">
            {items.map(({ run, color }) => (
              <li className="flex items-center gap-2 rounded-lg border
                bg-card py-1 ps-3 pe-1 text-sm" key={run.id}>
                <Swatch color={color} shape="box" />
                {runLabel(catalog, run)}
                <Button aria-label={`Remove run ${run.id}`} size="icon-xs"
                  onClick={() => remove(run.id)} variant="ghost">
                  <XIcon />
                </Button>
              </li>
            ))}
          </ul>
          {!comparable && (
            <Alert variant="info">
              <InfoIcon />
              <AlertTitle>These runs learned different things</AlertTitle>
              <AlertDescription>
                Their data sets or tasks differ, so only the training curves
                and settings are shown.
              </AlertDescription>
            </Alert>
          )}
          {comparable && (
            <>
              <Panel title="Scores"
                text="On data none of them trained on."
                action={first.task === "forecast" && (
                  <Choose label="Steps ahead" onChange={setSteps}
                    value={steps} choices={HORIZONS.map((value) => ({
                      value: String(value), label: String(value) }))} />
                )}>
                <ScoresTable horizon={Number(steps)} items={items}
                  task={first.task} />
              </Panel>
              {first.task === "forecast" && (
                <Panel title="Further ahead"
                  text="How many times smaller the error is than that of
                    repeating the last value; below 1 is worse.">
                  <HorizonPanel items={items} />
                </Panel>
              )}
            </>
          )}
          {comparable && withSeries.length > 0 && (
            <Panel title="Predictions and forecasts"
              text="Solid: one step ahead. Dashed: after the end of the
                data.">
              <SeriesExplorer
                key={withSeries.map(({ run }) => run.id).join()}
                runs={withSeries.map(({ run, color }) => ({
                  id: run.id, name: runLabel(catalog, run), color,
                }))} />
            </Panel>
          )}
          <Panel title="Training"
            text="Networks measure their loss in different units, so compare
              the shapes, not the heights.">
            {curves.length > 0 ? <LossPanel curves={curves} />
              : <Nothing title="No training curves" />}
          </Panel>
          <Panel title="Settings" text="Differences are bold.">
            <SettingsTable items={items} />
          </Panel>
        </>
      )}
    </>
  );
}
