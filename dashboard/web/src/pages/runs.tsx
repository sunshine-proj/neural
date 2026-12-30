/* All runs ever trained or imported. */

import { DownloadIcon, GitCompareArrowsIcon } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { Swatch } from "@/components/charts/parts";
import { Nothing, PageHeader, Pick, StatusBadge } from "@/components/common";
import { useImport } from "@/components/import-button";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import type { Run, Status } from "@/lib/api";
import {
  formatDate, formatDuration, formatPercent, formatRatio,
} from "@/lib/format";
import {
  duration, FAMILIES, familyOf, LANGUAGE_LABELS, mainHorizon, merit, networkLabel,
} from "@/lib/runs";
import { useStore } from "@/lib/store";
import { MAX_COMPARED } from "@/pages/compare";

const ALL = "all";
const ROWS_AT_ONCE = 50;
const STATUS_CHOICES: { value: Status | typeof ALL; label: string }[] = [
  { value: ALL, label: "Every state" },
  { value: "running", label: "Training" },
  { value: "finished", label: "Finished" },
  { value: "failed", label: "Failed" },
  { value: "stopped", label: "Stopped" },
];

/*
 * Show the main score of a run as text.
 *
 * Purpose: one column for forecasts and classifiers.
 *
 * Parameters:
 *   run - the run
 *
 * Returns: the improvement over the baseline, the accuracy, or a dash.
 */
function mainScore(run: Run): string {
  const value = merit(run, mainHorizon(run));
  if (value === null) return "—";
  return run.task === "forecast" ? `${formatRatio(value)} vs repeating`
    : `${formatPercent(value)} right`;
}

/*
 * The history page.
 *
 * Purpose: find old runs, open one, or tick several to compare them.
 */
export function RunsPage() {
  const { catalog, runs } = useStore();
  const navigate = useNavigate();
  const { start: importRuns, busy } = useImport();
  const [dataset, setDataset] = useState(ALL);
  const [family, setFamily] = useState<string>(ALL);
  const [status, setStatus] = useState<string>(ALL);
  const [ticked, setTicked] = useState<number[]>([]);
  const [limit, setLimit] = useState(ROWS_AT_ONCE);

  const names = [...new Set(runs.map((run) => run.dataset))].sort();
  const shown = runs.filter((run) =>
    (dataset === ALL || run.dataset === dataset)
    && (family === ALL || familyOf(catalog, run).id === family)
    && (status === ALL || run.status === status));
  const tick = (id: number, on: boolean) => setTicked(on
    ? [...ticked, id] : ticked.filter((other) => other !== id));

  return (
    <>
      <PageHeader title="History"
        text={`${shown.length} of ${runs.length} runs. Tick up to `
          + `${MAX_COMPARED} to compare them. Forecasts are scored against `
          + "repeating the last value: above 1× is better."}>
        <Button loading={busy} onClick={importRuns} variant="outline">
          <DownloadIcon />Import results folder
        </Button>
        <Button disabled={ticked.length < 2}
          onClick={() => navigate(`/compare?runs=${ticked.join(",")}`)}>
          <GitCompareArrowsIcon />
          Compare{ticked.length > 0 && ` ${ticked.length}`}
        </Button>
      </PageHeader>
      <div className="flex flex-wrap gap-2">
        <Pick label="Data set" value={dataset} onChange={setDataset}
          choices={[{ value: ALL, label: "Every data set" },
            ...names.map((name) => ({ value: name, label: name }))]} />
        <Pick label="Kind of network" value={family} onChange={setFamily}
          choices={[{ value: ALL, label: "Every kind" },
            ...FAMILIES.map(({ id, label }) => ({ value: id, label }))]} />
        <Pick label="State" value={status} onChange={setStatus}
          choices={STATUS_CHOICES} />
      </div>
      {shown.length === 0 ? (
        <Card><Nothing title="No runs"
          text="Nothing matches, or nothing has been trained yet." /></Card>
      ) : (
        <Card className="overflow-hidden">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="w-10 ps-4">
                  <span className="sr-only">Compare</span>
                </TableHead>
                {["Run", "Data set", "State", "Score, one step", "Epochs",
                  "Time", "Date"].map((title) => (
                  <TableHead key={title}>{title}</TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {shown.slice(0, limit).map((run) => (
                <TableRow key={run.id}>
                  <TableCell className="ps-4">
                    <Checkbox aria-label={`Compare run ${run.id}`}
                      checked={ticked.includes(run.id)}
                      disabled={!ticked.includes(run.id)
                        && ticked.length >= MAX_COMPARED}
                      onCheckedChange={(on) => tick(run.id, on)} />
                  </TableCell>
                  <TableCell>
                    <Link className="flex items-center gap-2 font-medium
                      hover:underline" to={`/runs/${run.id}`}>
                      <Swatch color={familyOf(catalog, run).color}
                        shape="box" />
                      <span className="text-muted-foreground tabular-nums">
                        #{run.id}
                      </span>
                      {networkLabel(catalog, run)}
                      <span className="font-normal text-muted-foreground">
                        {LANGUAGE_LABELS[run.language]}
                      </span>
                    </Link>
                  </TableCell>
                  <TableCell>{run.dataset}</TableCell>
                  <TableCell><StatusBadge status={run.status} /></TableCell>
                  <TableCell className="tabular-nums">
                    {mainScore(run)}
                  </TableCell>
                  <TableCell className="tabular-nums">
                    {run.epoch?.toLocaleString("en") ?? "—"}
                  </TableCell>
                  <TableCell className="tabular-nums">
                    {run.imported_from ? "imported"
                      : formatDuration(duration(run))}
                  </TableCell>
                  <TableCell className="tabular-nums">
                    {formatDate(run.created_at)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          {shown.length > limit && (
            <Button className="m-3" variant="ghost"
              onClick={() => setLimit(limit + ROWS_AT_ONCE)}>
              Show more
            </Button>
          )}
        </Card>
      )}
    </>
  );
}
