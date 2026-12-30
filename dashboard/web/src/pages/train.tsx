/* The form that starts a run. */

import { PlayIcon, TriangleAlertIcon } from "lucide-react";
import { type FormEvent, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Line, LineChart, ResponsiveContainer, YAxis } from "recharts";

import { Swatch } from "@/components/charts/parts";
import { Choose, PageHeader, Panel, Pick, RunProgress }
  from "@/components/common";
import { showProblem } from "@/components/import-button";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import {
  NumberField, NumberFieldDecrement, NumberFieldGroup, NumberFieldIncrement,
  NumberFieldInput, NumberFieldScrubArea,
} from "@/components/ui/number-field";
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import {
  type Dataset, isTraining, type Network, type NumberOption, type OptionValue,
  request, type Task,
} from "@/lib/api";
import { FAMILIES, LANGUAGE_LABELS, runLabel } from "@/lib/runs";
import { useStore } from "@/lib/store";
import { cn } from "@/lib/utils";

/* From this length on a run takes minutes to hours. */
const LONG_SERIES = 100_000;
const TASK_TITLES: Record<Task, string> = {
  forecast: "Forecast values",
  direction: "Classify the next change",
  logic: "Learn the gate",
};

/*
 * Show what a data set holds.
 *
 * Purpose: see what will be learned before starting.
 *
 * Parameters:
 *   dataset - the data set
 */
function Preview({ dataset }: { dataset: Dataset }) {
  if (dataset.rows)
    return (
      <Table className="max-w-xs">
        <TableHeader>
          <TableRow>
            {["x1", "x2", "target"].map((name) => (
              <TableHead key={name}>{name}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {dataset.rows.map((row) => (
            <TableRow key={row.join()}>
              {row.map((value, i) => <TableCell key={i}>{value}</TableCell>)}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    );
  return (
    <div aria-label={`End of the series ${dataset.name}`} role="img">
      <div className="h-32">
        <ResponsiveContainer>
          <LineChart data={dataset.preview!.map((value) => ({ value }))}>
            <YAxis domain={["auto", "auto"]} hide />
            <Line dataKey="value" dot={false} isAnimationActive={false}
              stroke="var(--series-1)" strokeWidth={1.5} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-2 text-muted-foreground text-xs">
        The last {dataset.preview!.length} of{" "}
        {dataset.count.toLocaleString("en")} values. The last tenth of the
        series decides the ranking.
      </p>
    </div>
  );
}

/*
 * Ask for one number.
 *
 * Purpose: one field per option of the network.
 *
 * Parameters:
 *   option   - description of the option
 *   value    - the current value
 *   onChange - receives the new value
 */
function OptionField({ option, value, onChange }: {
  option: NumberOption; value: number; onChange: (value: number) => void;
}) {
  return (
    <div>
      <NumberField max={option.max} min={option.min} value={value}
        format={{ maximumFractionDigits: option.integer ? 0 : 6,
          useGrouping: false }}
        onValueChange={(next) => onChange(next ?? option.default)}
        step={option.integer ? 1 : option.default / 10}>
        <NumberFieldScrubArea label={option.label} />
        <NumberFieldGroup>
          <NumberFieldDecrement />
          <NumberFieldInput />
          <NumberFieldIncrement />
        </NumberFieldGroup>
      </NumberField>
      {option.hint && (
        <p className="mt-1.5 text-muted-foreground text-xs">{option.hint}</p>
      )}
    </div>
  );
}

/*
 * Show the networks that can learn a data set.
 *
 * Purpose: choose one, grouped by what they learn to do.
 *
 * Parameters:
 *   networks - the networks
 *   value    - id of the chosen one
 *   onChange - receives the id of another
 */
function NetworkChoice({ networks, value, onChange }: {
  networks: Network[]; value: string; onChange: (id: string) => void;
}) {
  const tasks = (Object.keys(TASK_TITLES) as Task[]).filter((task) =>
    networks.some((network) => network.task === task));
  return (
    <div className="space-y-5">
      {tasks.map((task) => (
        <fieldset key={task}>
          <legend className="mb-2 text-muted-foreground text-xs">
            {TASK_TITLES[task]}
          </legend>
          <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
            {networks.filter((item) => item.task === task).map((item) => {
              const family = FAMILIES.find(({ id }) => id === item.family)!;
              return (
                <label className={cn("flex cursor-pointer items-center gap-2.5"
                  + " rounded-lg border px-3 py-2.5 text-sm hover:bg-accent"
                  + " has-focus-visible:ring-2 has-focus-visible:ring-ring",
                  item.id === value && "border-(--series-1) bg-accent")}
                  key={item.id}>
                  <input checked={item.id === value} className="sr-only"
                    name="network" onChange={() => onChange(item.id)}
                    type="radio" />
                  <Swatch color={family.color} shape="box" />
                  <span>
                    <span className="block font-medium">{item.label}</span>
                    <span className="text-muted-foreground text-xs">
                      {family.label}
                    </span>
                  </span>
                </label>
              );
            })}
          </div>
        </fieldset>
      ))}
    </div>
  );
}

/*
 * The training page.
 *
 * Purpose: choose data, network and options, then start. The address can
 * give the data set, as in /train?dataset=xor.
 */
export function TrainPage() {
  const { catalog, runs, reload } = useStore();
  const navigate = useNavigate();
  const [query] = useSearchParams();
  const [datasetName, setDatasetName] = useState(
    query.get("dataset") ?? "timeseries");
  const [networkId, setNetworkId] = useState("mlp_optimized");
  const [language, setLanguage] = useState("c");
  /* Only what was changed; per network, so that switching keeps it. */
  const [changed, setChanged] = useState<
    Record<string, Record<string, OptionValue>>>({});
  const [starting, setStarting] = useState(false);

  const dataset = catalog.datasets.find(({ name }) => name === datasetName)
    ?? catalog.datasets[0];
  const suitable = catalog.networks.filter((item) =>
    (item.task === "logic") === (dataset.kind === "logic"));
  const network = suitable.find(({ id }) => id === networkId) ?? suitable[0];
  const usedLanguage = network.languages.includes(language) ? language
    : network.languages[0];
  const options = changed[network.id] ?? {};
  const change = (name: string, value: OptionValue) => setChanged({
    ...changed, [network.id]: { ...options, [name]: value },
  });
  const active = runs.filter(isTraining);

  const start = async (event: FormEvent) => {
    event.preventDefault();
    setStarting(true);
    try {
      const { id } = await request<{ id: number }>("/runs", "POST", {
        network: network.id, language: usedLanguage, dataset: dataset.name,
        options,
      });
      reload();
      navigate(`/runs/${id}`);
    } catch (error) {
      showProblem("The run did not start", error);
      setStarting(false);
    }
  };

  return (
    <>
      <PageHeader title="Train a network"
        text="Runs the network's own C or Python program and saves its
          training, predictions and scores." />
      <form className="grid items-start gap-4 lg:grid-cols-3"
        onSubmit={start}>
        <div className="space-y-4 lg:col-span-2">
          <Panel title="Data set" action={
            <Pick className="w-52" label="Data set" value={dataset.name}
              choices={catalog.datasets.map(({ name }) =>
                ({ value: name, label: name }))}
              onChange={setDatasetName} />
          }>
            <Preview dataset={dataset} />
          </Panel>
          <Panel title="Network">
            <NetworkChoice networks={suitable} onChange={setNetworkId}
              value={network.id} />
          </Panel>
        </div>
        <div className="space-y-4 lg:sticky lg:top-20">
          <Panel title="Options">
            <div className="space-y-5">
              <div className="flex items-center justify-between">
                <Label>Program</Label>
                {network.languages.length > 1 ? (
                  <Choose label="Program" onChange={setLanguage}
                    value={usedLanguage}
                    choices={network.languages.map((value) =>
                      ({ value, label: LANGUAGE_LABELS[value] }))} />
                ) : <span className="text-sm">
                  {LANGUAGE_LABELS[usedLanguage]} only</span>}
              </div>
              {network.choices.map((item) => (
                <div className="flex items-center justify-between"
                  key={item.name}>
                  <Label>{item.label}</Label>
                  <Pick className="w-32 min-w-32" label={item.label}
                    choices={item.values.map((value) =>
                      ({ value, label: value }))}
                    onChange={(value) => change(item.name, value)}
                    value={String(options[item.name] ?? item.default)} />
                </div>
              ))}
              <div className="grid grid-cols-2 gap-4">
                {network.options.map((item) => (
                  <OptionField key={`${network.id} ${item.name}`}
                    onChange={(value) => change(item.name, value)}
                    option={item}
                    value={Number(options[item.name] ?? item.default)} />
                ))}
              </div>
              {dataset.count >= LONG_SERIES && (
                <Alert variant="warning">
                  <TriangleAlertIcon />
                  <AlertTitle>A long series</AlertTitle>
                  <AlertDescription>
                    Most networks need many minutes to hours for{" "}
                    {dataset.count.toLocaleString("en")} values. Start with
                    few epochs, in C.
                  </AlertDescription>
                </Alert>
              )}
              <Button className="w-full" loading={starting} type="submit">
                <PlayIcon />Start training
              </Button>
            </div>
          </Panel>
          {active.length > 0 && (
            <Panel title="Already going"
              text="Two runs train at a time; others wait.">
              <ul className="space-y-4">
                {active.map((run) => (
                  <li key={run.id}>
                    <RunProgress run={run} label={
                      <Link className="hover:underline"
                        to={`/runs/${run.id}`}>
                        {runLabel(catalog, run)}
                      </Link>
                    } />
                  </li>
                ))}
              </ul>
            </Panel>
          )}
        </div>
      </form>
    </>
  );
}
