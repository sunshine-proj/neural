/* The replay of a training run: how the weights change with the epochs. */

import {
  PauseIcon, PlayIcon, SkipBackIcon, SkipForwardIcon, StepBackIcon,
  StepForwardIcon,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

import { LossPanel } from "@/components/charts/loss-panel";
import { AXIS, Legend, Tip } from "@/components/charts/parts";
import { Choose, DataTable, Figure, Nothing, Panel, Pick }
  from "@/components/common";
import {
  type History, largest, type Snapshot, spread, weightMaps,
} from "@/components/evolution/layers";
import { MAX_LINES, NetworkDiagram }
  from "@/components/evolution/network-diagram";
import { WeightHeatmap } from "@/components/evolution/weight-heatmap";
import { Button } from "@/components/ui/button";
import { Card, CardPanel } from "@/components/ui/card";
import { Meter, MeterIndicator, MeterLabel, MeterTrack }
  from "@/components/ui/meter";
import { Skeleton } from "@/components/ui/skeleton";
import { Slider } from "@/components/ui/slider";
import { useApi } from "@/lib/api";
import { formatNumber, formatPercent } from "@/lib/format";

const SNAPSHOTS_PER_SECOND = 8;
const LIVE_POLL_MS = 2000;
const BINS = 31;
const SPEEDS = ["0.5", "1", "2", "4"];

/*
 * Move through the snapshots of a history.
 *
 * Purpose: playing, stepping and following a run that is still training.
 *
 * Parameters:
 *   count - number of snapshots, which grows while the run is training
 *   live  - whether the run is training; then the newest is shown until the
 *           reader goes elsewhere
 *   speed - playback speed, 1 is normal
 *
 * Returns: the number of the current snapshot, whether it is playing, and
 * the functions that change them.
 */
function usePlayback(count: number, live: boolean, speed: number) {
  const [chosen, setChosen] = useState<number | null>(live ? null : 0);
  const [playing, setPlaying] = useState(false);
  const last = Math.max(0, count - 1);
  const index = Math.min(chosen ?? last, last);

  useEffect(() => {
    if (!playing) return;
    if (index >= last) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setChosen(index + 1),
      1000 / (SNAPSHOTS_PER_SECOND * speed));
    return () => window.clearTimeout(timer);
  }, [playing, index, last, speed]);

  const seek = (next: number) => {
    setPlaying(false);
    setChosen(live && next >= last ? null
      : Math.max(0, Math.min(last, next)));
  };
  const toggle = () => {
    if (!playing && index >= last) setChosen(0);
    else setChosen(index);
    setPlaying(!playing);
  };
  return { index, last, playing, seek, toggle };
}

type Playback = ReturnType<typeof usePlayback>;

/*
 * Let the keyboard control the replay.
 *
 * Purpose: Space plays and pauses, the arrow keys step, Home and End jump.
 * A control that has the focus keeps its own keys.
 *
 * Parameters:
 *   playback - what to control
 */
function useKeyboard(playback: Playback) {
  const latest = useRef(playback);
  useEffect(() => {
    latest.current = playback;
  });
  useEffect(() => {
    const handle = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (target.closest("input, [role=combobox], [role=tab], [role=option]")
        || event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.key === " " && target.closest("button, a")) return;
      const { index, last, seek, toggle } = latest.current;
      const actions: Record<string, () => void> = {
        " ": toggle, ArrowLeft: () => seek(index - 1),
        ArrowRight: () => seek(index + 1), Home: () => seek(0),
        End: () => seek(last),
      };
      if (!actions[event.key]) return;
      event.preventDefault();
      actions[event.key]();
    };
    document.addEventListener("keydown", handle);
    return () => document.removeEventListener("keydown", handle);
  }, []);
}

/*
 * Show the buttons and the slider of the replay.
 *
 * Purpose: stays in view at the top while the page is scrolled.
 *
 * Parameters:
 *   playback - what to control
 *   snapshot - the current snapshot
 *   epochs   - number of epochs of the run
 *   speed    - playback speed
 *   setSpeed - changes the speed
 */
function Controls({ playback, snapshot, epochs, speed, setSpeed }: {
  playback: Playback; snapshot: Snapshot; epochs: number; speed: string;
  setSpeed: (speed: string) => void;
}) {
  const { index, last, playing, seek, toggle } = playback;
  const steps = [
    { label: "First snapshot", icon: SkipBackIcon, to: 0 },
    { label: "One snapshot back", icon: StepBackIcon, to: index - 1 },
    { label: "One snapshot forward", icon: StepForwardIcon, to: index + 1 },
    { label: "Last snapshot", icon: SkipForwardIcon, to: last },
  ];
  const step = ({ label, icon: Icon, to }: typeof steps[number]) => (
    <Button aria-label={label} key={label} size="icon" variant="ghost"
      onClick={() => seek(to)}><Icon /></Button>
  );
  return (
    <Card className="sticky top-16 z-20">
      <CardPanel className="flex flex-wrap items-center gap-x-4 gap-y-3 p-3">
        <div className="flex items-center gap-1">
          {steps.slice(0, 2).map(step)}
          <Button className="w-24" onClick={toggle}>
            {playing ? <PauseIcon /> : <PlayIcon />}
            {playing ? "Pause" : "Play"}
          </Button>
          {steps.slice(2).map(step)}
        </div>
        <Slider className="min-w-40 flex-1" getAriaLabel={() => "Snapshot"}
          max={Math.max(1, last)} min={0} value={index}
          onValueChange={(value) => seek(value as number)} />
        <span className="min-w-36 text-right text-sm tabular-nums">
          Epoch {snapshot.epoch.toLocaleString("en")}
          <span className="text-muted-foreground">
            {" "}of {epochs.toLocaleString("en")}
          </span>
        </span>
        <Pick className="w-20 min-w-20" label="Speed" value={speed}
          choices={SPEEDS.map((value) => ({ value, label: `${value}×` }))}
          onChange={setSpeed} />
      </CardPanel>
    </Card>
  );
}

/*
 * Show how the weights are spread around zero.
 *
 * Purpose: training usually widens a narrow heap of small weights.
 *
 * Parameters:
 *   history  - the whole history, for the scale
 *   snapshot - the moment to show
 */
function WeightSpread({ history, snapshot }: {
  history: History; snapshot: Snapshot;
}) {
  const maps = useMemo(() => weightMaps(history.header), [history.header]);
  const limit = useMemo(() => Math.max(...maps.map((map) =>
    largest(history, map.matrixOf))), [history, maps]);
  const width = 2 * limit / BINS;
  const data = spread(maps.map((map) => map.matrixOf(snapshot)), limit, BINS)
    .map((count, i) => ({
      /* Counted from the middle bin, so that it is exactly 0. */
      count, middle: formatNumber((i - (BINS - 1) / 2) * width, 2),
      range: `${formatNumber(-limit + i * width, 3)} to `
        + formatNumber(-limit + (i + 1) * width, 3),
    }));
  return (
    <div>
      <div className="h-52">
        <ResponsiveContainer>
          <BarChart barCategoryGap={2} data={data}
            margin={{ top: 4, right: 4, bottom: 0, left: 0 }}>
            <XAxis {...AXIS} dataKey="middle" interval={4} />
            <YAxis {...AXIS} allowDecimals={false} axisLine={false}
              width={44} />
            <Tooltip cursor={{ fill: "var(--chart-grid)", opacity: 0.4 }}
              isAnimationActive={false}
              content={({ active, payload }) => active && payload?.length
                ? <Tip title={payload[0].payload.range}
                  rows={[{ name: "weights and biases",
                    value: payload[0].payload.count }]} /> : null} />
            <Bar dataKey="count" fill="var(--series-1)"
              isAnimationActive={false} radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <DataTable columns={["Value", "Weights and biases"]}
        rows={data.map((bin) => [bin.range, bin.count])} />
    </div>
  );
}

/*
 * Show the answers of a logic network for every row of its table.
 *
 * Purpose: see the outputs move to their targets.
 *
 * Parameters:
 *   history  - gives inputs and targets
 *   snapshot - gives the outputs
 */
function LogicOutputs({ history, snapshot }: {
  history: History; snapshot: Snapshot;
}) {
  const { inputs = [], targets = [] } = history.header;
  return (
    <ul className="space-y-4">
      {inputs.map((row, i) => {
        const output = [snapshot.outputs?.[i] ?? 0].flat()[0];
        const target = [targets[i]].flat()[0];
        const isRight = (output >= 0.5) === (target >= 0.5);
        return (
          <li key={row.join()}>
            <Meter max={1} min={0} value={Math.max(0, Math.min(1, output))}
              getAriaValueText={() => `output ${formatNumber(output)}, `
                + `target ${target}`}>
              <div className="flex justify-between text-sm">
                <MeterLabel>Input {row.join(", ")}</MeterLabel>
                <span className="text-muted-foreground tabular-nums">
                  {formatNumber(output, 3)} → {target}{" "}
                  <span className="text-foreground">
                    {isRight ? "✓ right" : "✗ wrong"}
                  </span>
                </span>
              </div>
              <MeterTrack className="rounded-full">
                <MeterIndicator className="rounded-full bg-(--series-1)
                  duration-100" />
              </MeterTrack>
            </Meter>
          </li>
        );
      })}
    </ul>
  );
}

/*
 * Replay the training of a run.
 *
 * Purpose: the "Evolution" tab. Loads the history and hands it to Replay.
 *
 * Parameters:
 *   runId - the run
 *   live  - whether it is still training; then new snapshots are fetched
 */
export function Evolution({ runId, live }: { runId: number; live: boolean }) {
  const { data, error } = useApi<History>(
    `/runs/${runId}/history`, live ? LIVE_POLL_MS : null);
  if (data && data.snapshots.length > 0)
    return <Replay history={data} live={live} />;
  if (error && !live)
    return <Nothing title="No recorded training" text={error} />;
  return <Skeleton className="h-96 w-full" />;
}

/*
 * Show one moment of a history, with everything needed to move through it.
 *
 * Purpose: the views all follow one number, the current snapshot.
 *
 * Parameters:
 *   history - the history
 *   live    - whether it is still growing
 */
function Replay({ history, live }: { history: History; live: boolean }) {
  const { header, snapshots } = history;
  const [speed, setSpeed] = useState("1");
  const [view, setView] = useState<"diagram" | "maps">(
    header.layers ? "diagram" : "maps");
  const playback = usePlayback(snapshots.length, live, Number(speed));
  useKeyboard(playback);
  const snapshot = snapshots[playback.index];
  const maps = useMemo(() => weightMaps(header), [header]);
  const records = useMemo(() => snapshots.map((item) => ({
    epoch: item.epoch, loss: item.loss, accuracy: item.accuracy ?? null,
    validation_loss: item.validation_loss ?? null,
    validation_accuracy: item.validation_accuracy ?? null,
  })), [snapshots]);
  const current = records[playback.index];
  const isWide = header.layers?.some((count, l, all) =>
    l > 0 && count * all[l - 1] > MAX_LINES) ?? false;

  /* Show the snapshot nearest to a clicked epoch. */
  const pickEpoch = (epoch: number) => playback.seek(snapshots.reduce(
    (best, item, i) => Math.abs(item.epoch - epoch)
      < Math.abs(snapshots[best].epoch - epoch) ? i : best, 0));

  return (
    <div className="space-y-4">
      <Controls epochs={header.epochs} playback={playback} snapshot={snapshot}
        speed={speed} setSpeed={setSpeed} />
      <div className="grid gap-4 sm:auto-cols-fr sm:grid-flow-col">
        <Figure label="Training loss" value={formatNumber(current.loss)} />
        {current.accuracy !== null && <Figure label="Training accuracy"
          value={formatPercent(current.accuracy)} />}
        {current.validation_loss !== null && <Figure label="Test loss"
          value={formatNumber(current.validation_loss)} />}
        <Figure label="Network"
          value={header.layers?.join(" – ")
            ?? `${header.convolutions!.length} convolutions`}
          note={`activation: ${header.activation ?? "not recorded"}`} />
      </div>
      <Panel title="Weights"
        text={"Blue is positive; red, dashed or struck through, is negative. "
          + "Width and shade show the size, on one scale per layer for the "
          + "whole training."
          + (view === "diagram" && isWide ? ` Only the ${MAX_LINES} strongest `
            + "connections between two layers are drawn; the heat maps show "
            + "all." : "")}
        action={header.layers && (
          <Choose label="View" value={view} onChange={setView}
            choices={[{ value: "diagram", label: "Network" },
              { value: "maps", label: "Heat maps" }]} />
        )}>
        <Legend keys={[{ name: "Positive", color: "var(--positive)" },
          { name: "Negative", color: "var(--negative)", dashed: true }]} />
        {view === "diagram"
          ? <NetworkDiagram history={history} snapshot={snapshot} />
          : (
            <div className="grid gap-8 lg:grid-cols-2">
              {maps.map((map) => (
                <WeightHeatmap history={history} key={map.name} map={map}
                  snapshot={snapshot} />
              ))}
            </div>
          )}
      </Panel>
      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="Training so far" text="Click a chart to go there.">
          <LossPanel height={200} mark={snapshot.epoch} onPick={pickEpoch}
            curves={[{ name: "", color: "var(--series-1)", records }]} />
        </Panel>
        <div className="space-y-4">
          {header.inputs && (
            <Panel title="Answers"
              text="Output of the network for every input. From 0.5 on it
                means 1.">
              <LogicOutputs history={history} snapshot={snapshot} />
            </Panel>
          )}
          <Panel title="Spread of the weights"
            text="How many weights and biases have which value.">
            <WeightSpread history={history} snapshot={snapshot} />
          </Panel>
        </div>
      </div>
    </div>
  );
}
