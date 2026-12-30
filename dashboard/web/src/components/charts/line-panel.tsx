/* A line chart over epochs or positions, used for every curve. */

import {
  CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip,
  XAxis, YAxis,
} from "recharts";

import { DataTable } from "@/components/common";
import {
  AXIS, CURSOR, GRID, type Key, Legend, Tip,
} from "@/components/charts/parts";
import { formatNumber } from "@/lib/format";

export interface LineSeries extends Key { id: string }
export type Point = Record<string, number | null | undefined>;

/*
 * Draw lines over a shared horizontal axis.
 *
 * Purpose: loss curves, accuracy, predictions and errors.
 *
 * Parameters:
 *   data    - points in order; each has x and a value per series id
 *   series  - the lines
 *   xLabel  - what x counts, such as "Epoch"
 *   height  - height in pixels
 *   log     - logarithmic vertical axis; values of 0 or less are left out
 *   percent - show values as percentages from 0 to 100
 *   marks   - vertical lines, with a label if it is not empty
 *   zero    - make the vertical axis start at 0
 *   onPick  - called with x when the chart is clicked
 *   table   - whether to offer the data as a table
 */
export function LinePanel({
  data, series, xLabel, height = 240, log = false, percent = false,
  marks = [], zero = false, onPick, table = true,
}: {
  data: Point[]; series: LineSeries[]; xLabel: string; height?: number;
  log?: boolean; percent?: boolean; marks?: { x: number; label: string }[];
  zero?: boolean; onPick?: (x: number) => void; table?: boolean;
}) {
  const show = (value: number | null | undefined) => percent
    ? (value == null ? "—" : `${(100 * value).toFixed(1)} %`)
    : formatNumber(value);
  const points = log ? data.map((point) => {
    const copy = { ...point };
    for (const { id } of series)
      if (typeof copy[id] === "number" && copy[id] <= 0) copy[id] = null;
    return copy;
  }) : data;
  /* A few points need dots, because a lone point has no line. */
  const hasDots = data.length <= 2;

  return (
    <div>
      {series.length > 1 && <Legend keys={series} />}
      <div style={{ height }}>
        <ResponsiveContainer>
          <LineChart
            data={points} margin={{ top: 16, right: 12, bottom: 0, left: 0 }}
            onClick={(state) => {
              if (onPick && state.activeLabel !== undefined)
                onPick(Number(state.activeLabel));
            }}
          >
            <CartesianGrid {...GRID} />
            <XAxis {...AXIS} dataKey="x" domain={["dataMin", "dataMax"]}
              minTickGap={40} type="number"
              tickFormatter={(x: number) => x.toLocaleString("en")} />
            <YAxis {...AXIS} allowDataOverflow={false} axisLine={false}
              domain={percent ? [0, 1] : zero ? [0, "auto"]
                : ["auto", "auto"]}
              scale={log ? "log" : "auto"} width={64}
              tickFormatter={(value: number) => percent
                ? `${Math.round(100 * value)} %` : formatNumber(value, 3)} />
            <Tooltip cursor={CURSOR} isAnimationActive={false}
              content={({ active, payload, label }) => active && payload
                ?.length ? (
                  <Tip title={`${xLabel} ${Number(label).toLocaleString("en")}`}
                    rows={series.filter(({ id }) =>
                      payload[0].payload[id] != null).map((item) => ({
                      name: item.name, color: item.color,
                      value: show(payload[0].payload[item.id]),
                    }))} />
                ) : null} />
            {marks.map((mark) => (
              <ReferenceLine key={mark.x} x={mark.x}
                stroke="var(--chart-axis)" strokeDasharray="6 4"
                strokeWidth={1.5} label={mark.label && {
                  value: mark.label, position: "insideTopRight", fontSize: 11,
                  fill: "var(--chart-axis)",
                }} />
            ))}
            {series.map((item) => (
              <Line key={item.id} connectNulls dataKey={item.id}
                dot={hasDots ? { r: 4, fill: item.color } : false}
                isAnimationActive={false} name={item.name}
                stroke={item.color} strokeLinecap="round"
                strokeDasharray={item.dashed ? "5 4" : undefined}
                strokeOpacity={item.wide ? 0.3 : 1}
                strokeWidth={item.wide ? 6 : 2} type="linear" />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
      {table && (
        <DataTable columns={[xLabel, ...series.map((item) => item.name)]}
          rows={data.map((point) => [point.x?.toLocaleString("en"),
            ...series.map((item) => show(point[item.id]))])} />
      )}
    </div>
  );
}
