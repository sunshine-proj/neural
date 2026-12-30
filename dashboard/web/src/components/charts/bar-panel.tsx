/* Horizontal bars, one per thing compared. */

import {
  Bar, BarChart, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip,
  XAxis, YAxis,
} from "recharts";

import { AXIS, Tip, type TipRow } from "@/components/charts/parts";
import { DataTable } from "@/components/common";
import { formatRatio } from "@/lib/format";

const BAR_SPACE = 38;
const AXIS_SPACE = 28;
const LABEL_SPACE = 56;
const MAX_POWERS = 6;

export interface BarItem {
  key: string;
  name: string;
  value: number;
  color: string;
  details: TipRow[];
}

/*
 * Compare things by the length of a bar.
 *
 * Purpose: the best models on a data set. Ratios run from about 1 to a
 * hundred million, so their bars are drawn on a logarithmic scale that
 * starts at 1×, "as good as repeating the last value"; bars to the left of
 * it are worse than that.
 *
 * Parameters:
 *   items   - the bars, in the order they are shown
 *   measure - "ratio" (1 is the baseline) or "share" (a fraction)
 *   title   - what the length means, for the table
 *   mark    - optional share to draw a line at, such as that of guessing
 *   onPick  - called with the key of a clicked bar
 */
export function BarPanel({ items, measure, title, mark, onPick }: {
  items: BarItem[]; measure: "ratio" | "share"; title: string;
  mark?: number; onPick?: (key: string) => void;
}) {
  const isRatio = measure === "ratio";
  const show = (value: number) => isRatio ? formatRatio(value)
    : `${(100 * value).toFixed(1)} %`;
  const data = items.map((item) => ({
    ...item, text: show(item.value),
    length: isRatio ? Math.log10(item.value) : item.value,
  }));
  const lengths = data.map((item) => item.length);
  const low = Math.min(0, ...lengths);
  const high = Math.max(0, ...lengths);
  /* Room for the number at the end of a bar to the left; numbers at the
   * right have the margin. */
  const space = 0.18 * (high - low || 1);
  const domain = isRatio ? [low < 0 ? low - space : 0, high] : [0, 1];

  /* Powers of ten, where the bars reach that far. */
  const lowest = Math.ceil(low);
  const powers = Array.from({ length: Math.floor(high) - lowest + 1 },
    (_, i) => lowest + i);
  const every = Math.ceil(powers.length / MAX_POWERS);
  const wideTicks = powers.filter((power) => power % every === 0);
  /* A short range has too few powers of ten: 1, 2 and 5 times each. */
  const shortTicks = [lowest - 1, ...powers]
    .flatMap((power) => [1, 2, 5].map((step) => power + Math.log10(step)))
    .filter((tick) => tick >= domain[0] && tick <= domain[1]);
  const ticks = !isRatio ? undefined
    : powers.length > 2 ? wideTicks : shortTicks;

  return (
    <div>
      <div style={{ height: items.length * BAR_SPACE + AXIS_SPACE }}>
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical"
            margin={{ top: 0, right: LABEL_SPACE, bottom: 0, left: 0 }}>
            <XAxis {...AXIS} domain={domain} ticks={ticks} type="number"
              tickFormatter={(value: number) =>
                show(isRatio ? 10 ** value : value)} />
            <YAxis {...AXIS} dataKey="name" type="category" width={148}
              tick={{ ...AXIS.tick, fill: "var(--chart-ink)", fontSize: 12 }}
            />
            <Tooltip cursor={{ fill: "var(--chart-grid)", opacity: 0.4 }}
              isAnimationActive={false}
              content={({ active, payload }) => active && payload?.length
                ? <Tip title={payload[0].payload.name}
                  rows={[{ name: title, value: payload[0].payload.text },
                    ...payload[0].payload.details]} />
                : null} />
            {low < 0 && <ReferenceLine stroke="var(--chart-axis)" x={0} />}
            {mark !== undefined && (
              <ReferenceLine stroke="var(--chart-ink)"
                strokeDasharray="4 3" x={mark} />
            )}
            <Bar barSize={18} dataKey="length" isAnimationActive={false}
              radius={[0, 4, 4, 0]}
              className={onPick ? "cursor-pointer" : undefined}
              onClick={(bar) => onPick?.(
                (bar.payload as BarItem | undefined)?.key ?? "")}>
              {data.map((item) => (
                <Cell key={item.key} fill={item.color} />
              ))}
              {/* The outline keeps the numbers readable on top of lines. */}
              <LabelList dataKey="text" fill="var(--chart-ink)" fontSize={12}
                paintOrder="stroke" position="right" stroke="var(--card)"
                strokeWidth={4} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <DataTable
        columns={["Name", title,
          ...(items[0]?.details.map((row) => row.name) ?? [])]}
        rows={data.map((item) => [item.name, item.text,
          ...item.details.map((row) => row.value)])} />
    </div>
  );
}
