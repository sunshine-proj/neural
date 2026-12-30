/* A ring that shows how a whole is divided. */

import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";

import { Swatch, Tip } from "@/components/charts/parts";

const FULL_TURN = 360;

export interface Slice { name: string; value: number; color: string }

/*
 * Draw a ring with its parts listed beside it.
 *
 * Purpose: runs and training time per kind of network, classes per kind.
 * The list gives every number as text, so no table is needed.
 *
 * Parameters:
 *   slices - the parts; those of size 0 are left out of the ring
 *   center - text for the middle: the total
 *   note   - what the total counts
 *   show   - turns a size into text
 */
export function PiePanel({ slices, center, note, show = String }: {
  slices: Slice[]; center: string; note: string;
  show?: (value: number) => string;
}) {
  const parts = slices.filter((slice) => slice.value > 0);
  const total = parts.reduce((sum, slice) => sum + slice.value, 0);
  const share = (value: number) => `${Math.round(100 * value / total)} %`;

  return (
    <div className="flex flex-wrap items-center gap-6">
      <div className="relative size-40 shrink-0">
        <ResponsiveContainer>
          <PieChart>
            <Tooltip isAnimationActive={false} wrapperStyle={{ zIndex: 1 }}
              content={({ active, payload }) => active && payload?.length
                ? <Tip title={payload[0].name} rows={[
                  { name: share(Number(payload[0].value)),
                    value: show(Number(payload[0].value)) }]} />
                : null} />
            <Pie data={parts} dataKey="value" nameKey="name"
              cornerRadius={4} endAngle={90 - FULL_TURN} innerRadius="68%"
              isAnimationActive={false} outerRadius="100%"
              paddingAngle={parts.length > 1 ? 2 : 0} startAngle={90}
              stroke="none">
              {parts.map((slice) => (
                <Cell key={slice.name} fill={slice.color} />
              ))}
            </Pie>
          </PieChart>
        </ResponsiveContainer>
        <div className="pointer-events-none absolute inset-0 flex flex-col
          items-center justify-center text-center">
          <span className="font-semibold text-base">{center}</span>
          <span className="text-muted-foreground text-xs">{note}</span>
        </div>
      </div>
      <ul className="min-w-40 flex-1 space-y-2 text-sm">
        {parts.map((slice) => (
          <li className="flex items-center gap-2" key={slice.name}>
            <Swatch color={slice.color} shape="box" />
            <span className="min-w-0 flex-1 truncate">{slice.name}</span>
            <span className="tabular-nums">{show(slice.value)}</span>
            <span className="w-10 text-right text-muted-foreground
              tabular-nums">{share(slice.value)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
