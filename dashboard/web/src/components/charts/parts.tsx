/* Axes, tooltip and legend, so that all charts look alike. */

import type { ReactNode } from "react";

export const AXIS = {
  stroke: "var(--chart-grid)",
  tick: { fill: "var(--chart-axis)", fontSize: 11 },
  tickLine: false,
} as const;
export const GRID = { stroke: "var(--chart-grid)", vertical: false } as const;
export const CURSOR = { stroke: "var(--chart-axis)", strokeWidth: 1 };

/* A wide line lies under the others as a pale band, so that a line that
 * follows it closely does not hide it. An unlisted one is left out of the
 * legend, because the text beside the chart explains it. */
export interface Key {
  name: string;
  color: string;
  dashed?: boolean;
  wide?: boolean;
  unlisted?: boolean;
}

/*
 * Show which colour means what.
 *
 * Purpose: needed as soon as a chart has two series.
 *
 * Parameters:
 *   keys  - names and colours
 *   shape - "line" for lines, "box" for bars and slices
 */
export function Legend({ keys, shape = "line" }: {
  keys: Key[]; shape?: "line" | "box";
}) {
  return (
    <ul className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-xs">
      {keys.filter((key) => !key.unlisted).map((key) => (
        <li className="flex items-center gap-1.5 text-muted-foreground"
          key={key.name}>
          <Swatch color={key.color} dashed={key.dashed} shape={shape}
            wide={key.wide} />
          {key.name}
        </li>
      ))}
    </ul>
  );
}

/*
 * Draw a small sample of a series.
 *
 * Purpose: shared by legends, tooltips and tables.
 *
 * Parameters:
 *   color  - colour of the series
 *   dashed - whether its line is dashed
 *   wide   - whether its line is a pale band
 *   shape  - "line" or "box"
 */
export function Swatch({ color, dashed, wide, shape = "line" }: {
  color: string; dashed?: boolean; wide?: boolean; shape?: "line" | "box";
}) {
  return shape === "box" ? (
    <span aria-hidden className="size-2.5 shrink-0 rounded-[3px]"
      style={{ background: color }} />
  ) : (
    <span aria-hidden className="w-4 shrink-0"
      style={{ borderTop: `${wide ? 5 : 2}px ${dashed ? "dashed" : "solid"} `
        + color, opacity: wide ? 0.3 : 1 }}
    />
  );
}

export interface TipRow { name: string; value: ReactNode; color?: string }

/*
 * Show the values under the pointer.
 *
 * Purpose: the content of every tooltip, values first.
 *
 * Parameters:
 *   title - where the pointer is
 *   rows  - values with their names
 */
export function Tip({ title, rows }: { title: ReactNode; rows: TipRow[] }) {
  return (
    <div className="rounded-lg border bg-popover px-3 py-2 text-xs shadow-lg/5">
      <div className="mb-1 text-muted-foreground">{title}</div>
      {rows.map((row) => (
        <div className="flex items-center gap-2" key={row.name}>
          {row.color && <Swatch color={row.color} />}
          <span className="font-semibold tabular-nums">{row.value}</span>
          <span className="text-muted-foreground">{row.name}</span>
        </div>
      ))}
    </div>
  );
}
