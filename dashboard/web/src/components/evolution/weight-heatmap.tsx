/*
 * One matrix of weights as a heat map.
 *
 * Blue is positive, red negative and also struck through; the shade is the
 * size, on one scale for the whole training.
 */

import { useCallback, useMemo } from "react";

import { DataTable } from "@/components/common";
import { Canvas, type Paint } from "@/components/evolution/canvas";
import {
  type History, largest, type Snapshot, type WeightMap,
} from "@/components/evolution/layers";
import { formatNumber } from "@/lib/format";

const MIN_CELL = 5;
const MAX_CELL = 22;
const MAX_HEIGHT = 420;
/* Cells smaller than this have no room for a gap or a stroke. */
const ROOMY_CELL = 7;

/*
 * Draw one matrix of one snapshot.
 *
 * Purpose: all weights of a layer at once, where lines would be too many.
 *
 * Parameters:
 *   map      - which matrix, and the names of its rows
 *   history  - the whole history, for the scale
 *   snapshot - the moment to show
 */
export function WeightHeatmap({ map, history, snapshot }: {
  map: WeightMap; history: History; snapshot: Snapshot;
}) {
  const matrix = map.matrixOf(snapshot);
  const max = useMemo(() => largest(history, map.matrixOf), [history, map]);
  const height = Math.min(MAX_HEIGHT, matrix.length
    * Math.max(MIN_CELL, Math.min(MAX_CELL, 260 / matrix.length)));

  const draw = useCallback(({ context, width, height, color }: Paint) => {
    const up = color("positive");
    const down = color("negative");
    const ink = color("chart-ink");
    const w = width / matrix[0].length;
    const h = height / matrix.length;
    const gap = Math.min(w, h) >= ROOMY_CELL ? 1 : 0;
    matrix.forEach((row, i) => row.forEach((weight, j) => {
      context.globalAlpha = 0.06 + 0.94 * Math.abs(weight) / (max || 1);
      context.fillStyle = weight >= 0 ? up : down;
      context.fillRect(j * w, i * h, w - gap, h - gap);
      if (weight < 0 && gap) {
        context.globalAlpha = 0.45;
        context.strokeStyle = ink;
        context.lineWidth = 0.7;
        context.beginPath();
        context.moveTo(j * w + 1, (i + 1) * h - 2);
        context.lineTo((j + 1) * w - 2, i * h + 1);
        context.stroke();
      }
    }));
    context.globalAlpha = 1;
  }, [matrix, max]);

  const tipAt = (x: number, y: number, width: number, height: number) => {
    const i = Math.floor(y / height * matrix.length);
    const j = Math.floor(x / width * matrix[0].length);
    const weight = matrix[i]?.[j];
    return weight === undefined ? null
      : `${map.rows[i]} → ${map.column} ${j + 1}: ${formatNumber(weight)}`;
  };

  return (
    <figure className="min-w-0">
      <figcaption className="mb-2 flex justify-between gap-3 text-sm">
        <span className="font-medium">{map.name}</span>
        <span className="text-muted-foreground text-xs">
          {matrix.length} × {matrix[0].length}, up to ±{formatNumber(max, 3)}
        </span>
      </figcaption>
      <Canvas draw={draw} height={height} tipAt={tipAt}
        label={`Heat map of the weights ${map.name}; listed in the table`} />
      <DataTable
        columns={["From", ...matrix[0].map((_, j) =>
          `${map.column} ${j + 1}`)]}
        rows={matrix.map((row, i) =>
          [map.rows[i], ...row.map((weight) => formatNumber(weight))])} />
    </figure>
  );
}
