/*
 * The network as neurons and connections.
 *
 * Like the drawing in ../../../../../viewer: the width of a line is the size
 * of a weight, solid blue is positive, dashed red negative, and the shade of
 * a neuron is its bias.
 */

import { useCallback, useMemo } from "react";

import { Canvas, type Paint } from "@/components/evolution/canvas";
import {
  type History, largest, layerName, type Snapshot,
} from "@/components/evolution/layers";
import { formatNumber } from "@/lib/format";

const MARGIN_X = 56;
const MARGIN_TOP = 20;
const LABEL_SPACE = 36;
const MAX_SPACING = 48;
const MIN_HEIGHT = 260;
const MAX_HEIGHT = 560;
const MAX_RADIUS = 13;
const MAX_LINE = 5;
const MIN_WIDEST = 1.6;
/* More lines between two layers would hide each other. */
export const MAX_LINES = 160;
/* Distance in pixels at which a line counts as under the pointer. */
const REACH = 5;

interface Place { x: number; y: number }

/*
 * Work out where the neurons are.
 *
 * Purpose: shared by drawing and pointing.
 *
 * Parameters:
 *   layers - neurons per layer
 *   width  - width of the drawing
 *   height - height of the drawing
 *
 * Returns: the places per layer, and the radius of a neuron.
 */
function arrange(layers: number[], width: number, height: number) {
  const space = height - MARGIN_TOP - LABEL_SPACE;
  const spacing = Math.min(MAX_SPACING, space / Math.max(...layers));
  const places: Place[][] = layers.map((count, l) =>
    Array.from({ length: count }, (_, i) => ({
      x: MARGIN_X + (width - 2 * MARGIN_X) * l / (layers.length - 1),
      y: MARGIN_TOP + space / 2 + (i - (count - 1) / 2) * spacing,
    })));
  return { places, radius: Math.min(MAX_RADIUS, 0.36 * spacing) };
}

interface Connection { from: number; to: number; weight: number }

/*
 * Choose the connections between two layers that are drawn.
 *
 * Purpose: wide layers have thousands; only the strongest tell something.
 *
 * Parameters:
 *   matrix - weights from every neuron of one layer to those of the next
 *
 * Returns: at most MAX_LINES connections, the weakest first, so that the
 * strong ones are drawn on top.
 */
function strongest(matrix: number[][]): Connection[] {
  return matrix
    .flatMap((row, from) => row.map((weight, to) => ({ from, to, weight })))
    .sort((a, b) => Math.abs(a.weight) - Math.abs(b.weight))
    .slice(-MAX_LINES);
}

/*
 * Measure how far a point is from a line between two neurons.
 *
 * Purpose: find the connection under the pointer.
 *
 * Parameters:
 *   x, y - the point
 *   a, b - ends of the line
 *
 * Returns: the distance in pixels.
 */
function distance(x: number, y: number, a: Place, b: Place): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const along = ((x - a.x) * dx + (y - a.y) * dy) / (dx * dx + dy * dy);
  const t = Math.max(0, Math.min(1, along));
  return Math.hypot(x - a.x - t * dx, y - a.y - t * dy);
}

/*
 * Draw the network of one snapshot.
 *
 * Purpose: watch connections grow, fade and change sign.
 *
 * Parameters:
 *   history  - the whole history, for the scales
 *   snapshot - the moment to show
 */
export function NetworkDiagram({ history, snapshot }: {
  history: History; snapshot: Snapshot;
}) {
  const { header } = history;
  const layers = header.layers!;
  /* The weights into an LSTM or GRU are in its gates, not in a matrix. */
  const gated = header.gates ? header.recurrent! : -1;
  /* A scale per pair of layers: one large layer must not hide the rest. */
  const maxWeights = useMemo(() => layers.slice(1).map((_, l) =>
    largest(history, (item) => item.weights![l])), [history, layers]);
  const lines = useMemo(() => layers.slice(1).map((_, l) =>
    l + 1 === gated ? [] : strongest(snapshot.weights![l])),
  [layers, gated, snapshot]);
  const maxBias = useMemo(() => largest(history,
    (item) => item.biases!), [history]);

  const draw = useCallback(({ context, width, height, color }: Paint) => {
    const { places, radius } = arrange(layers, width, height);
    const colors = { up: color("positive"), down: color("negative"),
      grid: color("chart-grid"), axis: color("chart-axis"),
      surface: color("chart-surface") };

    /* Draw a line between two neurons in the current style. */
    const connect = (a: Place, b: Place) => {
      context.beginPath();
      context.moveTo(a.x, a.y);
      context.lineTo(b.x, b.y);
      context.stroke();
    };

    if (gated > 0) {
      context.strokeStyle = colors.grid;
      for (const a of places[gated - 1])
        for (const b of places[gated]) connect(a, b);
    }
    /* Small neurons need thin lines. */
    const widest = Math.max(MIN_WIDEST, MAX_LINE * radius / MAX_RADIUS);
    lines.forEach((connections, l) => {
      for (const { from, to, weight } of connections) {
        const strength = Math.abs(weight) / (maxWeights[l] || 1);
        context.strokeStyle = weight >= 0 ? colors.up : colors.down;
        context.globalAlpha = 0.1 + 0.9 * strength;
        context.lineWidth = 0.4 + widest * strength;
        context.setLineDash(weight < 0 ? [6, 4] : []);
        connect(places[l][from], places[l + 1][to]);
      }
    });

    context.setLineDash([]);
    places.forEach((column, l) => column.forEach(({ x, y }, j) => {
      const bias = l === 0 || l === gated ? null : snapshot.biases![l - 1][j];
      context.beginPath();
      context.arc(x, y, radius, 0, 2 * Math.PI);
      context.globalAlpha = 1;
      context.fillStyle = colors.surface;
      context.fill();
      if (bias !== null) {
        context.globalAlpha = 0.1 + 0.9 * Math.abs(bias) / (maxBias || 1);
        context.fillStyle = bias >= 0 ? colors.up : colors.down;
        context.fill();
      }
      context.globalAlpha = 1;
      context.lineWidth = 1.5;
      context.strokeStyle = bias === null ? colors.axis
        : bias >= 0 ? colors.up : colors.down;
      context.setLineDash(bias !== null && bias < 0 ? [3, 2] : []);
      context.stroke();
      context.setLineDash([]);
    }));

    context.fillStyle = colors.axis;
    context.font = "12px 'Inter Variable', sans-serif";
    context.textAlign = "center";
    layers.forEach((count, l) => context.fillText(
      `${layerName(layers, l)} (${count})`, places[l][0].x, height - 10));
  }, [layers, gated, snapshot, lines, maxWeights, maxBias]);

  const tipAt = (x: number, y: number, width: number, height: number) => {
    const { places, radius } = arrange(layers, width, height);
    for (let l = 0; l < layers.length; l++)
      for (let j = 0; j < layers[l]; j++) {
        const place = places[l][j];
        if (Math.hypot(x - place.x, y - place.y) > radius + 2) continue;
        const name = `${layerName(layers, l)}, neuron ${j + 1}`;
        return l === 0 || l === gated ? name
          : `${name}: bias ${formatNumber(snapshot.biases![l - 1][j])}`;
      }
    const l = Math.floor((x - MARGIN_X) / (width - 2 * MARGIN_X)
      * (layers.length - 1));
    if (l < 0 || l + 1 >= layers.length || l + 1 === gated) return null;
    let best = { reach: REACH, text: null as string | null };
    for (const { from, to, weight } of lines[l]) {
      const reach = distance(x, y, places[l][from], places[l + 1][to]);
      if (reach < best.reach)
        best = { reach, text: `${layerName(layers, l)} ${from + 1} → `
          + `${layerName(layers, l + 1)} ${to + 1}: weight `
          + formatNumber(weight) };
    }
    return best.text;
  };

  return (
    <Canvas draw={draw} tipAt={tipAt}
      height={Math.min(MAX_HEIGHT, Math.max(MIN_HEIGHT, MARGIN_TOP
        + LABEL_SPACE + MAX_SPACING * Math.max(...layers)))}
      label={`Network with layers of ${layers.join(", ")} neurons at epoch `
        + `${snapshot.epoch}. The weights are listed in the heat maps.`} />
  );
}
