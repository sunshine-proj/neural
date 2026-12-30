/*
 * Reading the weights out of a training history.
 *
 * The file format is described in AGENTS.md at the top of the repository.
 * A history is turned into matrices, each with named rows, so that the
 * drawings do not need to know about the kinds of network.
 */

export type Matrix = number[][];

export interface HistoryHeader {
  network: string;
  task: string;
  activation?: string;
  epochs: number;
  layers?: number[];
  convolutions?: {
    channels: number; filters: number; size: number; dilation?: number;
  }[];
  recurrent?: number;
  gates?: string[];
  inputs?: number[][];
  targets?: (number | number[])[];
}

export interface Snapshot {
  epoch: number;
  loss: number | null;
  accuracy?: number | null;
  validation_loss?: number | null;
  validation_accuracy?: number | null;
  weights?: Matrix[];
  biases?: number[][];
  recurrent?: Matrix;
  gates?: { input: Matrix; recurrent: Matrix; bias: number[] }[];
  convolutions?: { weights: Matrix; biases: number[] }[];
  outputs?: (number | number[])[];
}

export interface History { header: HistoryHeader; snapshots: Snapshot[] }

export interface WeightMap {
  name: string;
  /* Names of the rows: where a weight comes from. */
  rows: string[];
  /* What a column is, such as "neuron". */
  column: string;
  matrixOf: (snapshot: Snapshot) => Matrix;
}

/*
 * Name things that are numbered.
 *
 * Purpose: labels of rows.
 *
 * Parameters:
 *   count - how many
 *   name  - turns a number, from 1, into a name
 *
 * Returns: the names.
 */
function numbered(count: number, name: (i: number) => string): string[] {
  return Array.from({ length: count }, (_, i) => name(i + 1));
}

/*
 * Name the values one filter along time reads.
 *
 * Purpose: a filter has `size` taps, the last at the current step t.
 *
 * Parameters:
 *   layer - entry of header.convolutions
 *
 * Returns: names such as "channel 2, t − 4", channel by channel.
 */
function tapNames(
  layer: NonNullable<HistoryHeader["convolutions"]>[number],
): string[] {
  const taps = numbered(layer.size, (tap) => {
    const back = (layer.size - tap) * (layer.dilation ?? 1);
    return back ? `t − ${back}` : "t";
  });
  return numbered(layer.channels, (channel) => `channel ${channel}`)
    .flatMap((channel) => taps.map((tap) => `${channel}, ${tap}`));
}

/*
 * List all matrices of weights of a network.
 *
 * Purpose: the heat maps. Biases are the last row of each.
 *
 * Parameters:
 *   header - header of the history
 *
 * Returns: the matrices with their names.
 */
export function weightMaps(header: HistoryHeader): WeightMap[] {
  if (header.convolutions)
    return header.convolutions.map((layer, k) => ({
      name: `Layer ${k + 1}: ${layer.filters} filters, ${layer.size} `
        + (layer.size === 1 ? "tap" : "taps")
        + ((layer.dilation ?? 1) > 1 ? `, dilation ${layer.dilation}` : ""),
      rows: [...tapNames(layer), "bias"],
      column: "filter",
      matrixOf: (snapshot) => {
        const { weights, biases } = snapshot.convolutions![k];
        return [...weights, biases];
      },
    }));

  const layers = header.layers ?? [];
  const maps: WeightMap[] = [];
  const state = header.recurrent;
  for (let l = 0; l + 1 < layers.length; l++) {
    /* The weights into a gated layer are in its gates. */
    if (header.gates && l + 1 === state) {
      header.gates.forEach((gate, k) => maps.push({
        name: `${gate[0].toUpperCase()}${gate.slice(1)} gate`,
        rows: [...numbered(layers[l], (i) => `input ${i}`),
          ...numbered(layers[l + 1], (i) => `unit ${i}, step before`),
          "bias"],
        column: "unit",
        matrixOf: (snapshot) => {
          const { input, recurrent, bias } = snapshot.gates![k];
          return [...input, ...recurrent, bias];
        },
      }));
      continue;
    }
    maps.push({
      name: `${layerName(layers, l)} → ${layerName(layers, l + 1)}`,
      rows: [...numbered(layers[l], (i) => `neuron ${i}`), "bias"],
      column: "neuron",
      matrixOf: (snapshot) =>
        [...snapshot.weights![l], snapshot.biases![l]],
    });
  }
  if (state !== undefined && !header.gates)
    maps.push({
      name: "Recurrent weights",
      rows: numbered(layers[state], (i) => `unit ${i}, step before`),
      column: "unit",
      matrixOf: (snapshot) => snapshot.recurrent!,
    });
  return maps;
}

/*
 * Name a layer.
 *
 * Purpose: labels of the diagram and the heat maps.
 *
 * Parameters:
 *   layers - neurons per layer
 *   layer  - number of the layer, from 0
 *
 * Returns: "Input", "Hidden 1", ... or "Output".
 */
export function layerName(layers: number[], layer: number): string {
  if (layer === 0) return "Input";
  return layer === layers.length - 1 ? "Output" : `Hidden ${layer}`;
}

/*
 * Find the largest absolute value of a matrix over the whole training.
 *
 * Purpose: one scale for all epochs, so that growth can be seen.
 *
 * Parameters:
 *   history  - the history
 *   matrixOf - finds the matrix in a snapshot
 *
 * Returns: the largest absolute value.
 */
export function largest(
  history: History, matrixOf: (snapshot: Snapshot) => Matrix,
): number {
  let max = 0;
  for (const snapshot of history.snapshots)
    for (const row of matrixOf(snapshot))
      for (const value of row) max = Math.max(max, Math.abs(value));
  return max;
}

/*
 * Count how many values fall into each of equally wide bins.
 *
 * Purpose: the chart of how the weights are spread.
 *
 * Parameters:
 *   matrices - the values
 *   limit    - the bins reach from -limit to limit
 *   bins     - number of bins
 *
 * Returns: the counts, lowest bin first.
 */
export function spread(
  matrices: Matrix[], limit: number, bins: number,
): number[] {
  const counts = new Array<number>(bins).fill(0);
  if (limit === 0) return counts;
  for (const matrix of matrices)
    for (const row of matrix)
      for (const value of row) {
        const place = Math.floor((value / limit + 1) / 2 * bins);
        counts[Math.min(bins - 1, Math.max(0, place))]++;
      }
  return counts;
}
