/* Tests of the code without any drawing: node --test tests/ */

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type History, type HistoryHeader, largest, spread, weightMaps,
} from "../src/components/evolution/layers.ts";
import type { Run } from "../src/lib/api.ts";
import { formatNumber, formatRatio } from "../src/lib/format.ts";
import { bestPerNetwork, merit, rank, rightMoves } from "../src/lib/runs.ts";

/*
 * Make a finished run.
 *
 * Purpose: the tests fill in only what they are about.
 *
 * Parameters:
 *   fields - fields that differ from the usual ones
 *
 * Returns: the run.
 */
function run(fields: Partial<Run>): Run {
  return { id: 1, network: "gru", task: "forecast", status: "finished",
    scores: [], moves: [], accuracy: null, samples: null, ...fields } as Run;
}

/*
 * Make a score one step ahead.
 *
 * Purpose: shared by the ranking tests.
 *
 * Parameters:
 *   rmse - error of the run; that of the baseline is 1
 *
 * Returns: the scores of a run.
 */
function scores(rmse: number) {
  return [{ horizon: 1, mae: 0, rmse, baseline_rmse: 1, direction: null,
    positions: 1 }];
}

test("ranks by improvement and keeps one run per network", () => {
  const runs = [run({ id: 1, scores: scores(0.5) }),
    run({ id: 2, scores: scores(0.1) }),
    run({ id: 3, network: "lstm", scores: scores(0.2) }),
    run({ id: 4 }), run({ id: 5, status: "failed", scores: scores(0.01) })];
  assert.deepEqual(rank(runs, 1).map((item) => item.id), [2, 3, 1]);
  assert.deepEqual(bestPerNetwork(rank(runs, 1)).map((item) => item.id),
    [2, 3]);
  assert.deepEqual(rank(runs, 50), []);
  assert.ok(Number.isFinite(merit(run({ scores: scores(0) }), 1)!));
});

test("ranks forecasts and classifiers together by their moves", () => {
  const moves = (right: number) => [
    { horizon: 1, actual: "up", predicted: "up", count: right },
    { horizon: 1, actual: "up", predicted: "none", count: 10 - right },
    { horizon: 1, actual: "down", predicted: "up", count: 10 },
    { horizon: 5, actual: "down", predicted: "down", count: 1 }];
  const runs = [run({ id: 1, moves: moves(4) }), run({ id: 3 }),
    run({ id: 2, task: "direction", moves: moves(6) })];
  assert.deepEqual(rank(runs, 1, "moves").map((item) => item.id), [2, 1]);
  assert.equal(rightMoves(runs[0], 1), 0.2);
  assert.equal(rightMoves(runs[0], 1, "up"), 0.4);
  assert.equal(rightMoves(runs[1], 1), null);
});

test("a classifier competes only at the distance it learned", () => {
  const runs = [run({ id: 1, task: "direction", accuracy: 0.6, options: {} }),
    run({ id: 2, task: "direction", accuracy: 0.7, options: { ahead: 10 } })];
  assert.deepEqual(rank(runs, 1).map((item) => item.id), [1]);
  assert.deepEqual(rank(runs, 10).map((item) => item.id), [2]);
});

test("a gate scored on 4 rows does not beat one with test samples", () => {
  const runs = [
    run({ id: 1, task: "logic", accuracy: 1, samples: 4 }),
    run({ id: 2, task: "logic", accuracy: 0.9, samples: 100 })];
  assert.deepEqual(rank(runs, 1).map((item) => item.id), [2]);
  assert.deepEqual(rank(runs.slice(0, 1), 1).map((item) => item.id), [1]);
});

test("formats numbers of every size", () => {
  assert.equal(formatNumber(0), "0");
  assert.equal(formatNumber(null), "—");
  assert.equal(formatNumber(0.00001234), "1.23e-5");
  assert.equal(formatNumber(1234.567), "1,235");
  assert.equal(formatRatio(1), "1×");
  assert.equal(formatRatio(0.99995), "1.0000×");
  assert.equal(formatRatio(8_980_000), "8.98M×");
});

test("lists the matrices of an LSTM: its gates and its output", () => {
  const header: HistoryHeader = { network: "lstm", task: "series",
    epochs: 1, layers: [1, 2, 1], recurrent: 1, gates: ["forget", "input"] };
  const gate = { input: [[1, 2]], recurrent: [[3, 4], [5, 6]],
    bias: [7, -8] };
  const snapshot = { epoch: 0, loss: 1, weights: [[], [[1], [2]]],
    biases: [[], [3]], gates: [gate, gate] };
  const maps = weightMaps(header);
  assert.deepEqual(maps.map((map) => map.name),
    ["Forget gate", "Input gate", "Hidden 1 → Output"]);
  for (const map of maps)
    assert.equal(map.matrixOf(snapshot).length, map.rows.length);
  const history: History = { header, snapshots: [snapshot] };
  assert.equal(largest(history, maps[0].matrixOf), 8);
});

test("names the taps of a dilated convolution", () => {
  const [map] = weightMaps({ network: "tcn", task: "series", epochs: 1,
    convolutions: [{ channels: 1, filters: 2, size: 3, dilation: 4 }] });
  assert.deepEqual(map.rows,
    ["channel 1, t − 8", "channel 1, t − 4", "channel 1, t", "bias"]);
});

test("counts weights per bin, ends included", () => {
  assert.deepEqual(spread([[[-1, 0, 1]]], 1, 3), [1, 1, 1]);
  assert.deepEqual(spread([[[0]]], 0, 3), [0, 0, 0]);
});
