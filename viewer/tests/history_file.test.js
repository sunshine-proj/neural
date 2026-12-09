/*
 * Tests for js/history_file.js. Run from the viewer folder:
 *     node --test tests/
 */

const test = require("node:test");
const assert = require("node:assert");
const HistoryFile = require("../js/history_file.js");

const HEADER = {
    format: "neural-history", version: 1, network: "mlp", task: "logic",
    layers: [2, 2, 1], epochs: 10,
    inputs: [[0, 0], [1, 1]], targets: [0, 1],
};

/* A valid snapshot for HEADER; fields can be replaced through `changes`. */
function snapshot(epoch, changes = {}) {
    return {
        epoch, loss: 0.25, accuracy: 0.5,
        weights: [[[0.1, -0.2], [0.3, 0.4]], [[0.5], [-0.6]]],
        biases: [[0, 0], [0.1]], outputs: [0.4, 0.6], ...changes,
    };
}

/* Join records into the text of a history file. */
function file(...records) {
    return records.map((record) => JSON.stringify(record)).join("\n") + "\n";
}

test("reads a valid file and finds the largest weight and bias", () => {
    const result = HistoryFile.parse(file(HEADER, snapshot(0), snapshot(10,
        { biases: [[0, 0], [-0.9]] })));
    assert.strictEqual(result.snapshots.length, 2);
    assert.strictEqual(result.maxWeight, 0.6);
    assert.strictEqual(result.maxBias, 0.9);
});

test("accepts null loss for a snapshot that diverged", () => {
    HistoryFile.parse(file(HEADER, snapshot(0, { loss: null })));
});

test("rejects an empty file", () => {
    assert.throws(() => HistoryFile.parse(""), /empty/);
});

test("rejects a file without snapshots", () => {
    assert.throws(() => HistoryFile.parse(file(HEADER)), /no snapshots/);
});

test("rejects another format and names the line", () => {
    assert.throws(() => HistoryFile.parse(file({ a: 1 })),
                  /line 1: not a history file/);
});

test("rejects a newer version", () => {
    assert.throws(() => HistoryFile.parse(file({ ...HEADER, version: 2 })),
                  /unsupported version 2/);
});

test("rejects invalid JSON on its line", () => {
    const text = file(HEADER) + "{oops\n";
    assert.throws(() => HistoryFile.parse(text), /line 2: not valid JSON/);
});

test("rejects weights that do not fit the layers", () => {
    const bad = snapshot(0, { weights: [[[1, 2]], [[1], [2]]] });
    assert.throws(() => HistoryFile.parse(file(HEADER, bad)),
                  /line 2: weights\[0\] must have 2 rows/);
});

test("rejects NaN weights with a hint", () => {
    const bad = snapshot(0, { weights: [[[null, 0], [0, 0]], [[0], [0]]] });
    assert.throws(() => HistoryFile.parse(file(HEADER, bad)), /diverge/);
});

test("rejects outputs that do not match the inputs", () => {
    assert.throws(
        () => HistoryFile.parse(file(HEADER, snapshot(0, { outputs: [1] }))),
        /outputs must be a list of 2 numbers/);
});
