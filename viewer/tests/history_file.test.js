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

/* A header and snapshot for a network with two outputs. */
const TWO_OUTPUT_HEADER = {
    ...HEADER, layers: [2, 2, 2], targets: [[0, 1], [1, 0]],
};

function twoOutputSnapshot(epoch, changes = {}) {
    return snapshot(epoch, {
        weights: [[[0.1, -0.2], [0.3, 0.4]], [[0.5, 0.1], [-0.6, 0.2]]],
        biases: [[0, 0], [0.1, 0.2]], outputs: [[0.4, 0.6], [0.7, 0.3]],
        ...changes,
    });
}

test("accepts a list of targets and outputs per row for two outputs", () => {
    const result = HistoryFile.parse(
        file(TWO_OUTPUT_HEADER, twoOutputSnapshot(0)));
    assert.strictEqual(result.snapshots.length, 1);
});

test("rejects targets that are not a list per row for two outputs", () => {
    assert.throws(
        () => HistoryFile.parse(file(
            { ...TWO_OUTPUT_HEADER, targets: [0, 1] }, twoOutputSnapshot(0))),
        /line 1: targets row must be a list of 2 numbers/);
});

test("rejects outputs of the wrong length for two outputs", () => {
    assert.throws(
        () => HistoryFile.parse(file(
            TWO_OUTPUT_HEADER,
            twoOutputSnapshot(0, { outputs: [[0.4], [0.7, 0.3]] }))),
        /line 2: outputs row must be a list of 2 numbers/);
});

/* A header and snapshot for a network with a recurrent hidden layer. */
const RECURRENT_HEADER = {
    format: "neural-history", version: 1, network: "rnn", task: "series",
    layers: [1, 2, 1], epochs: 3, recurrent: 1,
};

function recurrentSnapshot(epoch, changes = {}) {
    return {
        epoch, loss: 0.5,
        weights: [[[0.1, -0.2]], [[0.3], [0.4]]],
        biases: [[0, 0], [0.1]],
        recurrent: [[0.5, -0.7], [0.2, 0.1]], ...changes,
    };
}

test("reads recurrent weights and a file without accuracy", () => {
    const result = HistoryFile.parse(
        file(RECURRENT_HEADER, recurrentSnapshot(0)));
    assert.strictEqual(result.maxRecurrent, 0.7);
    assert.strictEqual(result.hasAccuracy, false);
});

test("rejects a recurrent layer that is not a hidden layer", () => {
    assert.throws(
        () => HistoryFile.parse(file(
            { ...RECURRENT_HEADER, recurrent: 2 }, recurrentSnapshot(0))),
        /line 1: recurrent must be the number of a hidden layer/);
});

test("rejects a snapshot without the recurrent weights", () => {
    assert.throws(
        () => HistoryFile.parse(file(
            RECURRENT_HEADER, recurrentSnapshot(0, { recurrent: undefined }))),
        /line 2: recurrent must have 2 rows/);
});

test("rejects recurrent weights of the wrong size", () => {
    assert.throws(
        () => HistoryFile.parse(file(
            RECURRENT_HEADER, recurrentSnapshot(0, { recurrent: [[1, 2], [3]] }))),
        /line 2: recurrent row must be a list of 2 numbers/);
});

/* A header and snapshot for a gated layer: 1 input, 2 units, 2 gates. */
const GATED_HEADER = {
    ...RECURRENT_HEADER, network: "gru", recurrent: 1,
    gates: ["reset", "update"],
};

function gate(value) {
    return {
        input: [[value, value]], recurrent: [[0.1, 0.2], [0.3, -0.4]],
        bias: [0, value],
    };
}

function gatedSnapshot(epoch, changes = {}) {
    return {
        epoch, loss: 0.5, weights: [[], [[0.3], [0.4]]],
        biases: [[], [0.1]], gates: [gate(0.5), gate(-0.9)], ...changes,
    };
}

test("reads gates and scales by the largest gate weight", () => {
    const result = HistoryFile.parse(file(GATED_HEADER, gatedSnapshot(0)));
    assert.strictEqual(result.maxRecurrent, 0.9);
});

test("joins a gate into one grid with the bias as the last row", () => {
    const grid = HistoryFile.stackGate(gate(0.5));
    assert.deepStrictEqual(grid, [[0.5, 0.5], [0.1, 0.2], [0.3, -0.4],
                                  [0, 0.5]]);
});

test("rejects gates without a recurrent layer", () => {
    const { recurrent, ...header } = GATED_HEADER;
    assert.throws(
        () => HistoryFile.parse(file(header, gatedSnapshot(0))),
        /line 1: gates need a recurrent layer/);
});

test("rejects duplicate gate names", () => {
    assert.throws(
        () => HistoryFile.parse(file(
            { ...GATED_HEADER, gates: ["a", "a"] }, gatedSnapshot(0))),
        /line 1: gates must list distinct gate names/);
});

test("rejects a snapshot with the wrong number of gates", () => {
    assert.throws(
        () => HistoryFile.parse(file(
            GATED_HEADER, gatedSnapshot(0, { gates: [gate(0.5)] }))),
        /line 2: gates must have 2 entries/);
});

test("rejects a gate with a bias of the wrong size", () => {
    assert.throws(
        () => HistoryFile.parse(file(GATED_HEADER, gatedSnapshot(0, {
            gates: [gate(0.5), { ...gate(0.5), bias: [1] }] }))),
        /line 2: gates\[1\] bias must be a list of 2 numbers/);
});

test("rejects weights into a gated layer that are not empty", () => {
    assert.throws(
        () => HistoryFile.parse(file(GATED_HEADER, gatedSnapshot(0, {
            weights: [[[0.1, 0.2]], [[0.3], [0.4]]] }))),
        /line 2: weights\[0\] and biases\[0\] must be empty/);
});

test("refuses gated layers too large to draw", () => {
    assert.throws(
        () => HistoryFile.parse(file({
            ...GATED_HEADER, layers: [1, 65, 1] }, gatedSnapshot(0))),
        /line 1: the viewer draws gates for at most 64 units/);
});

/* An image network with one layer of 2 filters that read 1 channel, 2 x 2. */
const IMAGE_HEADER = {
    format: "neural-history", version: 1, network: "cnn", task: "images",
    epochs: 4, convolutions: [{ channels: 1, filters: 2, size: 2 }],
};

/* A valid snapshot for IMAGE_HEADER; `changes` replaces fields. */
function imageSnapshot(epoch, changes = {}) {
    return {
        epoch, loss: 1.1, accuracy: 0.4,
        validation_loss: 1.2, validation_accuracy: 0.3,
        convolutions: [{
            weights: [[0.1, -0.2], [0.3, 0.4], [0.5, -0.6], [0.7, 0.8]],
            biases: [0.05, -0.9],
        }], ...changes,
    };
}

test("reads an image network and scales each layer by its largest value",
     () => {
    const result = HistoryFile.parse(file(IMAGE_HEADER, imageSnapshot(0)));
    assert.deepStrictEqual(result.maxFilters, [0.9]);
    assert.strictEqual(result.hasValidation, true);
    assert.strictEqual(result.hasValidationAccuracy, true);
    assert.strictEqual(result.hasAccuracy, true);
});

test("an image file without validation scores has none to show", () => {
    const { validation_loss, validation_accuracy, ...scores } =
        imageSnapshot(0);
    const result = HistoryFile.parse(file(IMAGE_HEADER, scores));
    assert.strictEqual(result.hasValidation, false);
});

test("rejects an image header without convolution layers", () => {
    const { convolutions, ...header } = IMAGE_HEADER;
    assert.throws(() => HistoryFile.parse(file(header, imageSnapshot(0))),
                  /line 1: convolutions must list layers/);
});

test("rejects a convolution layer that does not read the one before", () => {
    const header = { ...IMAGE_HEADER, convolutions: [
        { channels: 1, filters: 2, size: 2 },
        { channels: 3, filters: 2, size: 2 }] };
    assert.throws(() => HistoryFile.parse(file(header, imageSnapshot(0))),
                  /line 1: convolutions\[1\] reads 3 channels/);
});

test("refuses filters too many to draw", () => {
    const header = { ...IMAGE_HEADER, convolutions: [
        { channels: 100, filters: 100, size: 3 }] };
    assert.throws(() => HistoryFile.parse(file(header, imageSnapshot(0))),
                  /line 1: the viewer draws at most 20000 filter weights/);
});

test("rejects a snapshot with the wrong number of filter rows", () => {
    assert.throws(
        () => HistoryFile.parse(file(IMAGE_HEADER, imageSnapshot(0, {
            convolutions: [{ weights: [[1, 2]], biases: [0, 0] }] }))),
        /line 2: convolutions\[0\]\.weights must have 4 rows/);
});

test("rejects filter biases of the wrong size", () => {
    assert.throws(
        () => HistoryFile.parse(file(IMAGE_HEADER, imageSnapshot(0, {
            convolutions: [{ weights: imageSnapshot(0).convolutions[0]
                .weights, biases: [1] }] }))),
        /line 2: convolutions\[0\]\.biases must be a list of 2 numbers/);
});

test("rejects a validation loss that is not a number", () => {
    assert.throws(
        () => HistoryFile.parse(file(IMAGE_HEADER, imageSnapshot(0, {
            validation_loss: "high" }))),
        /line 2: validation_loss must be a number or null/);
});

/* A temporal convolutional network on a series: a layer of 2 filters that
 * read 1 channel with 1 tap, then 2 filters of 2 taps, dilation 2. */
const SERIES_CONV_HEADER = {
    format: "neural-history", version: 1, network: "tcn_optimized",
    task: "series", epochs: 3, convolutions: [
        { channels: 1, filters: 2, size: 1 },
        { channels: 2, filters: 2, size: 2, dilation: 2 }],
};

/* A valid snapshot for SERIES_CONV_HEADER; `changes` replaces fields. */
function seriesConvSnapshot(epoch, changes = {}) {
    return {
        epoch, loss: 0.3, validation_loss: 0.4,
        convolutions: [
            { weights: [[0.1, -0.2]], biases: [0, 0.1] },
            { weights: [[0.1, 0.2], [0.3, -0.7], [0.5, 0.6], [0.2, 0.1]],
              biases: [0, 0] }],
        ...changes,
    };
}

test("reads convolutions along time, channels x taps rows per filter",
     () => {
    const result = HistoryFile.parse(
        file(SERIES_CONV_HEADER, seriesConvSnapshot(0)));
    assert.deepStrictEqual(result.maxFilters, [0.2, 0.7]);
    assert.strictEqual(result.hasValidation, true);
    assert.strictEqual(result.hasValidationAccuracy, false);
    assert.strictEqual(result.hasAccuracy, false);
    assert.strictEqual(HistoryFile.isTimeConvolution(SERIES_CONV_HEADER),
                       true);
    assert.strictEqual(HistoryFile.isTimeConvolution(IMAGE_HEADER), false);
});

test("rejects filters along time with the row count of an image", () => {
    const rows = [[1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1],
                  [1, 1]];
    assert.throws(
        () => HistoryFile.parse(file(SERIES_CONV_HEADER, seriesConvSnapshot(
            0, { convolutions: [seriesConvSnapshot(0).convolutions[0],
                                { weights: rows, biases: [0, 0] }] }))),
        /line 2: convolutions\[1\]\.weights must have 4 rows/);
});

test("rejects a dilation that is not a whole number", () => {
    const header = { ...SERIES_CONV_HEADER, convolutions: [
        { channels: 1, filters: 2, size: 2, dilation: 0.5 }] };
    assert.throws(() => HistoryFile.parse(file(header, seriesConvSnapshot(0))),
                  /line 1: convolutions\[0\]\.dilation must be a whole/);
});

test("rejects a dilation in an image network", () => {
    const header = { ...IMAGE_HEADER, convolutions: [
        { channels: 1, filters: 2, size: 2, dilation: 2 }] };
    assert.throws(() => HistoryFile.parse(file(header, imageSnapshot(0))),
                  /only along time/);
});
