/*
 * Reading training history files.
 *
 * A history file is JSON Lines written by the networks (see ../AGENTS.md):
 * a header line, then one snapshot per line. This module checks the file
 * carefully, because a wrong file should produce a message that says what
 * is wrong and on which line, not a blank page.
 */

const HistoryFile = (() => {
    const FORMAT = "neural-history";
    const VERSION = 1;

    /*
     * Throw an error that names the line of the file.
     *
     * Purpose: one place that formats every problem the same way.
     *
     * Parameters:
     *   lineNumber - 1-based line of the file
     *   message    - what is wrong
     */
    function fail(lineNumber, message) {
        throw new Error(`line ${lineNumber}: ${message}`);
    }

    /*
     * Tell whether a value is a finite number.
     *
     * Purpose: JSON null stands for NaN in these files, so typeof alone is
     * not enough.
     *
     * Parameters:
     *   value - anything
     *
     * Returns: true for numbers that are not NaN or infinite.
     */
    function isNumber(value) {
        return typeof value === "number" && Number.isFinite(value);
    }

    /*
     * Check that a value is a list of finite numbers of a given length.
     *
     * Purpose: shared by the weights, biases and outputs checks.
     *
     * Parameters:
     *   values     - the value to check
     *   length     - required number of elements
     *   name       - field name for the message
     *   lineNumber - line of the file
     */
    function checkNumbers(values, length, name, lineNumber) {
        if (!Array.isArray(values) || values.length !== length)
            fail(lineNumber, `${name} must be a list of ${length} numbers`);
        if (!values.every(isNumber))
            fail(lineNumber, `${name} has a value that is not a number ` +
                 "(did training diverge?)");
    }

    /*
     * Check the first line of a history file.
     *
     * Purpose: refuse files from another tool or a newer format version.
     *
     * Parameters:
     *   header     - parsed first line
     *   lineNumber - line of the file
     */
    function checkHeader(header, lineNumber) {
        if (header === null || typeof header !== "object" ||
            header.format !== FORMAT)
            fail(lineNumber, `not a history file (format must be "${FORMAT}")`);
        if (header.version !== VERSION)
            fail(lineNumber, `unsupported version ${header.version}; ` +
                 `this viewer reads version ${VERSION}`);

        const layers = header.layers;
        if (!Array.isArray(layers) || layers.length < 2 ||
            !layers.every((n) => Number.isInteger(n) && n >= 1))
            fail(lineNumber, "layers must list the neuron count of 2 or " +
                 "more layers");
        if (!Number.isInteger(header.epochs) || header.epochs < 1)
            fail(lineNumber, "epochs must be a whole number of at least 1");
        if (header.inputs !== undefined) {
            const rows = header.inputs;
            if (!Array.isArray(rows) || !Array.isArray(header.targets) ||
                rows.length !== header.targets.length)
                fail(lineNumber, "inputs and targets must be lists of the " +
                     "same length");
            rows.forEach((row) =>
                checkNumbers(row, layers[0], "inputs row", lineNumber));
            checkNumbers(header.targets, rows.length, "targets", lineNumber);
        }
    }

    /*
     * Check one snapshot line against the header.
     *
     * Purpose: make sure the viewer can draw it without further checks.
     *
     * Parameters:
     *   snapshot   - parsed line
     *   header     - the file's header
     *   lineNumber - line of the file
     */
    function checkSnapshot(snapshot, header, lineNumber) {
        const layers = header.layers;
        const links = layers.length - 1;

        if (snapshot === null || typeof snapshot !== "object" ||
            !isNumber(snapshot.epoch))
            fail(lineNumber, "a snapshot needs a numeric epoch");
        for (const name of ["loss", "accuracy"]) {
            const value = snapshot[name];
            if (value !== null && value !== undefined && !isNumber(value))
                fail(lineNumber, `${name} must be a number or null`);
        }
        if (!Array.isArray(snapshot.weights) ||
            snapshot.weights.length !== links ||
            !Array.isArray(snapshot.biases) ||
            snapshot.biases.length !== links)
            fail(lineNumber, `weights and biases must have ${links} layers`);

        for (let l = 0; l < links; l++) {
            const matrix = snapshot.weights[l];
            if (!Array.isArray(matrix) || matrix.length !== layers[l])
                fail(lineNumber, `weights[${l}] must have ${layers[l]} rows`);
            matrix.forEach((row) => checkNumbers(
                row, layers[l + 1], `weights[${l}] row`, lineNumber));
            checkNumbers(snapshot.biases[l], layers[l + 1],
                         `biases[${l}]`, lineNumber);
        }
        if (snapshot.outputs !== undefined)
            checkNumbers(snapshot.outputs, (header.inputs || []).length,
                         "outputs", lineNumber);
    }

    /*
     * Largest absolute value in a nested list of numbers.
     *
     * Purpose: the viewer scales line widths and shades by the largest value
     * seen in the whole file, so changes between snapshots stay visible.
     *
     * Parameters:
     *   values - number or nested lists of numbers
     *
     * Returns: the largest absolute value, 0 for an empty list.
     */
    function largest(values) {
        if (!Array.isArray(values))
            return Math.abs(values);
        return values.reduce((max, item) => Math.max(max, largest(item)), 0);
    }

    /*
     * Read and check the text of a history file.
     *
     * Purpose: the only entry point the rest of the viewer uses.
     *
     * Parameters:
     *   text - whole file content
     *
     * Returns: {header, snapshots, maxWeight, maxBias}; throws an Error
     * whose message names the problem and its line.
     */
    function parse(text) {
        const header = { value: null };
        const snapshots = [];
        let maxWeight = 0;
        let maxBias = 0;

        text.split("\n").forEach((line, index) => {
            const lineNumber = index + 1;
            if (!line.trim())
                return;

            let record;
            try {
                record = JSON.parse(line);
            } catch (error) {
                fail(lineNumber, "not valid JSON");
            }
            if (header.value === null) {
                checkHeader(record, lineNumber);
                header.value = record;
                return;
            }
            checkSnapshot(record, header.value, lineNumber);
            maxWeight = Math.max(maxWeight, largest(record.weights));
            maxBias = Math.max(maxBias, largest(record.biases));
            snapshots.push(record);
        });

        if (header.value === null)
            throw new Error("the file is empty");
        if (snapshots.length === 0)
            throw new Error("the file has a header but no snapshots");
        return { header: header.value, snapshots, maxWeight, maxBias };
    }

    return { parse };
})();

if (typeof module !== "undefined")
    module.exports = HistoryFile;
