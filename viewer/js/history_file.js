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
    /* Gate grids are drawn cell by cell, so larger layers are refused. */
    const MAX_GATED_UNITS = 64;
    /* Filters are drawn the same way, so they have a limit too. */
    const MAX_FILTER_WEIGHTS = 20000;
    /* Numbers every snapshot may have, each a number or null. */
    const SCORE_NAMES = ["loss", "accuracy", "validation_loss",
                         "validation_accuracy"];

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
     * Check a value that holds one entry per row of the truth table.
     *
     * Purpose: shared by the header's targets and the snapshots' outputs. A
     * network with one output has a plain number per row; a network with
     * several outputs has a list of numbers per row.
     *
     * Parameters:
     *   values      - the value to check
     *   rows        - number of truth-table rows
     *   outputCount - neurons in the last layer
     *   name        - field name for the message
     *   lineNumber  - line of the file
     */
    function checkRowValues(values, rows, outputCount, name, lineNumber) {
        if (outputCount === 1) {
            checkNumbers(values, rows, name, lineNumber);
            return;
        }
        if (!Array.isArray(values) || values.length !== rows)
            fail(lineNumber, `${name} must be a list of ${rows} rows`);
        values.forEach((row) => checkNumbers(
            row, outputCount, `${name} row`, lineNumber));
    }

    /*
     * Check the gate names of a gated recurrent layer (LSTM or GRU).
     *
     * Purpose: gates replace the single recurrent matrix, so they only make
     * sense for a layer the header marks as recurrent.
     *
     * Parameters:
     *   header     - parsed first line
     *   lineNumber - line of the file
     */
    function checkGateNames(header, lineNumber) {
        const names = header.gates;

        if (header.recurrent === undefined)
            fail(lineNumber, "gates need a recurrent layer");
        if (!Array.isArray(names) || names.length === 0 ||
            !names.every((n) => typeof n === "string" && n !== "") ||
            new Set(names).size !== names.length)
            fail(lineNumber, "gates must list distinct gate names");
        if (header.layers[header.recurrent] > MAX_GATED_UNITS)
            fail(lineNumber, `the viewer draws gates for at most ` +
                 `${MAX_GATED_UNITS} units`);
    }

    /*
     * Check the gates of one snapshot.
     *
     * Purpose: each gate has its own weights from the layer's inputs, from
     * its own previous state, and its own biases.
     *
     * Parameters:
     *   snapshot   - parsed line
     *   header     - the file's header, which names the gates
     *   lineNumber - line of the file
     */
    function checkGates(snapshot, header, lineNumber) {
        const layer = header.recurrent;
        const units = header.layers[layer];
        const inputs = header.layers[layer - 1];
        const gates = snapshot.gates;

        if (!Array.isArray(gates) || gates.length !== header.gates.length)
            fail(lineNumber, `gates must have ${header.gates.length} entries`);
        gates.forEach((gate, k) => {
            const name = `gates[${k}]`;
            if (gate === null || typeof gate !== "object" ||
                !Array.isArray(gate.input) || gate.input.length !== inputs ||
                !Array.isArray(gate.recurrent) ||
                gate.recurrent.length !== units)
                fail(lineNumber, `${name} needs input (${inputs} rows) and ` +
                     `recurrent (${units} rows)`);
            gate.input.forEach((row) => checkNumbers(
                row, units, `${name} input row`, lineNumber));
            gate.recurrent.forEach((row) => checkNumbers(
                row, units, `${name} recurrent row`, lineNumber));
            checkNumbers(gate.bias, units, `${name} bias`, lineNumber);
        });
    }

    /*
     * Check the convolution layers listed in the header of an image network.
     *
     * Purpose: an image network has no list of layer sizes; each
     * convolution layer says how many channels it reads, how many filters it
     * has and how wide they are. A layer reads the filters of the one
     * before it.
     *
     * Parameters:
     *   header     - parsed first line
     *   lineNumber - line of the file
     */
    function checkConvolutionLayers(header, lineNumber) {
        const layers = header.convolutions;
        const isCount = (n) => Number.isInteger(n) && n >= 1;

        if (!Array.isArray(layers) || layers.length === 0 ||
            !layers.every((layer) => layer !== null &&
                isCount(layer.channels) && isCount(layer.filters) &&
                isCount(layer.size)))
            fail(lineNumber, "convolutions must list layers with " +
                 "channels, filters and size");
        layers.forEach((layer, k) => {
            if (layer.filters * layer.channels * layer.size ** 2 >
                MAX_FILTER_WEIGHTS)
                fail(lineNumber, `the viewer draws at most ` +
                     `${MAX_FILTER_WEIGHTS} filter weights per layer`);
            if (k > 0 && layer.channels !== layers[k - 1].filters)
                fail(lineNumber, `convolutions[${k}] reads ${layer.channels} ` +
                     `channels, but the layer before has ` +
                     `${layers[k - 1].filters} filters`);
        });
    }

    /*
     * Check the filters of one snapshot of an image network.
     *
     * Purpose: written like the weights of a dense layer: row i is one value
     * a filter reads (a channel and a position in its window), column j is
     * filter j, followed by one bias per filter.
     *
     * Parameters:
     *   snapshot   - parsed line
     *   header     - the file's header, which lists the convolution layers
     *   lineNumber - line of the file
     */
    function checkConvolutions(snapshot, header, lineNumber) {
        const layers = header.convolutions;
        const found = snapshot.convolutions;

        if (!Array.isArray(found) || found.length !== layers.length)
            fail(lineNumber, `convolutions must have ${layers.length} layers`);
        found.forEach((layer, k) => {
            const rows = layers[k].channels * layers[k].size ** 2;
            const name = `convolutions[${k}]`;

            if (layer === null || typeof layer !== "object" ||
                !Array.isArray(layer.weights) || layer.weights.length !== rows)
                fail(lineNumber, `${name}.weights must have ${rows} rows`);
            layer.weights.forEach((row) => checkNumbers(
                row, layers[k].filters, `${name}.weights row`, lineNumber));
            checkNumbers(layer.biases, layers[k].filters,
                         `${name}.biases`, lineNumber);
        });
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
        if (!Number.isInteger(header.epochs) || header.epochs < 1)
            fail(lineNumber, "epochs must be a whole number of at least 1");
        if (header.task === "images")
            checkConvolutionLayers(header, lineNumber);
        else
            checkLayerHeader(header, lineNumber);
    }

    /*
     * Check the header fields of a network made of fully connected layers.
     *
     * Purpose: the layer sizes and the optional recurrent, gate and
     * truth-table fields all depend on each other.
     *
     * Parameters:
     *   header     - parsed first line
     *   lineNumber - line of the file
     */
    function checkLayerHeader(header, lineNumber) {
        const layers = header.layers;
        if (!Array.isArray(layers) || layers.length < 2 ||
            !layers.every((n) => Number.isInteger(n) && n >= 1))
            fail(lineNumber, "layers must list the neuron count of 2 or " +
                 "more layers");
        if (header.recurrent !== undefined) {
            if (!Number.isInteger(header.recurrent) ||
                header.recurrent < 1 || header.recurrent > layers.length - 2)
                fail(lineNumber, "recurrent must be the number of a hidden " +
                     "layer");
        }
        if (header.gates !== undefined)
            checkGateNames(header, lineNumber);
        if (header.inputs !== undefined) {
            const rows = header.inputs;
            if (!Array.isArray(rows) || !Array.isArray(header.targets) ||
                rows.length !== header.targets.length)
                fail(lineNumber, "inputs and targets must be lists of the " +
                     "same length");
            rows.forEach((row) =>
                checkNumbers(row, layers[0], "inputs row", lineNumber));
            checkRowValues(header.targets, rows.length,
                           layers[layers.length - 1], "targets", lineNumber);
        }
    }

    /*
     * Check the recurrent weights of one snapshot.
     *
     * Purpose: a recurrent layer feeds its own previous state back in, which
     * is a square matrix of weights beside the layer-to-layer ones. The
     * header names the one hidden layer that has it.
     *
     * Parameters:
     *   snapshot   - parsed line
     *   header     - the file's header, which lists the recurrent layers
     *   lineNumber - line of the file
     */
    function checkRecurrent(snapshot, header, lineNumber) {
        const size = header.layers[header.recurrent];
        const matrix = snapshot.recurrent;

        if (!Array.isArray(matrix) || matrix.length !== size)
            fail(lineNumber, `recurrent must have ${size} rows`);
        matrix.forEach((row) => checkNumbers(
            row, size, "recurrent row", lineNumber));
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
        if (snapshot === null || typeof snapshot !== "object" ||
            !isNumber(snapshot.epoch))
            fail(lineNumber, "a snapshot needs a numeric epoch");
        for (const name of SCORE_NAMES) {
            const value = snapshot[name];
            if (value !== null && value !== undefined && !isNumber(value))
                fail(lineNumber, `${name} must be a number or null`);
        }
        if (header.task === "images")
            checkConvolutions(snapshot, header, lineNumber);
        else
            checkLayerSnapshot(snapshot, header, lineNumber);
    }

    /*
     * Check the weights of one snapshot of a network of dense layers.
     *
     * Purpose: the part of checkSnapshot that depends on the layer sizes.
     *
     * Parameters:
     *   snapshot   - parsed line
     *   header     - the file's header
     *   lineNumber - line of the file
     */
    function checkLayerSnapshot(snapshot, header, lineNumber) {
        const layers = header.layers;
        const links = layers.length - 1;

        if (!Array.isArray(snapshot.weights) ||
            snapshot.weights.length !== links ||
            !Array.isArray(snapshot.biases) ||
            snapshot.biases.length !== links)
            fail(lineNumber, `weights and biases must have ${links} layers`);

        /* The link into a gated layer has its weights inside the gates. */
        const gatedLink = header.gates ? header.recurrent - 1 : -1;

        for (let l = 0; l < links; l++) {
            if (l === gatedLink) {
                if (snapshot.weights[l].length || snapshot.biases[l].length)
                    fail(lineNumber, `weights[${l}] and biases[${l}] must ` +
                         "be empty, because the gates hold those weights");
                continue;
            }
            const matrix = snapshot.weights[l];
            if (!Array.isArray(matrix) || matrix.length !== layers[l])
                fail(lineNumber, `weights[${l}] must have ${layers[l]} rows`);
            matrix.forEach((row) => checkNumbers(
                row, layers[l + 1], `weights[${l}] row`, lineNumber));
            checkNumbers(snapshot.biases[l], layers[l + 1],
                         `biases[${l}]`, lineNumber);
        }
        if (header.gates)
            checkGates(snapshot, header, lineNumber);
        else if (header.recurrent !== undefined)
            checkRecurrent(snapshot, header, lineNumber);
        if (snapshot.outputs !== undefined)
            checkRowValues(snapshot.outputs, (header.inputs || []).length,
                           layers[layers.length - 1], "outputs", lineNumber);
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
     * Join the weights of one gate into a single grid.
     *
     * Purpose: a gate reads the layer's inputs, its own previous state and a
     * bias, which the viewer draws as one grid. Row i, column j is the
     * weight from source i to unit j; the sources are the inputs, then the
     * units at the earlier step, then the bias as a last row.
     *
     * Parameters:
     *   gate - {input, recurrent, bias} from a snapshot
     *
     * Returns: list of rows, each with one number per unit.
     */
    function stackGate(gate) {
        return [...gate.input, ...gate.recurrent, gate.bias];
    }

    /*
     * Join the weights and biases of one convolution layer into a grid.
     *
     * Purpose: the viewer draws the filters of a layer as one grid, like a
     * gate: row i, column j is the weight from value i to filter j, with the
     * biases as a last row.
     *
     * Parameters:
     *   layer - {weights, biases} from a snapshot
     *
     * Returns: list of rows, each with one number per filter.
     */
    function stackFilters(layer) {
        return [...layer.weights, layer.biases];
    }

    /*
     * Read and check the text of a history file.
     *
     * Purpose: the only entry point the rest of the viewer uses.
     *
     * Parameters:
     *   text - whole file content
     *
     * Returns: {header, snapshots, maxWeight, maxBias, maxRecurrent,
     * maxFilters, hasAccuracy, hasValidation}; maxFilters has one entry per
     * convolution layer. Throws an Error whose message names the problem and
     * its line.
     */
    function parse(text) {
        const header = { value: null };
        const snapshots = [];
        let maxWeight = 0;
        let maxBias = 0;
        let maxRecurrent = 0;
        const maxFilters = [];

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
            maxWeight = Math.max(maxWeight, largest(record.weights || []));
            maxBias = Math.max(maxBias, largest(record.biases || []));
            maxRecurrent = Math.max(maxRecurrent, largest(
                record.recurrent || (record.gates || []).map(stackGate)));
            (record.convolutions || []).forEach((layer, k) => {
                maxFilters[k] = Math.max(maxFilters[k] || 0,
                                         largest(stackFilters(layer)));
            });
            snapshots.push(record);
        });

        if (header.value === null)
            throw new Error("the file is empty");
        if (snapshots.length === 0)
            throw new Error("the file has a header but no snapshots");
        return {
            header: header.value, snapshots, maxWeight, maxBias,
            maxRecurrent, maxFilters,
            hasAccuracy: snapshots.some((s) => typeof s.accuracy === "number"),
            hasValidation: snapshots.some(
                (s) => typeof s.validation_loss === "number"),
        };
    }

    return { parse, stackGate, stackFilters };
})();

if (typeof module !== "undefined")
    module.exports = HistoryFile;
