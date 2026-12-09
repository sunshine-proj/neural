/*
 * The truth-table panel of logic-gate histories.
 *
 * One row per input pair, with the expected value and what the network
 * outputs now, so the reader sees the network learn the gate.
 */

const OUTPUT_THRESHOLD = 0.5;

/*
 * Turn a per-row value into a list of outputs.
 *
 * Purpose: files of networks with one output hold a number per row, files of
 * networks with several outputs a list, and the table treats both alike.
 *
 * Parameters:
 *   value - a number or a list of numbers
 *
 * Returns: a list of numbers.
 */
function asList(value) {
    return Array.isArray(value) ? value : [value];
}

class OutputsTable {
    /*
     * Build the table for a file's inputs and targets.
     *
     * Purpose: create the rows once; update() then changes the numbers.
     *
     * Parameters:
     *   table   - <table> element to fill
     *   inputs  - list of input rows from the file header
     *   targets - expected output of each row (a number, or a list when the
     *             network has several outputs)
     */
    constructor(table, inputs, targets) {
        this.targets = targets.map(asList);
        this.cells = [];

        const outputCount = this.targets[0].length;
        const suffix = (o) => (outputCount > 1 ? ` ${o + 1}` : "");

        clearElement(table);
        const head = table.createTHead().insertRow();
        const names = inputs[0].map((_, i) => `x${i + 1}`);
        for (let o = 0; o < outputCount; o++)
            names.push(`Expected${suffix(o)}`, `Output${suffix(o)}`,
                       `Class${suffix(o)}`);
        for (const name of names)
            head.appendChild(document.createElement("th")).textContent = name;

        const body = table.createTBody();
        inputs.forEach((row, r) => {
            const tr = body.insertRow();
            for (const value of row)
                tr.insertCell().textContent = formatNumber(value);

            const rowCells = [];
            for (let o = 0; o < outputCount; o++) {
                tr.insertCell().textContent = formatNumber(this.targets[r][o]);
                const output = tr.insertCell();
                output.className = "output-cell";
                const track = document.createElement("span");
                track.className = "track";
                const bar = track.appendChild(document.createElement("span"));
                bar.className = "bar";
                const text = document.createElement("span");
                output.append(track, text);
                rowCells.push({ bar, text, verdict: tr.insertCell() });
            }
            this.cells.push(rowCells);
        });
    }

    /*
     * Show the outputs of one snapshot.
     *
     * Purpose: move the table to another moment of training.
     *
     * Parameters:
     *   outputs - network output for each row (a number, or a list when the
     *             network has several outputs)
     */
    update(outputs) {
        outputs.map(asList).forEach((values, r) => {
            values.forEach((value, o) => {
                const { bar, text, verdict } = this.cells[r][o];
                const right = (value >= OUTPUT_THRESHOLD) ===
                              (this.targets[r][o] >= OUTPUT_THRESHOLD);

                bar.style.width = `${Math.round(100 * value)}%`;
                text.textContent = value.toFixed(3);
                verdict.textContent = right ? "✓ right" : "✗ wrong";
                verdict.className = right ? "right" : "wrong";
            });
        });
    }
}
