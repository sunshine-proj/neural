/*
 * The truth-table panel of logic-gate histories.
 *
 * One row per input pair, with the expected value and what the network
 * outputs now, so the reader sees the network learn the gate.
 */

const OUTPUT_THRESHOLD = 0.5;

class OutputsTable {
    /*
     * Build the table for a file's inputs and targets.
     *
     * Purpose: create the rows once; update() then changes the numbers.
     *
     * Parameters:
     *   table   - <table> element to fill
     *   inputs  - list of input rows from the file header
     *   targets - expected output of each row
     */
    constructor(table, inputs, targets) {
        this.targets = targets;
        this.cells = [];

        clearElement(table);
        const head = table.createTHead().insertRow();
        const names = inputs[0].map((_, i) => `x${i + 1}`);
        for (const name of [...names, "Expected", "Output", "Class"])
            head.appendChild(document.createElement("th")).textContent = name;

        const body = table.createTBody();
        inputs.forEach((row, r) => {
            const tr = body.insertRow();
            for (const value of [...row, targets[r]])
                tr.insertCell().textContent = formatNumber(value);

            const output = tr.insertCell();
            output.className = "output-cell";
            const track = document.createElement("span");
            track.className = "track";
            const bar = track.appendChild(document.createElement("span"));
            bar.className = "bar";
            const text = document.createElement("span");
            output.append(track, text);
            this.cells.push({ bar, text, verdict: tr.insertCell() });
        });
    }

    /*
     * Show the outputs of one snapshot.
     *
     * Purpose: move the table to another moment of training.
     *
     * Parameters:
     *   outputs - network output for each row
     */
    update(outputs) {
        outputs.forEach((value, r) => {
            const { bar, text, verdict } = this.cells[r];
            const right = (value >= OUTPUT_THRESHOLD) ===
                          (this.targets[r] >= OUTPUT_THRESHOLD);

            bar.style.width = `${Math.round(100 * value)}%`;
            text.textContent = value.toFixed(3);
            verdict.textContent = right ? "✓ right" : "✗ wrong";
            verdict.className = right ? "right" : "wrong";
        });
    }
}
