/*
 * The recurrent weights of a recurrent layer, drawn as a grid.
 *
 * A recurrent layer feeds its previous state back into itself, so it has one
 * weight from every neuron to every neuron: a square matrix, too dense to
 * draw as lines. Row i, column j is the weight from neuron i (at the earlier
 * step) to neuron j (at the current step). Blue is positive and red with
 * hatching is negative, so sign never depends on colour alone; the shade
 * shows size, scaled by the largest recurrent weight in the whole file.
 */

const RECURRENT_SIZE = 320;
const MIN_CELL_OPACITY = 0.05;

class RecurrentView {
    /*
     * Draw the empty grid.
     *
     * Purpose: create the cells once; update() then only changes them.
     *
     * Parameters:
     *   svg  - <svg> element to draw into
     *   size - neurons in the recurrent layer
     */
    constructor(svg, size) {
        this.size = size;
        this.cells = [];

        const cell = RECURRENT_SIZE / size;
        clearElement(svg);
        svg.setAttribute("viewBox", `0 0 ${RECURRENT_SIZE} ${RECURRENT_SIZE}`);

        const pattern = svgElement("pattern", {
            id: "negative-hatch", width: 4, height: 4,
            patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)",
        }, svgElement("defs", {}, svg));
        svgElement("line", { x1: 0, y1: 0, x2: 0, y2: 4,
                             class: "hatch-line" }, pattern);

        for (let i = 0; i < size; i++) {
            const row = [];
            for (let j = 0; j < size; j++) {
                const attributes = { x: j * cell, y: i * cell,
                                     width: cell, height: cell };
                const shade = svgElement("rect",
                    { ...attributes, class: "cell" }, svg);
                const hatch = svgElement("rect", {
                    ...attributes, fill: "url(#negative-hatch)",
                    class: "cell-hatch",
                }, svg);
                row.push({ shade, hatch });
            }
            this.cells.push(row);
        }
    }

    /*
     * Show the recurrent weights of one snapshot.
     *
     * Purpose: move the grid to another moment of training.
     *
     * Parameters:
     *   matrix       - size x size weights, matrix[i][j] from neuron i to j
     *   maxRecurrent - largest absolute recurrent weight in the file
     */
    update(matrix, maxRecurrent) {
        matrix.forEach((row, i) => row.forEach((weight, j) => {
            const { shade, hatch } = this.cells[i][j];
            const strength = maxRecurrent > 0
                ? Math.abs(weight) / maxRecurrent : 0;

            shade.setAttribute("fill-opacity", (MIN_CELL_OPACITY +
                (1 - MIN_CELL_OPACITY) * strength).toFixed(2));
            shade.setAttribute("class",
                weight >= 0 ? "cell positive" : "cell negative");
            hatch.setAttribute("visibility",
                weight >= 0 ? "hidden" : "visible");
            hatch.setAttribute("data-tip", `Neuron ${i + 1} → neuron ` +
                `${j + 1}: weight ${formatNumber(weight)}`);
            shade.setAttribute("data-tip", hatch.getAttribute("data-tip"));
        }));
    }
}
