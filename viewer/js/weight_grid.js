/*
 * A grid of weights, one cell per weight.
 *
 * Used where lines would be too dense: the recurrent weights of an RNN, the
 * weights of each gate of an LSTM or GRU, and the filters of a CNN. Row i,
 * column j is the weight from source i to unit (or filter) j. Blue is
 * positive and red with hatching is negative, so sign never depends on
 * colour alone; the shade shows size, scaled by the largest such weight in
 * the whole file.
 */

const GRID_SIZE = 320;
const MIN_CELL_OPACITY = 0.05;
const GROUP_LINE_WIDTH = 1.5;

class WeightGrid {
    /*
     * Draw the empty grid.
     *
     * Purpose: create the cells once; update() then only changes them.
     *
     * Parameters:
     *   svg      - <svg> element to draw into
     *   sources  - list of {label, group} for the rows; a line is drawn
     *              wherever the group changes
     *   units    - number of columns
     *   id       - text that makes this grid's hatch pattern unique on the
     *              page
     *   target   - what a column is called in tooltips, such as "unit" or
     *              "filter"
     */
    constructor(svg, sources, units, id, target = "unit") {
        this.sources = sources;
        this.target = target;
        this.cells = [];

        const width = GRID_SIZE / units;
        const height = GRID_SIZE / sources.length;
        clearElement(svg);
        svg.setAttribute("viewBox", `0 0 ${GRID_SIZE} ${GRID_SIZE}`);

        const pattern = svgElement("pattern", {
            id: `hatch-${id}`, width: 4, height: 4,
            patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)",
        }, svgElement("defs", {}, svg));
        svgElement("line", { x1: 0, y1: 0, x2: 0, y2: 4,
                             class: "hatch-line" }, pattern);

        sources.forEach((source, i) => {
            const row = [];
            for (let j = 0; j < units; j++) {
                const box = { x: j * width, y: i * height, width, height };
                const shade = svgElement("rect",
                    { ...box, class: "cell" }, svg);
                const hatch = svgElement("rect", {
                    ...box, fill: `url(#hatch-${id})`, class: "cell-hatch",
                }, svg);
                row.push({ shade, hatch });
            }
            this.cells.push(row);
            if (i > 0 && source.group !== sources[i - 1].group)
                svgElement("line", {
                    x1: 0, y1: i * height, x2: GRID_SIZE, y2: i * height,
                    class: "group-line", "stroke-width": GROUP_LINE_WIDTH,
                }, svg);
        });
    }

    /*
     * Show the weights of one snapshot.
     *
     * Purpose: move the grid to another moment of training.
     *
     * Parameters:
     *   matrix   - list of rows, matrix[i][j] from source i to unit j
     *   largest  - largest absolute weight in the file, for the shades
     */
    update(matrix, largest) {
        matrix.forEach((row, i) => row.forEach((weight, j) => {
            const { shade, hatch } = this.cells[i][j];
            const strength = largest > 0 ? Math.abs(weight) / largest : 0;
            const tip = `${this.sources[i].label} → ${this.target} ` +
                        `${j + 1}: weight ${formatNumber(weight)}`;

            shade.setAttribute("fill-opacity", (MIN_CELL_OPACITY +
                (1 - MIN_CELL_OPACITY) * strength).toFixed(2));
            shade.setAttribute("class",
                weight >= 0 ? "cell positive" : "cell negative");
            hatch.setAttribute("visibility",
                weight >= 0 ? "hidden" : "visible");
            shade.setAttribute("data-tip", tip);
            hatch.setAttribute("data-tip", tip);
        }));
    }
}
