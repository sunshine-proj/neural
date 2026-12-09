/*
 * The network diagram.
 *
 * Neurons are circles in columns, one column per layer. Every connection is a
 * line: its width shows how strong the weight is, a solid blue line is a
 * positive weight and a dashed red line a negative one. A neuron's shade
 * shows the size and sign of its bias. Width and shade are scaled by the
 * largest value in the whole file, so growth during training is visible.
 */

const NETWORK_WIDTH = 640;
const NETWORK_MARGIN_X = 70;
const NETWORK_MARGIN_TOP = 24;
const NETWORK_LABEL_SPACE = 44;
const NEURON_SPACING = 44;
const NEURON_RADIUS = 14;
const MIN_EDGE_WIDTH = 0.4;
const MAX_EDGE_WIDTH = 6;
const MIN_BIAS_OPACITY = 0.12;

class NetworkView {
    /*
     * Draw the empty network of a history file.
     *
     * Purpose: create the circles and lines once; update() then only changes
     * their attributes.
     *
     * Parameters:
     *   svg    - <svg> element to draw into
     *   layers - number of neurons in each layer, input first
     *   gated  - number of a layer whose weights are in gates (LSTM or GRU)
     *            and so are not drawn as lines, or undefined
     */
    constructor(svg, layers, gated) {
        this.layers = layers;
        this.gated = gated;
        this.neurons = [];
        this.edges = [];

        const tallest = Math.max(...layers);
        const height = NETWORK_MARGIN_TOP + tallest * NEURON_SPACING +
                       NETWORK_LABEL_SPACE;

        clearElement(svg);
        svg.setAttribute("viewBox", `0 0 ${NETWORK_WIDTH} ${height}`);

        const centers = layers.map((count, l) => this.layerCenters(
            l, count, tallest));
        const edgeLayer = svgElement("g", {}, svg);
        const neuronLayer = svgElement("g", {}, svg);

        for (let l = 0; l < layers.length - 1; l++) {
            this.edges.push(centers[l].map((from) =>
                centers[l + 1].map((to) => svgElement("line", {
                    x1: from.x, y1: from.y, x2: to.x, y2: to.y,
                    class: l + 1 === gated ? "edge plain" : "edge",
                }, edgeLayer))));
        }
        centers.forEach((column, l) => {
            this.neurons.push(column.map((center) => svgElement("circle", {
                cx: center.x, cy: center.y, r: NEURON_RADIUS,
                class: l === 0 ? "neuron input" : "neuron",
            }, neuronLayer)));
            this.addLayerLabel(svg, column[0].x, height, l);
        });
    }

    /*
     * Work out where the neurons of one layer sit.
     *
     * Purpose: spread layers evenly across and centre them vertically.
     *
     * Parameters:
     *   layer   - index of the layer
     *   count   - neurons in the layer
     *   tallest - neurons in the largest layer
     *
     * Returns: list of {x, y}, one per neuron.
     */
    layerCenters(layer, count, tallest) {
        const span = NETWORK_WIDTH - 2 * NETWORK_MARGIN_X;
        const x = NETWORK_MARGIN_X + span * layer / (this.layers.length - 1);
        const middle = NETWORK_MARGIN_TOP + tallest * NEURON_SPACING / 2;
        return Array.from({ length: count }, (_, i) => ({
            x, y: middle + (i - (count - 1) / 2) * NEURON_SPACING,
        }));
    }

    /*
     * Write the name and size of a layer under its column.
     *
     * Purpose: tell the reader which column is input, hidden or output.
     *
     * Parameters:
     *   svg    - drawing to add to
     *   x      - horizontal centre of the column
     *   height - height of the drawing
     *   layer  - index of the layer
     */
    addLayerLabel(svg, x, height, layer) {
        const last = this.layers.length - 1;
        const name = layer === 0 ? "Input"
                   : layer === last ? "Output" : `Hidden ${layer}`;
        const label = svgElement("text", {
            x, y: height - NETWORK_LABEL_SPACE / 2 + 6,
            "text-anchor": "middle", class: "layer-label",
        }, svg);
        label.textContent = `${name} (${this.layers[layer]})`;
    }

    /*
     * Show the weights and biases of one snapshot.
     *
     * Purpose: move the picture to another moment of training.
     *
     * Parameters:
     *   snapshot  - one record of the history file
     *   maxWeight - largest absolute weight in the file
     *   maxBias   - largest absolute bias in the file
     */
    update(snapshot, maxWeight, maxBias) {
        this.edges.forEach((matrix, l) => matrix.forEach((row, i) =>
            row.forEach((line, j) => {
                if (l + 1 === this.gated)
                    return;
                const weight = snapshot.weights[l][i][j];
                const strength = maxWeight > 0 ? Math.abs(weight) / maxWeight
                                               : 0;
                line.setAttribute("stroke-width", (MIN_EDGE_WIDTH +
                    (MAX_EDGE_WIDTH - MIN_EDGE_WIDTH) * strength).toFixed(2));
                line.setAttribute("class",
                    weight >= 0 ? "edge positive" : "edge negative");
                line.setAttribute("data-tip",
                    `Layer ${l} neuron ${i + 1} → layer ${l + 1} ` +
                    `neuron ${j + 1}: weight ${formatNumber(weight)}`);
            })));

        this.neurons.forEach((column, l) => {
            if (l === 0 || l === this.gated)
                return;
            column.forEach((circle, j) => {
                const bias = snapshot.biases[l - 1][j];
                const strength = maxBias > 0 ? Math.abs(bias) / maxBias : 0;
                circle.setAttribute("fill-opacity", (MIN_BIAS_OPACITY +
                    (1 - MIN_BIAS_OPACITY) * strength).toFixed(2));
                circle.setAttribute("class",
                    bias >= 0 ? "neuron positive" : "neuron negative");
                circle.setAttribute("data-tip",
                    `Layer ${l} neuron ${j + 1}: bias ${formatNumber(bias)}`);
            });
        });
    }
}
