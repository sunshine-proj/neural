/*
 * A line chart of one value against the epoch, with a playback cursor.
 *
 * The chart shows the whole history at once. A marker shows the snapshot
 * being displayed; hovering shows the exact value, and clicking or dragging
 * moves playback to that epoch.
 */

const CHART_WIDTH = 480;
const CHART_HEIGHT = 170;
const CHART_MARGIN = { left: 52, right: 14, top: 10, bottom: 28 };
const CHART_TICKS = 4;
const MARKER_RADIUS = 5;

class LineChart {
    /*
     * Create an empty chart.
     *
     * Purpose: set up the drawing area; setData() fills it.
     *
     * Parameters:
     *   container - element that receives the chart
     *   options   - {format: function turning a value into text,
     *               fixedRange: [min, max] or null to fit the data,
     *               onSeek: function called with a snapshot index}
     */
    constructor(container, options) {
        this.options = options;
        this.epochs = [];
        this.values = [];
        this.log = false;

        this.svg = svgElement("svg", {
            viewBox: `0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`,
            class: "chart", role: "img",
        });
        this.tooltip = document.createElement("div");
        this.tooltip.className = "tooltip";
        this.tooltip.hidden = true;
        container.append(this.svg, this.tooltip);

        this.svg.addEventListener("pointermove", (e) => this.hover(e));
        this.svg.addEventListener("pointerleave", () => this.hideHover());
        this.svg.addEventListener("pointerdown", (e) => this.seek(e));
    }

    /*
     * Replace the data and redraw.
     *
     * Purpose: called when a file is loaded or the scale is changed.
     *
     * Parameters:
     *   epochs - epoch of each snapshot, increasing
     *   values - value of each snapshot; null where it was not recorded
     *   log    - true for a logarithmic vertical axis
     *   label  - description of the chart for screen readers
     */
    setData(epochs, values, log, label) {
        this.epochs = epochs;
        this.values = values;
        this.log = log;
        this.svg.setAttribute("aria-label", label);
        this.draw();
    }

    /*
     * Choose the vertical range of the data.
     *
     * Purpose: fixed charts (accuracy) keep their range; others fit it, with
     * loss starting at zero on a linear axis.
     *
     * Returns: [min, max] of the axis.
     */
    valueRange() {
        const present = this.values.filter((v) => v !== null);
        if (this.options.fixedRange)
            return this.options.fixedRange;
        const top = Math.max(...present, Number.MIN_VALUE);
        if (!this.log)
            return [0, top];

        const positive = present.filter((v) => v > 0);
        const bottom = Math.min(...positive, top);
        const low = Math.floor(Math.log10(bottom));
        const high = Math.max(Math.ceil(Math.log10(top)), low + 1);
        return [10 ** low, 10 ** high];
    }

    /*
     * Convert a value to a vertical pixel position.
     *
     * Purpose: shared by the line, the grid and the marker.
     *
     * Parameters:
     *   value - data value
     *   range - [min, max] of the axis
     *
     * Returns: y coordinate in the drawing.
     */
    yOf(value, range) {
        const plotHeight = CHART_HEIGHT - CHART_MARGIN.top -
                           CHART_MARGIN.bottom;
        const [low, high] = range;
        const clamped = Math.max(value, low);
        const fraction = this.log
            ? (Math.log10(clamped) - Math.log10(low)) /
              (Math.log10(high) - Math.log10(low))
            : (clamped - low) / (high - low || 1);
        return CHART_MARGIN.top + plotHeight * (1 - fraction);
    }

    /*
     * Convert an epoch to a horizontal pixel position.
     *
     * Purpose: shared by the line, the ticks and the marker.
     *
     * Parameters:
     *   epoch - epoch number
     *
     * Returns: x coordinate in the drawing.
     */
    xOf(epoch) {
        const plotWidth = CHART_WIDTH - CHART_MARGIN.left -
                          CHART_MARGIN.right;
        const first = this.epochs[0];
        const span = this.epochs[this.epochs.length - 1] - first || 1;
        return CHART_MARGIN.left + plotWidth * (epoch - first) / span;
    }

    /*
     * Pick the values to label on the vertical axis.
     *
     * Purpose: evenly spaced for linear axes, powers of ten for log axes.
     *
     * Parameters:
     *   range - [min, max] of the axis
     *
     * Returns: list of values.
     */
    yTicks(range) {
        const [low, high] = range;
        if (this.log) {
            const ticks = [];
            for (let v = low; v <= high * 1.0001; v *= 10)
                ticks.push(v);
            return ticks;
        }
        return Array.from({ length: CHART_TICKS + 1 },
                          (_, i) => low + (high - low) * i / CHART_TICKS);
    }

    /*
     * Draw the grid, axes and line.
     *
     * Purpose: the static part of the chart; the cursor is moved separately.
     */
    draw() {
        clearElement(this.svg);
        if (this.epochs.length === 0)
            return;

        const range = this.valueRange();
        const right = CHART_WIDTH - CHART_MARGIN.right;
        const bottom = CHART_HEIGHT - CHART_MARGIN.bottom;

        for (const tick of this.yTicks(range)) {
            const y = this.yOf(tick, range);
            svgElement("line", { x1: CHART_MARGIN.left, x2: right,
                                 y1: y, y2: y, class: "grid" }, this.svg);
            const text = svgElement("text", {
                x: CHART_MARGIN.left - 6, y: y + 4, "text-anchor": "end",
                class: "tick",
            }, this.svg);
            text.textContent = this.options.format(tick);
        }
        const last = this.epochs[this.epochs.length - 1];
        const first = this.epochs[0];
        for (let i = 0; i <= CHART_TICKS; i++) {
            const epoch = Math.round(first + (last - first) * i / CHART_TICKS);
            const text = svgElement("text", {
                x: this.xOf(epoch), y: bottom + 18, class: "tick",
                "text-anchor": i === 0 ? "start"
                             : i === CHART_TICKS ? "end" : "middle",
            }, this.svg);
            text.textContent = epoch.toLocaleString();
        }
        svgElement("line", { x1: CHART_MARGIN.left, x2: right, y1: bottom,
                             y2: bottom, class: "axis" }, this.svg);

        this.drawLine(range);
        this.hoverLine = svgElement("line", {
            y1: CHART_MARGIN.top, y2: bottom, class: "crosshair",
            visibility: "hidden",
        }, this.svg);
        this.marker = svgElement("circle", { r: MARKER_RADIUS,
                                             class: "marker" }, this.svg);
    }

    /*
     * Draw the data as a line, leaving gaps where values are missing.
     *
     * Purpose: the data itself.
     *
     * Parameters:
     *   range - [min, max] of the axis
     */
    drawLine(range) {
        let points = [];
        const flush = () => {
            if (points.length > 1)
                svgElement("polyline", { points: points.join(" "),
                                         class: "series" }, this.svg);
            points = [];
        };
        this.values.forEach((value, i) => {
            if (value === null)
                flush();
            else
                points.push(`${this.xOf(this.epochs[i]).toFixed(1)},` +
                            `${this.yOf(value, range).toFixed(1)}`);
        });
        flush();
    }

    /*
     * Move the playback marker.
     *
     * Purpose: show which snapshot the rest of the page displays.
     *
     * Parameters:
     *   index - index of the snapshot
     */
    setCursor(index) {
        const value = this.values[index];
        if (!this.marker)
            return;
        this.marker.setAttribute("cx", this.xOf(this.epochs[index]));
        this.marker.setAttribute("visibility", value === null ? "hidden"
                                                              : "visible");
        if (value !== null)
            this.marker.setAttribute("cy", this.yOf(value, this.valueRange()));
    }

    /*
     * Find the snapshot nearest to a pointer position.
     *
     * Purpose: shared by hovering and seeking.
     *
     * Parameters:
     *   event - pointer event over the chart
     *
     * Returns: index of the nearest snapshot.
     */
    indexAt(event) {
        const box = this.svg.getBoundingClientRect();
        const x = (event.clientX - box.left) * CHART_WIDTH / box.width;
        let nearest = 0;
        this.epochs.forEach((epoch, i) => {
            if (Math.abs(this.xOf(epoch) - x) <
                Math.abs(this.xOf(this.epochs[nearest]) - x))
                nearest = i;
        });
        return nearest;
    }

    /*
     * Show the crosshair and the value under the pointer.
     *
     * Purpose: let the reader read exact numbers.
     *
     * Parameters:
     *   event - pointer event over the chart
     */
    hover(event) {
        if (this.epochs.length === 0)
            return;
        if (event.buttons === 1)
            this.seek(event);
        const index = this.indexAt(event);
        const x = this.xOf(this.epochs[index]);
        const box = this.svg.getBoundingClientRect();

        this.hoverLine.setAttribute("x1", x);
        this.hoverLine.setAttribute("x2", x);
        this.hoverLine.setAttribute("visibility", "visible");
        this.tooltip.hidden = false;
        this.tooltip.textContent = `Epoch ${this.epochs[index]
            .toLocaleString()}: ${this.options.format(this.values[index])}`;
        this.tooltip.style.left = `${x * box.width / CHART_WIDTH}px`;
    }

    /*
     * Hide the crosshair and tooltip.
     *
     * Purpose: called when the pointer leaves the chart.
     */
    hideHover() {
        this.tooltip.hidden = true;
        if (this.hoverLine)
            this.hoverLine.setAttribute("visibility", "hidden");
    }

    /*
     * Ask the page to show the snapshot under the pointer.
     *
     * Purpose: clicking or dragging on the chart scrubs through training.
     *
     * Parameters:
     *   event - pointer event over the chart
     */
    seek(event) {
        if (this.epochs.length > 0)
            this.options.onSeek(this.indexAt(event));
    }
}
