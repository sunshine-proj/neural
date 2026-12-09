/*
 * The viewer page: loading a file, playback and keeping the views in step.
 *
 * Everything shown depends on one number, the index of the current snapshot.
 * show() draws that snapshot; the controls only change the index.
 */

const BASE_SNAPSHOTS_PER_SECOND = 10;
const MAX_TABLE_ROWS = 500;

const page = {
    file: null,         /* result of HistoryFile.parse, or null */
    index: 0,           /* snapshot being shown */
    timer: null,        /* playback interval, or null while paused */
    network: null,
    grids: [],          /* weight grids of a recurrent layer, see makeGrids */
    lossChart: null,
    accuracyChart: null,
    outputs: null,
};

/*
 * Find an element of the page by id.
 *
 * Purpose: shorter than document.getElementById at every call site.
 *
 * Parameters:
 *   id - the element's id
 *
 * Returns: the element.
 */
function byId(id) {
    return document.getElementById(id);
}

/*
 * Show a problem with the chosen file, or clear the message.
 *
 * Purpose: a wrong file must say what is wrong, not leave a blank page.
 *
 * Parameters:
 *   message - text to show, or "" to hide the message
 */
function showError(message) {
    const box = byId("error");
    box.textContent = message;
    box.hidden = message === "";
}

/*
 * Turn the loss or accuracy of every snapshot into a list for a chart.
 *
 * Purpose: snapshots may lack a value, which charts show as a gap.
 *
 * Parameters:
 *   name - "loss" or "accuracy"
 *
 * Returns: list with a number or null per snapshot.
 */
function seriesOf(name) {
    return page.file.snapshots.map((s) =>
        typeof s[name] === "number" ? s[name] : null);
}

/*
 * Redraw both charts from the loaded file.
 *
 * Purpose: needed after loading a file and after toggling the log scale.
 */
function drawCharts() {
    const epochs = page.file.snapshots.map((s) => s.epoch);
    page.lossChart.setData(epochs, seriesOf("loss"),
                           byId("log-scale").checked,
                           "Training loss against epoch");
    page.accuracyChart.setData(epochs, seriesOf("accuracy"), false,
                               "Training accuracy against epoch");
    page.lossChart.setCursor(page.index);
    page.accuracyChart.setCursor(page.index);
}

/*
 * Fill the table that lists the snapshots as text.
 *
 * Purpose: the chart's data in a form that screen readers and copy-paste
 * can use. Long files are thinned to MAX_TABLE_ROWS rows.
 */
function fillDataTable() {
    const body = byId("data-table").tBodies[0];
    const snapshots = page.file.snapshots;
    const step = Math.ceil(snapshots.length / MAX_TABLE_ROWS);

    clearElement(body);
    for (let i = 0; i < snapshots.length; i += step) {
        const row = body.insertRow();
        row.insertCell().textContent = snapshots[i].epoch.toLocaleString();
        row.insertCell().textContent = formatNumber(snapshots[i].loss, 4);
        row.insertCell().textContent = snapshots[i].accuracy == null
            ? "—" : `${(100 * snapshots[i].accuracy).toFixed(1)} %`;
    }
    byId("data-note").textContent = step > 1
        ? `Showing every ${step}th of ${snapshots.length} snapshots.` : "";
}

/*
 * Display a newly loaded history file.
 *
 * Purpose: build every view for the file's network and show the first
 * snapshot.
 *
 * Parameters:
 *   name - file name, shown in the title
 *   file - result of HistoryFile.parse
 */
function openFile(name, file) {
    stop();
    page.file = file;
    page.index = 0;

    const header = file.header;
    byId("file-name").textContent =
        `${name} — ${header.network} (${header.language || "?"}), ` +
        `${header.layers.join("-")}, ${header.activation || "?"} activation`;
    byId("empty").hidden = true;
    byId("viewer").hidden = false;

    page.network = new NetworkView(
        byId("network"), header.layers, header.gates ? header.recurrent
                                                     : undefined);
    makeGrids(header);
    byId("accuracy-block").hidden = !file.hasAccuracy;
    byId("accuracy-readout").hidden = !file.hasAccuracy;
    page.outputs = header.inputs
        ? new OutputsTable(byId("outputs"), header.inputs, header.targets)
        : null;
    byId("outputs-panel").hidden = !page.outputs;

    const slider = byId("slider");
    slider.max = file.snapshots.length - 1;
    slider.value = 0;

    drawCharts();
    fillDataTable();
    show(0);
}

/*
 * Describe the rows of a weight grid.
 *
 * Purpose: the grid and its table name each source of a weight the same way.
 *
 * Parameters:
 *   count - number of sources
 *   label - function from the source's number to its name
 *   group - name of the kind of source, for the separating lines
 *
 * Returns: list of {label, group}.
 */
function gridSources(count, label, group) {
    return Array.from({ length: count },
                      (_, i) => ({ label: label(i + 1), group }));
}

/*
 * Build the weight grids of a recurrent layer.
 *
 * Purpose: a plain recurrent layer has one grid, a gated one (LSTM or GRU)
 * has one per gate. Each grid knows how to find its matrix in a snapshot.
 *
 * Parameters:
 *   header - header of the loaded file
 */
function makeGrids(header) {
    const figures = byId("grid-figures");
    const tables = byId("grid-tables");
    const layer = header.recurrent;

    clearElement(figures);
    clearElement(tables);
    page.grids = [];
    byId("recurrent-box").hidden = layer === undefined;
    if (layer === undefined)
        return;

    const units = header.layers[layer];
    const earlier = gridSources(units, (i) => `unit ${i}, earlier step`,
                                "state");
    const names = header.gates || ["Recurrent weights"];

    byId("grids-title").textContent =
        header.gates ? "Gates" : "Recurrent weights";
    byId("grids-note").textContent = header.gates
        ? "Row: where a weight comes from (the inputs, then each unit at " +
          "the earlier step, then the bias). Column: the unit it feeds. " +
          "Blue is positive, red hatched is negative; shade shows size."
        : "Row: unit at the earlier step. Column: unit now. Blue is " +
          "positive, red hatched is negative; shade shows size.";

    names.forEach((name, k) => {
        const sources = header.gates
            ? [...gridSources(header.layers[layer - 1],
                              (i) => `input ${i}`, "input"),
               ...earlier, { label: "bias", group: "bias" }]
            : earlier;
        const figure = document.createElement("figure");
        const caption = figure.appendChild(
            document.createElement("figcaption"));
        const svg = svgElement("svg", {
            class: "weight-grid", role: "img",
            "aria-label": `Grid of the weights of ${name}`,
        }, figure);

        caption.textContent = name;
        figures.appendChild(figure);
        figure.className = "grid-figure";
        page.grids.push({
            grid: new WeightGrid(svg, sources, units, String(k)),
            sources, name,
            table: tables.appendChild(document.createElement("table")),
            matrixOf: (snapshot) => header.gates
                ? HistoryFile.stackGate(snapshot.gates[k])
                : snapshot.recurrent,
        });
        page.grids[k].table.className = "grid-table";
    });
}

/*
 * Fill the table that lists one grid's weights as text.
 *
 * Purpose: the grid's data in a form that screen readers and copy-paste can
 * use.
 *
 * Parameters:
 *   table   - <table> element to fill
 *   name    - title of the grid
 *   sources - the grid's rows, as {label}
 *   matrix  - weights of the current snapshot, matrix[i][j] from source i to
 *             unit j
 */
function fillGridTable(table, name, sources, matrix) {
    const addHeader = (row, text) => {
        row.appendChild(document.createElement("th")).textContent = text;
    };

    clearElement(table);
    table.createCaption().textContent = name;
    const head = table.createTHead().insertRow();
    addHeader(head, "from \\ to unit");
    matrix[0].forEach((_, j) => addHeader(head, j + 1));
    const body = table.createTBody();
    matrix.forEach((row, i) => {
        const tr = body.insertRow();
        addHeader(tr, sources[i].label);
        row.forEach((weight) => {
            tr.insertCell().textContent = formatNumber(weight);
        });
    });
}

/*
 * Show one snapshot everywhere.
 *
 * Purpose: the single place that keeps network, charts, table and controls
 * in agreement.
 *
 * Parameters:
 *   index - index of the snapshot, clamped to the file
 */
function show(index) {
    const snapshots = page.file.snapshots;
    page.index = Math.max(0, Math.min(snapshots.length - 1, index));
    const snapshot = snapshots[page.index];

    page.network.update(snapshot, page.file.maxWeight, page.file.maxBias);
    for (const { grid, sources, name, table, matrixOf } of page.grids) {
        const matrix = matrixOf(snapshot);

        grid.update(matrix, page.file.maxRecurrent);
        fillGridTable(table, name, sources, matrix);
    }
    page.lossChart.setCursor(page.index);
    page.accuracyChart.setCursor(page.index);
    if (page.outputs && snapshot.outputs)
        page.outputs.update(snapshot.outputs);

    byId("slider").value = page.index;
    byId("epoch").textContent = `Epoch ${snapshot.epoch.toLocaleString()} ` +
        `of ${page.file.header.epochs.toLocaleString()}`;
    byId("loss").textContent = formatNumber(snapshot.loss, 4);
    byId("accuracy").textContent = snapshot.accuracy == null
        ? "—" : `${(100 * snapshot.accuracy).toFixed(1)} %`;
}

/*
 * Start playing from the current snapshot.
 *
 * Purpose: the play button. At the end of the file it starts over.
 */
function play() {
    if (page.index >= page.file.snapshots.length - 1)
        show(0);
    const speed = Number(byId("speed").value);

    stop();
    page.timer = setInterval(() => {
        if (page.index >= page.file.snapshots.length - 1)
            stop();
        else
            show(page.index + 1);
    }, 1000 / (BASE_SNAPSHOTS_PER_SECOND * speed));
    byId("play").textContent = "Pause";
}

/*
 * Pause playback.
 *
 * Purpose: the pause button, and the end of the file.
 */
function stop() {
    clearInterval(page.timer);
    page.timer = null;
    byId("play").textContent = "Play";
}

/*
 * Read a file chosen by the user and show it.
 *
 * Purpose: shared by the file picker and drag and drop.
 *
 * Parameters:
 *   file - File object from the browser
 */
async function loadFile(file) {
    try {
        openFile(file.name, HistoryFile.parse(await file.text()));
        showError("");
    } catch (error) {
        showError(`${file.name}: ${error.message}`);
    }
}

/*
 * Show a tooltip with the weight under the pointer on a grid or diagram.
 *
 * Purpose: both pictures show strength by shade or width; this gives the
 * exact number.
 *
 * Parameters:
 *   event  - pointer event over the picture
 *   svgId  - id of the picture
 *   tipId  - id of its tooltip
 */
function showTip(event, svgId, tipId) {
    const tip = byId(tipId);
    const text = event.target.getAttribute("data-tip");

    tip.hidden = !text;
    if (text) {
        const box = byId(svgId).getBoundingClientRect();
        tip.textContent = text;
        tip.style.left = `${event.clientX - box.left + 12}px`;
        tip.style.top = `${event.clientY - box.top + 12}px`;
    }
}

/*
 * Tell whether the focused control needs the key for itself.
 *
 * Purpose: the slider and the speed list use the arrow keys, and buttons and
 * the checkbox use Space, so playback shortcuts must not take them.
 *
 * Parameters:
 *   target - element that has focus
 *   key    - the key that was pressed
 *
 * Returns: true if the page should leave the key alone.
 */
function controlUsesKey(target, key) {
    if (target.tagName === "SELECT" || target.type === "range")
        return true;
    return key === " " && (target.tagName === "BUTTON" ||
                           target.tagName === "INPUT");
}

/*
 * Move playback with the keyboard.
 *
 * Purpose: Space plays or pauses, the arrow keys step, Home and End jump.
 *
 * Parameters:
 *   event - keydown event
 */
function handleKey(event) {
    if (!page.file || controlUsesKey(event.target, event.key))
        return;

    const moves = {
        ArrowLeft: () => show(page.index - 1),
        ArrowRight: () => show(page.index + 1),
        Home: () => show(0),
        End: () => show(page.file.snapshots.length - 1),
        " ": () => (page.timer ? stop() : play()),
    };
    if (moves[event.key]) {
        event.preventDefault();
        moves[event.key]();
    }
}

/*
 * Create the charts and connect every control.
 *
 * Purpose: runs once when the page has loaded.
 */
function start() {
    const seek = (index) => { stop(); show(index); };

    page.lossChart = new LineChart(byId("loss-chart"), {
        format: (v) => (v === null ? "—" : formatNumber(v, 3)),
        fixedRange: null, onSeek: seek,
    });
    page.accuracyChart = new LineChart(byId("accuracy-chart"), {
        format: (v) => (v === null ? "—" : `${Math.round(100 * v)} %`),
        fixedRange: [0, 1], onSeek: seek,
    });

    byId("file-input").addEventListener("change", (e) => {
        if (e.target.files[0])
            loadFile(e.target.files[0]);
    });
    byId("play").addEventListener("click",
                                  () => (page.timer ? stop() : play()));
    byId("back").addEventListener("click", () => seek(page.index - 1));
    byId("forward").addEventListener("click", () => seek(page.index + 1));
    byId("slider").addEventListener("input",
                                    (e) => seek(Number(e.target.value)));
    byId("speed").addEventListener("change", () => {
        if (page.timer)
            play();
    });
    byId("log-scale").addEventListener("change", drawCharts);
    for (const [svgId, tipId] of [["network", "network-tip"],
                                  ["grids", "grids-tip"]]) {
        byId(svgId).addEventListener(
            "pointermove", (e) => showTip(e, svgId, tipId));
        byId(svgId).addEventListener(
            "pointerleave", () => { byId(tipId).hidden = true; });
    }
    document.addEventListener("keydown", handleKey);

    document.addEventListener("dragover", (e) => e.preventDefault());
    document.addEventListener("drop", (e) => {
        e.preventDefault();
        if (e.dataTransfer.files[0])
            loadFile(e.dataTransfer.files[0]);
    });
}

start();
