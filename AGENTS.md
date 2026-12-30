# Instructions for AI coding agents

This repository teaches how neural networks work. Each network is implemented
from scratch, usually twice (C and Python), and is meant to be read.

**The main requirement: code must be clean and easy for a human to read.**
When readability and cleverness or speed conflict, choose readability.

## Repository layout

| Path | Content |
| --- | --- |
| `<network>/` | One network: C source, Python source, math guide (HTML) |
| `comparison/` | Program that scores the forecasts of all trained networks alike |
| `common/` | Code shared by several networks, such as time-series loading |
| `results/` | Parameters and predictions written by the programs, not committed |
| `data/` | Data files shared by all networks |
| `viewer/` | Web page that replays training history files (see below) |
| `dashboard/` | Server and web page that train the networks and compare runs (see below) |

## Function comment blocks

Every function and method has a comment block with a brief description, its
purpose, and an explanation of each parameter. Describe the return value when
there is one. Update the block whenever the function changes.

C, placed directly above the function:

```c
/*
 * Brief description in one line.
 *
 * Purpose: why the function exists and where it is used.
 *
 * Parameters:
 *   values - what it is, its units or size, and any constraints
 *   count  - number of elements in values
 *
 * Returns: what the result means.
 */
```

Python, as a docstring:

```python
def function(values, count):
    """
    Brief description in one line.

    Purpose: why the function exists and where it is used.

    Args:
        values: what it is, its shape and any constraints.
        count: number of elements in values.

    Returns:
        What the result means.
    """
```

Omit the parameter section only when there are no parameters (`self` does not
count).

## Coding practices

- Use descriptive names. Short names are fine for standard mathematical
  symbols (`W`, `b`, `h_t`) and loop indices.
- Keep functions short, with one responsibility each.
- Name constants instead of repeating literal numbers.
- Do not duplicate code between networks; move shared logic to `common/`.
- Validate external input (files, command-line arguments) and fail with a
  message that says what is wrong and where.
- Comments explain why, not what the next line obviously does.
- Keep changes focused. Do not reformat or rewrite unrelated code.

### C

- C99, 4-space indent, lines up to 80 columns.
- No compiler warnings with `-Wall -Wextra`.
- `static` for everything not shared between files.
- Check every allocation and file operation; free what you allocate.

### Python

- Follow PEP 8.
- Dependencies stay minimal: NumPy, plus PyTorch only where already used.

## Consistency between languages

The C and Python versions of a network offer the same command-line options and
the same behaviour. Change both, or say clearly why only one changed.

## Verifying changes

- Compile every C file you touched, using the command in its header comment.
- Run every program you touched, both with its defaults and with `--data`.
- After changing gradient code, run `--grad-check` where it exists.
- Do not commit build outputs, model files or `__pycache__`.

## Training history and the viewer

Product requirements: [PRD.md](PRD.md).

A network can record its training with `--history FILE` (and
`--history-every N`, the interval in epochs) and the page in `viewer/` replays
the file. The perceptron, the 2-2-1 network, the multilayer perceptron, the
deep network, the vanilla RNN (`rnn_numpy`, `simple_rnn_numpy.py`), the LSTM/GRU, the CNN, the forecasting MLP (`mlp_optimized`) and the TCN (`tcn_optimized`) do this so far; PRD.md lists what comes next. When you add
history to another network, follow this section so
the viewer keeps working.

### History file format (version 1)

JSON Lines: one JSON object per line, UTF-8. C and Python write the same
fields, and the viewer must accept the output of both.

Header, the first line:

| Field | Meaning |
| --- | --- |
| `format` | always `"neural-history"` |
| `version` | `1`; raise it for any change that breaks old readers |
| `network`, `language` | for example `"mlp"`, `"c"` or `"py"` |
| `task` | `"logic"`, `"series"` or `"images"` |
| `activation` | hidden-layer activation name |
| `epochs` | number of epochs the run trains (at most, for the perceptron, which stops once every row is right) |
| `layers` | neurons per layer, input first; not written when there are `convolutions`. The forecasting MLP records its MLP only (inputs N − 1, two hidden layers, H outputs), not its fixed linear part |
| `convolutions` | always for `"images"`, optionally for `"series"`, instead of `layers`: per convolution layer `{"channels", "filters", "size"}`; a layer reads the filters of the one before. For images a filter is `size` × `size`, and dense layers are not recorded (too many weights). For a series a filter has `size` taps along time, the last at the current step, and an optional `dilation` (default 1) is the number of steps between taps; the TCN records its input and output layers as layers of one tap |
| `recurrent` | optional: number of the one hidden layer that feeds its previous state back into itself (an RNN, LSTM or GRU) |
| `gates` | optional, needs `recurrent`: names of the gates of that layer (LSTM or GRU), at most 64 units; in the files the LSTM order is forget, input, candidate, output and the GRU order reset, update, candidate |
| `inputs`, `targets` | logic only: the truth-table rows and expected outputs; with one output `targets` is a number per row, with several a list per row |

Snapshot, every following line:

| Field | Meaning |
| --- | --- |
| `epoch` | epochs trained so far; `0` is the state before training |
| `loss`, `accuracy` | measured on the training data with these weights; `null` if not finite. Leave `accuracy` out for regression |
| `validation_loss`, `validation_accuracy` | optional, same rules as `loss` and `accuracy`, measured on data the network does not train on (CNN: validation images; forecasting MLP and TCN: the test part of the series) |
| `convolutions` | only with a header `convolutions`, instead of `weights` and `biases`: per layer `{"weights", "biases"}`, where `weights[i][j]` joins input value `i` of filter `j` (channel by channel, then for images row by row, column by column, for a series tap by tap, earliest first) and `biases[j]` is its bias. For the CNN, after epoch 0 `loss` and `accuracy` are averages over the epoch while it trained |
| `weights` | per layer, `weights[l][i][j]` joins neuron `i` of layer `l` to neuron `j` of layer `l + 1` |
| `biases` | per layer, `biases[l][j]` |
| `recurrent` | only with a header `recurrent` and no `gates`: `recurrent[i][j]` joins neuron `i` of that layer at the earlier step to neuron `j` at the current step |
| `gates` | only with a header `gates`: per gate `{"input", "recurrent", "bias"}`, where `input[i][j]` joins input `i` to unit `j`, `recurrent[i][j]` joins unit `i` at the earlier step to unit `j`, and `bias[j]` is the bias of unit `j`. The link into the gated layer is then described only here, so `weights` and `biases` hold an empty list for it |
| `outputs` | logic only: the network output for each row of `inputs`, shaped like `targets` |

Rules for writers:

- Write epoch 0, every `--history-every` epochs, and the last epoch trained.
- Never write `NaN` or `Infinity`; they are not JSON. Use `null`.
- Put the shared code in `common/history.c` and `common/history.py`. A network
  supplies only its own snapshot fields (and, in Python, its header fields).
- `--history` is a training option. It cannot be combined with `--load`, and
  `--history-every` needs `--history`.
- Open the history file only after the data has loaded, so a bad input file
  does not leave an empty history behind.
- Keep the file small enough to open in a browser: a few megabytes at most.
  Choose the default interval accordingly.

### Viewer rules

- Plain HTML, CSS and JavaScript. No build step, no package manager, no
  libraries, no network access. It must work by opening `viewer/index.html`
  from disk, so use classic `<script>` files, not ES modules.
- One responsibility per file in `viewer/js/`. Reading and checking the file
  lives in `history_file.js` and has no DOM code, so it can be tested.
- Validate every history file and report what is wrong and on which line.
  A bad file must never leave a blank page.
- Every JavaScript function has a comment block like the C ones: brief
  description, purpose, parameters, return value.
- Colours come from the CSS variables at the top of `viewer/css/viewer.css`,
  defined for light and dark. Never use colour as the only cue: negative
  weights are dashed as well as red.
- Every chart has a text table of the same data.
- Keep the page usable with the keyboard.

### Verifying viewer changes

- Run `node --test viewer/tests/` after changing `history_file.js`, and add a
  test for every new check.
- After changing a writer, run the program with `--history`, in both languages,
  and open the file in the viewer: the network, both charts and (for logic) the
  table must show, with no error message.
- Regenerate `viewer/samples/mlp_xor.jsonl` only when the format changes:
  `./mlp --activation tanh --seed 3 --history ../viewer/samples/mlp_xor.jsonl
  --history-every 200` from `multilayer/`.

## Dashboard

[dashboard/README.md](dashboard/README.md) explains its use and structure.
The viewer's rule against packages and build steps does not apply to it.

- The server uses Python's standard library, NumPy and PyTorch only.
- The dashboard runs the networks' own programs and reads their files. Do not
  copy network code into it.
- A new network or option needs an entry in `dashboard/server/catalog.py`,
  and `load_forecaster` in `comparison/compare_forecasts.py` for scores
  several steps ahead. The form and the charts follow from that.
- If the format of history files, result files or the printed `Epoch` lines
  of `common/block_training` changes, change
  `dashboard/server/result_files.py` and
  `dashboard/web/src/components/evolution/layers.ts` too.
- History files are written line by line so that the dashboard can follow a
  run; keep it that way.
- The server must stay bound to this computer and check every option before
  it reaches a command line.
- `web/src/components/ui/` holds coss ui components as installed. Add others
  with `npx shadcn@latest add @coss/<name>` and leave them unchanged.
- Colours of charts come from the variables at the end of
  `web/src/index.css`, for light and dark, in their fixed order.

After changes run the tests and `npm run build` as its README describes, then
start a run and look at the pages it touches, in light and dark.
