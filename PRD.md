# Product requirements: training history and viewer

Status: done for the fully connected networks (perceptron, 2-2-1 network,
multilayer perceptron, deep network), the vanilla RNN (`rnn_numpy`),
LSTM/GRU, the CNN (convolution filters only), `simple_rnn_numpy.py`, the
forecasting MLP (its MLP part) and the TCN (convolutions along time).

## Problem

The networks in this repository teach how neural networks work, but a run only
prints a few loss values and the final result. A learner cannot see what
training does: how the weights move, when the loss drops, when the network
starts answering correctly. Reading numbers in a terminal does not build that
intuition.

## Goal

Let a learner record a training run to a file and replay it in a web page, so
they can watch the network change step by step and scrub back and forth.

## Users

- **Learner**: reads the code and the math guides, runs the programs, and
  wants to see what the numbers mean. Is comfortable with a terminal and a
  browser, not necessarily with web tools.
- **Contributor or AI agent**: adds history to more networks. Needs a clear,
  small file format and rules (see AGENTS.md).

## Scope of the first version

In scope:

1. `--history FILE` and `--history-every N` in the C and Python multilayer
   perceptron (`mlp.c`, `mlp.py`), for both the XOR/logic task and the
   time-series classifier.
2. One file format, written identically by C and Python, documented in
   AGENTS.md.
3. A static viewer in `viewer/` that opens such a file and shows:
   - the network, with weight sign and size and bias size;
   - loss and accuracy curves over the whole run, with a cursor;
   - for logic gates, the network's answer for every input row;
   - playback controls: play, pause, step, slider, speed, keyboard shortcuts,
     and jumping by clicking a chart.
4. Clear error messages for wrong files.
5. Shared writer code in `common/` so other networks can reuse it.

Out of scope for now (candidates for later):

- the transformer (`transformer/`), which needs a new drawing for attention;
- Later history additions so far: the RNN added an optional `recurrent`
  matrix and a grid view, LSTM/GRU added `gates`, the CNN added `convolutions`
  and validation scores.
- The dense layers of the CNN (131 thousand weights) and activations of the
  convolution layers for a chosen image.
- Showing neuron activations for a chosen input.
- Decision-boundary plots, test-set metrics, exporting video or GIF.
- Live viewing while a program is still training, and any server code: the
  viewer stays a plain page. Both are part of the separate
  [dashboard](dashboard/README.md).
- A hosted website or accounts.

## Requirements

### Recording

| ID | Requirement |
| --- | --- |
| R1 | A run with `--history FILE` writes a JSON Lines file: a header, then snapshots of epoch 0, every N epochs, and the last epoch. |
| R2 | A snapshot holds the epoch, training loss and accuracy, all weights and all biases. Logic tasks also hold the output for each truth-table row. |
| R3 | C and Python produce files the viewer reads identically. |
| R4 | Runs without `--history` behave and perform exactly as before. |
| R5 | Bad option combinations (`--history` with `--load`, `--history-every` alone) are refused with a message. |
| R6 | A default interval keeps files small: about 100 snapshots for XOR, one per epoch for time series. |
| R7 | NaN and infinity are written as `null`, so the file is always valid JSON. |

### Viewer

| ID | Requirement |
| --- | --- |
| V1 | Opens by double-clicking `viewer/index.html`; needs no server, build, install or internet. |
| V2 | Loads a file by picker or drag and drop. |
| V3 | Checks the file and shows what is wrong and on which line; never shows a blank page. |
| V4 | Draws any layer sizes the MLP can have, up to 64 inputs. |
| V5 | Weight sign is shown by colour and by dash style; weight size by line width, scaled across the whole file so growth is visible. Exact numbers appear on hover. |
| V6 | Charts show the full history, a cursor for the current snapshot, exact values on hover, an optional log axis for loss, and a text table of the same data. |
| V7 | Works with the keyboard and in light and dark mode, and on a narrow screen. |
| V8 | Has tests for the file reader. |

## Success criteria

- A learner can go from `./mlp --history ...` to a playing animation in under
  a minute, using only the README.
- For XOR with tanh, the viewer shows the loss falling and the four outputs
  moving to their targets.
- Adding history to another network needs only its own header and snapshot
  code, not new writer or viewer infrastructure, as long as it is a stack of
  fully connected layers.

## Decisions

- **JSON Lines over one JSON document**: C can append a line per snapshot with
  `fprintf` and no library; a partly written file is still readable.
- **No frameworks or build**: the repository is for reading. A learner should
  be able to read the whole viewer in an afternoon. Classic scripts are used
  instead of ES modules because browsers block modules on `file://` pages.
- **Loss and accuracy are measured on training data**: this is cheap and
  matches what the training loop optimizes. Test-set curves are a later
  addition and would be new optional fields.
- **Snapshots, not weight deltas**: the networks are tiny, so full snapshots
  are simple and allow jumping to any epoch.

## Open questions

- Resolved: the other fully connected networks reuse `task: "logic"`. With
  several outputs (the deep network) `targets` and `outputs` are lists per row.
- Is a built-in example loader worth the need for a server? Today the sample
  file must be opened by hand, because pages on `file://` cannot fetch files.
