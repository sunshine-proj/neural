# Neural networks from scratch

Small neural networks written to be read, most of them in both C and Python.
Each network's folder also holds an HTML guide to its mathematics.

| Folder | Network | Default task | Time-series input |
| --- | --- | --- | --- |
| `single_perceptron/` | Perceptron | AND gate | no |
| `dual_perceptron/` | 2-2-1 network | XOR | no |
| `multilayer/` | Multilayer perceptron | XOR | classify: rise or not |
| `deep_nn/` | Deep network | XOR and AND | classify: rise, fall or flat; or predict next value |
| `rnn/` | Vanilla RNN | predict a synthetic series | predict next value |
| `lstm/` | LSTM and GRU | predict `data/timeseries.csv` | predict next value |
| `linear_ar_optimized/` | Linear autoregression (one linear neuron) | predict `data/timeseries.csv` | predict next value |
| `mlp_optimized/` | MLP with a linear part, for forecasting | predict `data/timeseries.csv` | predict the next 10 values |
| `tcn_optimized/` | Temporal convolutional network | predict `data/timeseries.csv` | predict the next 10 values |
| `transformer/` | Transformer over patches of the window | predict `data/timeseries.csv` | predict the next 10 values |
| `convolutional_nn/` | CNN | classify images in 3 classes | no |

## Dashboard

[`dashboard/`](dashboard/README.md) is a web page that trains these networks,
shows their progress, and keeps every run in a database to compare them and
to find the best model for a data set. It is optional; every program also
works on its own.

## Requirements

**C:** a C99 compiler such as GCC. No libraries beyond the standard math
library (the CNN also uses POSIX directory functions).

**Python:** Python 3 with the packages for the networks you want to run. A
virtual environment keeps them separate from the system:

```sh
python3 -m venv .venv                 # in the project root
source .venv/bin/activate
pip install numpy matplotlib          # all networks except LSTM/GRU and CNN
pip install torch torchvision pillow  # LSTM/GRU and CNN
```

## Compile and run

Run the commands for a network **from inside its folder**. Each block below
starts from the project root.

### Perceptron

```sh
cd single_perceptron
gcc -std=c99 -O2 -Wall -Wextra perceptron.c ../common/logic.c \
    ../common/results.c ../common/cli.c ../common/history.c -o perceptron -lm
./perceptron                           # learn AND
./perceptron --logic ../data/or.csv
python perceptron.py
python perceptron.py --logic ../data/or.csv
python perceptron.py --predict ../data/and_test.csv
```

**`--predict FILE`** classifies new rows with the perceptron, just trained or
given with `--load`. FILE holds `x1,x2` or `x1,x2,target` rows (header
optional, every row the same width), with inputs from 0 to 1 and targets of 0
or 1. The program writes `results/<run>_on_<FILE>_predictions.csv`, such as
`perceptron_c_and_on_and_test_predictions.csv`, with the columns
`x1,x2,real_class,predicted_class,output`, where `output` is the weighted sum
before the step function: class 1 when it is above 0. It then prints the
accuracy, or `Classified N rows (no targets given)` when FILE has no targets.

### 2-2-1 XOR network

```sh
cd dual_perceptron
gcc -std=c99 -O2 -Wall -Wextra xor_2_2_1.c ../common/logic.c \
    ../common/results.c ../common/cli.c ../common/history.c -o xor_2_2_1 -lm
./xor_2_2_1                           # learn XOR
./xor_2_2_1 --logic ../data/and.csv
./xor_2_2_1 --seed 3                  # different initial weights
python xor_2_2_1.py
python xor_2_2_1.py --logic ../data/and.csv
python xor_2_2_1.py --predict ../data/xor_test.csv
```

**`--predict FILE`** works as for the perceptron: `x1,x2` or `x1,x2,target`
rows, inputs from 0 to 1. Here `output` is the sigmoid output of the network,
from 0 to 1, and the class is 1 when it is 0.5 or more. The accuracy is
printed when FILE has targets.

### Multilayer perceptron

```sh
cd multilayer
gcc -std=c99 -O2 -Wall -Wextra mlp.c ../common/timeseries.c ../common/logic.c \
    ../common/results.c ../common/cli.c ../common/history.c -o mlp -lm
./mlp                                  # learn XOR
./mlp --data ../data/timeseries.csv    # classify a time series
./mlp --logic ../data/or.csv
python mlp.py
python mlp.py --logic ../data/or.csv
python mlp.py --data ../data/timeseries.csv
```

Options (C and Python):

| Option | Meaning | Default |
| --- | --- | --- |
| `--activation relu\|sigmoid\|tanh` | hidden-layer activation | `relu` |
| `--seed N` | random seed | 42 (Python XOR: random) |
| `--logic FILE` | truth table to learn instead of XOR | none |
| `--data FILE` | time series to classify | none |
| `--window N` | past changes per input, 1 to 64 | 10 |
| `--ahead K` | classify the value K steps ahead instead of the next one, 1 to 1000 | 1 |
| `--epochs N` | training passes | 30 |
| `--train-ratio X` | fraction used for training | 0.9 |
| `--history FILE` | record training for the [viewer](#watching-a-network-learn) | none |
| `--history-every N` | epochs between snapshots; needs `--history` | 100 (XOR), 1 |

`--window`, `--ahead`, `--epochs` and `--train-ratio` require `--data`.
`--logic` and `--data` cannot be combined.

With ReLU, XOR often fails to train because some initial weights get stuck. Use
`--activation tanh`, or try another `--seed`.

**`--predict FILE`** reads FILE the way the model learned, and the program
cannot tell the two kinds of file apart, so give the right one:

- **Logic model** (XOR or `--logic`): `x1,x2` or `x1,x2,target` rows with
  inputs from 0 to 1, as for the perceptron. `output` is the probability of
  class 1; the class is 1 from 0.5. The accuracy is printed when FILE has
  targets.
- **Time-series model** (`--data`): FILE is a time series. Its changes are
  divided by the scale learned in training, and every window of `--window`
  changes (taken from the model) is classified as `rise` or `no rise`,
  including the last window, which forecasts the change after the end of the
  file. FILE needs more values than the window. The columns are
  `index,real_class,predicted_class,probability`; the program prints the
  accuracy on the windows whose next change is known and the forecast, for
  example `Next value after the data: rise`. A model trained with `--ahead K`
  compares the value K steps after each window with the window's last one, and
  `index` is the position of that later value.

### Deep network

```sh
cd deep_nn
gcc -std=c99 -O2 -Wall -Wextra dnn.c ../common/timeseries.c ../common/logic.c \
    ../common/results.c ../common/cli.c ../common/history.c -o dnn -lm
./dnn                                  # learn XOR and AND
./dnn --data ../data/timeseries.csv    # classify a time series
./dnn --data ../data/timeseries.csv --forecast 10   # predict its values
./dnn --logic ../data/or.csv
python dnn.py
python dnn.py --logic ../data/or.csv
python dnn.py --data ../data/timeseries.csv
python dnn.py --data ../data/timeseries.csv --forecast 10
```

Options (C and Python): `--seed`, `--logic`, `--data`, `--window`, `--ahead`,
`--epochs` and `--train-ratio`, as for the multilayer perceptron; `--ahead`
cannot be combined with `--forecast`. With `--logic` the
network has one output instead of two. `--history` and `--history-every` work
as for the multilayer perceptron (100 snapshots for logic, every epoch with
`--data`).

**`--predict FILE`** follows the multilayer perceptron, with these
differences:

- **Default XOR and AND model**: two outputs, so FILE holds `x1,x2` or
  `x1,x2,xor,and` rows. A file with one target column, such as
  `data/xor_test.csv`, is rejected. The prediction file has one
  `real_class`, `predicted_class` and `output` column per output
  (`real_class1`, `real_class2`, ...), and the accuracy counts every output.
- **`--logic` model**: one output, so `x1,x2` or `x1,x2,target` rows.
- **Time-series model**: three classes, `rise`, `fall` and `flat`, where
  `flat` uses the threshold learned in training. The columns are
  `index,real_class,predicted_class,p_rise,p_fall`.
- **Next-value model** (trained with `--forecast`): predicts values, as the
  vanilla RNN does, with the same columns and printed error. FILE needs more
  values than the window.

**`--forecast N`** (1 to 100000), together with `--data`, trains a different
network: instead of a class, its single linear output is the size of the next
change, learned with a squared-error loss. Adding that change to the last
value gives the next value. The program compares the test error with that of
always repeating the last value, then continues the series by N values as
described for the [vanilla RNN](#vanilla-rnn).

- The run is named `dnn_value_...`, such as `dnn_value_c_timeseries`, so it
  does not overwrite the classifier's files.
- With `--load`, `--forecast` needs a model that was trained with it.
- Each value rests on the forecasts before it, so errors add up. On
  `data/timeseries.csv` the first 10 to 20 values are useful; after about 50
  the forecast can be worse than repeating the last value. Compare a few
  `--seed` values to see how far they agree.

### Vanilla RNN

```sh
cd rnn
gcc -std=c99 -O2 -Wall -Wextra rnn_numpy.c ../common/timeseries.c \
    ../common/results.c ../common/cli.c ../common/history.c -o rnn_numpy -lm
./rnn_numpy                            # synthetic series
./rnn_numpy --data ../data/timeseries.csv
python rnn_numpy.py
python rnn_numpy.py --data ../data/timeseries.csv --epochs 5
python simple_rnn_numpy.py             # second, Python-only example
python simple_rnn_numpy.py --data ../data/timeseries.csv --epochs 5
python simple_rnn_numpy.py --history ../results/simple_rnn_history.jsonl
./rnn_numpy --data ../data/timeseries.csv --forecast 50
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--data FILE` | time series to learn | synthetic |
| `--train-ratio X` | fraction used for training | 0.8 |
| `--epochs N` | training passes | 25 (`simple_rnn_numpy.py`: 30) |
| `--csv FILE` | also save test predictions to this file (C only) | none |
| `--grad-check` | verify gradients, no training (C only) | off |
| `--history FILE` | record training for the [viewer](#watching-a-network-learn) | none |
| `--history-every N` | epochs between snapshots; needs `--history` | 1 |
| `--forecast N` | forecast N values after the data, 1 to 100000; see below | none |

The Python programs take much longer than the C one on large files. Both show
a plot at the end if a display is available.

**`--predict FILE`** runs the network on another time series. The values are
normalized with the mean and standard deviation of the training data, then
every value is predicted from the 20 values before it (25 for
`simple_rnn_numpy.py`), so FILE needs at least that many values. The last row
is the forecast of the value after the end of the file. The columns are
`index,value,real_next_value,predicted_next_value`, in the units of FILE. The
program prints the mean squared error on the values it could check and the
forecast, for example `Next value after the data: -0.766627`. A model trained
on the synthetic series can also be used on a CSV file.

**`--forecast N`** continues a series by N values, one after another. The
first value is predicted from the last 20 values of the series (25 for
`simple_rnn_numpy.py`). Each forecast value then joins the window, and the
oldest value leaves it, to predict the next one. From the second value on,
the network therefore builds on its own forecasts instead of real data, so
errors can grow with every step.

- After training, the program continues the training data file (all of it,
  training and test part, or the synthetic series) into
  `results/<run>_forecast.csv`, such as `rnn_c_timeseries_forecast.csv`.
- With `--predict FILE`, also with `--load`, it continues FILE as well, into
  `results/<run>_on_<FILE>_forecast.csv`.

A forecast file has the columns `index,forecast`. `index` continues the
positions of the series (the first forecast after a file of 10000 values has
index 10000), and the values are in the units of the data. The program prints
the last forecast, for example
`Forecast of 50 values after the data, the last: -0.776036`. The first
forecast value equals the last row of the `--predict` predictions file.
`--forecast` cannot be combined with `--grad-check`.

### LSTM and GRU

```sh
cd lstm
gcc -std=c99 -O2 -Wall -Wextra lstm_gru.c ../common/timeseries.c \
    ../common/results.c ../common/cli.c ../common/history.c -o lstm_gru -lm
./lstm_gru                             # train both models
./lstm_gru --model gru --epochs 10
./lstm_gru --model gru --history ../results/gru_history.jsonl
./lstm_gru --model gru --forecast 50
python lstm_gru.py
python lstm_gru.py --model lstm --data ../data/timeseries.csv
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--model lstm\|gru\|both` | architecture to train | `both` |
| `--data FILE` | time series to learn | `data/timeseries.csv` |
| `--train-ratio X` | fraction used for training | 0.9 |
| `--epochs N` | training passes | 30 |
| `--batch-size N` | samples per update | 32 |
| `--learning-rate X` | Adam step size | 0.001 |
| `--hidden-size N` | hidden units | 8 |
| `--sequence-length N` | past values per input | 20 |
| `--rollout K` | values each training window predicts in a row, 1 to 1000; see below | 1 |
| `--grad-check` | verify gradients, no training (C only) | off |
| `--history FILE` | record training for the [viewer](#watching-a-network-learn); needs `--model lstm` or `gru` | none |
| `--history-every N` | epochs between snapshots; needs `--history` | 1 |
| `--forecast N` | forecast N values after the data, 1 to 100000; see below | none |

**`--predict FILE`** works as for the vanilla RNN: FILE is a time series,
normalized with the training mean and standard deviation, every value is
predicted from the `--sequence-length` values before it, and the last row is
the forecast after the end of the file. FILE needs at least
`--sequence-length` values. The columns and the printed error and forecast are
the same. With `--load`, the architecture, hidden size and sequence length
come from the parameter file. While training with `--model both`, both models
predict, each into its own file (`lstm_c_timeseries_on_<FILE>_predictions.csv`
and `gru_c_timeseries_on_<FILE>_predictions.csv`).

**`--forecast N`** works as for the vanilla RNN, with a window of
`--sequence-length` values (with `--load`, the length saved in the parameter
file). With `--model both`, each model writes its own forecast, such as
`lstm_c_timeseries_forecast.csv` and `gru_c_timeseries_forecast.csv`.

**`--rollout K`** trains for `--forecast`. Normally each training window
predicts only the next value, so the network never sees its own errors in its
input, and a forecast drifts away after a few dozen values. With `--rollout
K`, each window predicts K values in a row, each fed back as input as in a
forecast, and the loss is the squared error averaged over the K steps. The
printed train and test MSE and the history loss measure the same K-step error.
Training takes K or more times longer (about 15 times for K = 10 in C). `--grad-check --rollout K` also checks
the gradient through the fed-back predictions.

### Linear autoregression

```sh
cd linear_ar_optimized
gcc -std=c99 -O2 -Wall -Wextra linear_ar_optimized.c ../common/timeseries.c \
    ../common/results.c ../common/cli.c ../common/least_squares.c \
    -o linear_ar_optimized -lm
./linear_ar_optimized                  # fit and report
./linear_ar_optimized --window 10 --forecast 200
python linear_ar_optimized.py
python linear_ar_optimized.py --data ../data/timeseries.csv --forecast 200
```

One linear neuron, with no hidden layer and no activation, predicts the next
value from the previous `--window` values. On `data/timeseries.csv` it beats
the LSTM and GRU by far: that series is a sum of a few sine waves, which obey
an exact linear recurrence, so the forecast error stays at rounding level
(about 1e-17, normalized) even 200 steps ahead. The
[math guide](linear_ar_optimized/linear_autoregression_math_guide.html)
explains why.

There are no epochs: the weights with the least squared error are computed
directly. The C program does it by hand with Givens rotations, which stay
accurate where the simpler normal equations fail; Python calls
`numpy.linalg.lstsq`. Training takes milliseconds, about a second for 400,000
values.

| Option | Meaning | Default |
| --- | --- | --- |
| `--data FILE` | time series to learn | `data/timeseries.csv` |
| `--train-ratio X` | fraction used for training | 0.9 |
| `--window N` | past values per prediction, 1 to 1000; training needs more than `2N` values | 50 |
| `--forecast N` | forecast N values after the data, 1 to 100000 | none |

The program prints the train and test error next to the error of repeating
the last value, and the error of forecasts 1, 10 and 50 steps ahead, started
from every position of the test part. A model is worth something only where
it beats that baseline; on price data that moves like a random walk, such as
market prices, it does not.

`--predict FILE` and `--forecast N` work as for the
[vanilla RNN](#vanilla-rnn), with a window of `--window` values. The
parameter files of the C and Python programs are the same, so either one can
`--load` the other's. There is no `--history`, because there is no training
over epochs to replay.

### Forecasting MLP and temporal convolutional network

```sh
cd mlp_optimized
gcc -std=c99 -O2 -Wall -Wextra mlp_optimized.c ../common/timeseries.c \
    ../common/results.c ../common/cli.c ../common/least_squares.c \
    ../common/optimizer.c ../common/block_training.c ../common/history.c \
    -o mlp_optimized -lm
./mlp_optimized --forecast 200
python mlp_optimized.py --forecast 200

cd ../tcn_optimized
gcc -std=c99 -O2 -Wall -Wextra tcn_optimized.c ../common/timeseries.c \
    ../common/results.c ../common/cli.c ../common/optimizer.c \
    ../common/block_training.c ../common/history.c -o tcn_optimized -lm
./tcn_optimized --forecast 200
python tcn_optimized.py --forecast 200
```

Two networks built for forecasting many values ahead. Both predict the next
`--horizon` values at once instead of one, so a forecast feeds its
predictions back as input only once per block and errors build up less.
Both start from a sensible forecast instead of noise, and both are written
out by hand in C and in NumPy, with a `--grad-check`.

- **`mlp_optimized`**: a linear part fitted by least squares, as in the
  [linear autoregression](#linear-autoregression), plus an MLP with two tanh
  layers that learns what the linear part misses. The output layer of the
  MLP starts at zero, so training starts from the linear forecast. A small
  ridge penalty keeps the linear weights small; without it, on a nonlinear
  series, the fed-back corrections get amplified until the forecast
  explodes. ([math guide](mlp_optimized/mlp_optimized_math_guide.html))
- **`tcn_optimized`**: causal convolutions with dilations 1, 2, 4, ... and
  residual connections, enough levels to see the whole window. It sees the
  window relative to its last value and predicts the change from it,
  starting from "repeat the last value". Every position is computed
  independently, unlike the steps of an RNN.
  ([math guide](tcn_optimized/temporal_convolutional_network_math_guide.html))

| Option | Meaning | Default |
| --- | --- | --- |
| `--data FILE` | time series to learn | `data/timeseries.csv` |
| `--train-ratio X` | fraction used for training | 0.9 |
| `--window N` | past values per prediction, up to 1000 (MLP: at least 2) | MLP 50, TCN 64 |
| `--horizon H` | values predicted at once, 1 to 1000 | 10 |
| `--hidden-size N` | MLP only: units per hidden layer | 32 |
| `--ridge X` | MLP only: penalty on the squared linear weights, 0 to 1 | 0.001 |
| `--channels N` | TCN only: values per time step inside the network | 16 |
| `--epochs N` | training passes | 30 |
| `--batch-size N` | samples per update | 32 |
| `--learning-rate X` | Adam step size | 0.001 |
| `--seed N` | random initialization and order | 42 |
| `--grad-check` | compare the backward pass with numerical gradients, no training | off |
| `--forecast N` | forecast N values after the data, 1 to 100000 | none |
| `--history FILE` | record training for the [viewer](#watching-a-network-learn) | none |
| `--history-every N` | epochs between snapshots; needs `--history` | 1 |

Like the linear autoregression, both print the error of forecasts 1, 10 and
50 steps ahead, started from every test position, next to repeating the last
value; the MLP also prints the test error of its linear part alone.
`--predict FILE` and `--forecast N` work as for the
[vanilla RNN](#vanilla-rnn); each row of the predictions file holds the first
value of the block predicted from the window before it. The C and Python
parameter files are the same, so either program can `--load` the other's.
The C and Python versions draw different random numbers, so their results
differ a little.

`--history FILE` records the training for the
[viewer](#watching-a-network-learn), every epoch unless `--history-every N`
says otherwise, with the test error as validation loss. The MLP's file holds
its MLP (layers N − 1, M, M, H), not the fixed linear part; the TCN's file
holds its convolutions along time, one grid per layer.

Forecast error (normalized MSE, Python, default options) on
`data/timeseries.csv` and on a chaotic Mackey-Glass series, a standard
nonlinear test that a linear model cannot capture:

| Model | timeseries, 10 steps | timeseries, 50 steps | Mackey-Glass, 10 steps | Mackey-Glass, 50 steps |
| --- | --- | --- | --- | --- |
| Repeat last value | 0.18 | 2.3 | 1.6 | 0.52 |
| GRU (`lstm/`) | 0.020 | 2.5 | | |
| Linear autoregression | 3e-17 | 2e-17 | 0.096 | 0.40 |
| Forecasting MLP | 8e-10 | 3e-9 | 0.00026 | 0.0067 |
| TCN | 3e-5 | 0.008 | 0.0008 | 0.010 |

The linear model is exact on the sum of sine waves; on the chaotic series
the MLP and the TCN are 60 times better than it 50 steps ahead. Training
takes a few seconds for the MLP and about a minute for the TCN.

### Transformer

```sh
cd transformer
gcc -std=c99 -O2 -Wall -Wextra transformer.c ../common/timeseries.c \
    ../common/results.c ../common/cli.c ../common/optimizer.c \
    ../common/block_training.c ../common/history.c -o transformer -lm
./transformer --forecast 200
./transformer --grad-check
python transformer.py --forecast 200
```

Cuts the window into patches, turns each into a token, and lets the tokens
exchange information through attention. Like the two networks above it
predicts `--horizon` values at once, starts from "repeat the last value" and
is written out by hand in C and in NumPy. It also divides each window by its
own size, so calm and wild periods look alike.
([math guide](transformer/transformer_math_guide.html))

It takes the options of the [TCN](#forecasting-mlp-and-temporal-convolutional-network)
except `--channels`, `--history` and `--history-every` (the viewer cannot draw
attention), and adds:

| Option | Meaning | Default |
| --- | --- | --- |
| `--patch P` | values per token; must divide `--window` | 4 |
| `--width D` | numbers per token inside the network, 1 to 256 | 32 |
| `--heads N` | attention heads; must divide `--width` | 4 |
| `--layers N` | attention and feed-forward layers, 1 to 8 | 2 |

With the default options its error 50 steps ahead (normalized MSE, Python) is
0.006 on `data/timeseries.csv`, against 2.3 for repeating the last value, and
0.016 against 0.56 on a Mackey-Glass series. Training takes about two minutes
in Python.

### Comparing the forecasts

`comparison/compare_forecasts.py` loads the parameter files of any trained
forecasting networks and scores them alike: same test positions, same units,
1 to 50 steps ahead, next to repeating the last value. It needs NumPy and
PyTorch; its header comment explains the measures and options.

```sh
cd comparison
python compare_forecasts.py --data ../data/timeseries.csv \
    --output ../results/comparison.json \
    "Transformer=../results/transformer_py_timeseries_params.txt" \
    "TCN=../results/tcn_optimized_py_timeseries_params.txt"
```

[docs/market-forecast-comparison.html](docs/market-forecast-comparison.html)
reports such a comparison of all networks on `market_data_02.csv`.

### Convolutional network (image classification)

No images are included. Provide a dataset with the same three class folders in
`train` and `validation`:

```
dataset/
    train/
        class_1/   class_2/   class_3/
    validation/
        class_1/   class_2/   class_3/
```

```sh
cd convolutional_nn
gcc -std=c99 -O3 -march=native -Wall -Wextra cnn_classifier.c \
    ../common/results.c ../common/history.c ../common/logic.c \
    -o cnn_classifier -lm
./cnn_classifier --data-dir ./dataset --epochs 15
./cnn_classifier --data-dir ./dataset --history ../results/cnn_history.jsonl
./cnn_classifier --load ../results/cnn_c_dataset_params.bin --predict image.ppm
python cnn_classifier.py --data-dir ./dataset --epochs 15
python cnn_classifier.py --data-dir ./dataset \
    --history ../results/cnn_history.jsonl
python cnn_classifier.py --load ../results/cnn_py_dataset_params.pth \
    --predict new_images/
```

`--history FILE` records the training for the
[viewer](#watching-a-network-learn); `--history-every N` sets the epochs
between snapshots (default: about 50 snapshots in the run). Only the
convolution filters are recorded, because the dense layers hold too many
weights for a file a browser can open.

The C build above reads only PPM (P6) images. For JPG, PNG and BMP, put
[`stb_image.h`](https://github.com/nothings/stb) next to the source file and
add `-DUSE_STB` to the compile command.

Both versions also accept `--batch-size`, `--learning-rate` and `--output`
(where to save the model instead of `results/`). Python additionally has
`--workers`. `--model` still works as another name for `--load`. The two model
file formats are not interchangeable.

**`--predict PATH`** classifies one image or every image in a folder and its
subfolders (`.ppm`, `.jpg`, `.jpeg`, `.png`, `.bmp`; only `.ppm` in the C build
without `-DUSE_STB`). Each image is resized to 32×32 first. The results go to
`results/<run>_on_<PATH>_predictions.csv` with the columns
`image,real_class,predicted_class`, then the probability of each class. An
image counts as labelled when a folder on its path is named after a class
(the one nearest the file wins); `real_class` is empty otherwise. The accuracy
on the labelled images is printed. For a single image the program also prints
every class with its probability, most likely first. After training, the
`validation` folder is classified the same way into `<run>_predictions.csv`.

## Saving, loading and predicting

Every program saves what it learned and what it predicted in `results/`, and
accepts the same two options:

| Option | Meaning |
| --- | --- |
| `--predict FILE` | run the model on a new data set |
| `--load PARAMS` | use saved parameters instead of training |

`--load` needs `--predict` and takes no training options; the next-value
predictors also accept `--forecast` with it. `--predict` can also be given
while training.

```sh
cd multilayer
./mlp --logic ../data/or.csv --predict ../data/or_test.csv   # train, then use
./mlp --load ../results/mlp_c_or_params.txt \
    --predict ../data/or_test.csv                            # use again
```

The environment variable `NEURAL_RESULTS_DIR` names another folder to write to
instead of `results/`; it must exist.

A run is named after the network, the language and the training data, such as
`mlp_c_or`. Running it again overwrites its files.

| File in `results/` | Content |
| --- | --- |
| `<run>_params.txt` | learned parameters and the settings needed to use them (CNN: `.bin` or `.pth`) |
| `<run>_predictions.csv` | results on the training table, the test part of the series or the validation images |
| `<run>_on_<data>_predictions.csv` | results on the `--predict` data |
| `<run>_forecast.csv`, `<run>_on_<data>_forecast.csv` | `--forecast` values after the training data or the `--predict` data (RNN, LSTM, GRU, deep network, linear autoregression) |

The file given to `--predict` must match what the model learned. Each
network's section above describes exactly what it reads, writes and prints;
in short:

- **Logic models** read `x1,x2` or `x1,x2,target` rows. Inputs may be any
  number from 0 to 1. Accuracy is printed when targets are present. The deep
  network's default XOR and AND model has two outputs, so it takes `x1,x2` or
  `x1,x2,xor,and`.
- **Time-series models** read a time-series file and prepare it with the
  scaling learned in training.

### Columns of the prediction files

| Models | Columns |
| --- | --- |
| Logic gates | `x1,x2,real_class,predicted_class,output` (no `real_class` if the data has no targets; one column per output for the deep network) |
| Next-value predictors (RNN, LSTM, GRU, deep network with `--forecast`, linear autoregression) | `index,value,real_next_value,predicted_next_value` |
| Time-series classifiers (multilayer, deep) | `index,real_class,predicted_class,` then the probability of each output |
| CNN | `image,real_class,predicted_class,` then the probability of each class |

For predictors, `index` counts the values of the file from 0 and is the
position of `value`; the real next value is the one after it. The last row is
the forecast of the value after the end of the file, so its real value is
empty. For classifiers, `index` is the position of the value whose change is
classified, and in the last row `real_class` is empty for the same reason. Values are in
the units of the data file.

Parameter files can be moved between the C and Python versions of the
perceptron, 2-2-1, multilayer, deep and vanilla RNN networks. LSTM, GRU and
CNN files cannot, and `simple_rnn_numpy.py` has no C version.

## Watching a network learn

Some programs can record their training and the viewer replays it: the
perceptron, the 2-2-1 network, the multilayer perceptron, the deep network and
the vanilla RNN (`rnn_numpy` and `simple_rnn_numpy.py`), LSTM/GRU and the
CNN.

```sh
cd multilayer
./mlp --activation tanh --history ../results/mlp_history.jsonl
python mlp.py --activation tanh --history ../results/mlp_history.jsonl
```

The other networks take the same two options, for example
`./perceptron --history ../results/perceptron_history.jsonl`. The RNN records
every epoch by default, and the viewer adds a grid of its recurrent weights
(LSTM and GRU: one grid per gate). For the CNN the viewer shows each
convolution layer's filters as a grid, and validation loss and accuracy
beside the training curves. The TCN's filters run along time, so their rows
name the taps (t, t − 4, ...); the forecasting MLP is drawn as its MLP part.
Both show the test loss beside the training loss.

Then open `viewer/index.html` in a browser, choose the history file or drop it
on the page. No server, build or internet connection is needed;
`viewer/samples/mlp_xor.jsonl` is an example.

| Option | Meaning | Default |
| --- | --- | --- |
| `--history FILE` | record training in this file | none |
| `--history-every N` | epochs between snapshots | 100 for XOR (the 2-2-1 network 300, the perceptron 1), 1 with `--data` |

`--history` cannot be combined with `--load`. The page shows the network with
connection width and colour for each weight (solid blue is positive, dashed
red negative), the loss and accuracy curves, and for logic gates the answer for
each input. It has play, pause, step, a slider and a speed control; Space, the
arrow keys, Home and End also work, and clicking a chart jumps to that epoch.

`node --test viewer/tests/` runs the tests of the file reader.

## Time-series files

A time-series file is a CSV with one observation per line, oldest first. The
value is read from the **last column**, and a header line is optional:

```
t,value
0,0.11985638
1,0.17820972
```

The first part of the file is used for training and the rest for testing
(`--train-ratio`). The file must be long enough to give both parts at least one
input window.

- **Predictors** (RNN, LSTM, GRU) normalize values using the training part.
  They do poorly when test values lie far outside the training range, as with a
  strong trend. The linear autoregression is an exception for straight trends,
  which follow the linear rule x_t = 2 x_{t-1} - x_{t-2}.
- **Classifiers** (multilayer and deep network) look at the changes between
  neighbouring values and report test accuracy next to the accuracy of always
  guessing the most common class.
- **The deep network with `--forecast`** also looks at the changes, and
  predicts the next one, so a trend outside the training range matters less.

## Logic gate files

`data/and.csv`, `data/or.csv` and `data/xor.csv` hold the complete truth table
of each gate: two inputs and the expected output.

```
x1,x2,target
0,0,0
0,1,1
```

AND and OR are linearly separable, so a single perceptron can learn them. XOR
is not, and needs a network with a hidden layer.

The perceptron, 2-2-1, multilayer and deep networks read them with `--logic`.
Do not pass them to `--data`, which expects a time series. You can write your
own table in the same format, with every field 0 or 1.

`data/and_test.csv`, `data/or_test.csv` and `data/xor_test.csv` each hold 100
test samples with fractional inputs from 0 to 1. The target is the gate applied
to the inputs after rounding at 0.5 (0.5 and above counts as 1). Use them with
`--predict`; `--logic` accepts only 0 and 1 and trains on what it reads.

## Contributing

Coding rules, including those for AI coding agents, are in
[AGENTS.md](AGENTS.md).
