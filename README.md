# Neural networks from scratch

Small neural networks written to be read, most of them in both C and Python.
Each network's folder also holds an HTML guide to its mathematics.

| Folder | Network | Default task | Time-series input |
| --- | --- | --- | --- |
| `single_perceptron/` | Perceptron | AND gate | no |
| `dual_perceptron/` | 2-2-1 network | XOR | no |
| `multilayer/` | Multilayer perceptron | XOR | classify: rise or not |
| `deep_nn/` | Deep network | XOR and AND | classify: rise, fall or flat |
| `rnn/` | Vanilla RNN | predict a synthetic series | predict next value |
| `lstm/` | LSTM and GRU | predict `data/timeseries.csv` | predict next value |
| `convolutional_nn/` | CNN | classify images in 3 classes | no |

## Requirements

**C:** a C99 compiler such as GCC. No libraries beyond the standard math
library (the CNN also uses POSIX directory functions).

**Python:** Python 3 with the packages for the networks you want to run. A
virtual environment keeps them separate from the system:

```sh
python3 -m venv ~/.venvs/neural
source ~/.venvs/neural/bin/activate
pip install numpy matplotlib          # all networks except LSTM/GRU and CNN
pip install torch torchvision pillow  # LSTM/GRU and CNN
```

## Compile and run

Run the commands for a network **from inside its folder**. Each block below
starts from the project root.

### Perceptron

```sh
cd single_perceptron
gcc -std=c99 -O2 -Wall -Wextra perceptron.c ../common/logic.c -o perceptron
./perceptron                           # learn AND
./perceptron --logic ../data/or.csv
python perceptron.py
python perceptron.py --logic ../data/or.csv
```

### 2-2-1 XOR network

```sh
cd dual_perceptron
gcc -std=c99 -O2 -Wall -Wextra xor_2_2_1.c ../common/logic.c \
    ../common/cli.c -o xor_2_2_1 -lm
./xor_2_2_1                           # learn XOR
./xor_2_2_1 --logic ../data/and.csv
./xor_2_2_1 --seed 3                  # different initial weights
python xor_2_2_1.py
python xor_2_2_1.py --logic ../data/and.csv
```

### Multilayer perceptron

```sh
cd multilayer
gcc -std=c99 -O2 -Wall -Wextra mlp.c ../common/timeseries.c ../common/logic.c \
    ../common/cli.c -o mlp -lm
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
| `--epochs N` | training passes | 30 |
| `--train-ratio X` | fraction used for training | 0.9 |

`--window`, `--epochs` and `--train-ratio` require `--data`. `--logic` and
`--data` cannot be combined.

With ReLU, XOR often fails to train because some initial weights get stuck. Use
`--activation tanh`, or try another `--seed`.

### Deep network

```sh
cd deep_nn
gcc -std=c99 -O2 -Wall -Wextra dnn.c ../common/timeseries.c ../common/logic.c \
    ../common/cli.c -o dnn -lm
./dnn                                  # learn XOR and AND
./dnn --data ../data/timeseries.csv    # classify a time series
./dnn --logic ../data/or.csv
python dnn.py
python dnn.py --logic ../data/or.csv
python dnn.py --data ../data/timeseries.csv
```

Options (C and Python): `--seed`, `--logic`, `--data`, `--window`, `--epochs`
and `--train-ratio`, as for the multilayer perceptron. With `--logic` the
network has one output instead of two.

### Vanilla RNN

```sh
cd rnn
gcc -std=c99 -O2 -Wall -Wextra rnn_numpy.c ../common/timeseries.c \
    ../common/cli.c -o rnn_numpy -lm
./rnn_numpy                            # synthetic series
./rnn_numpy --data ../data/timeseries.csv
python rnn_numpy.py
python rnn_numpy.py --data ../data/timeseries.csv --epochs 5
python simple_rnn_numpy.py             # second, Python-only example
python simple_rnn_numpy.py --data ../data/timeseries.csv --epochs 5
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--data FILE` | time series to learn | synthetic |
| `--train-ratio X` | fraction used for training | 0.8 |
| `--epochs N` | training passes | 25 (`simple_rnn_numpy.py`: 30) |
| `--csv FILE` | save test predictions (C only) | none |
| `--grad-check` | verify gradients, no training (C only) | off |

The Python programs take much longer than the C one on large files. Both show
a plot at the end if a display is available.

### LSTM and GRU

```sh
cd lstm
gcc -std=c99 -O2 -Wall -Wextra lstm_gru.c ../common/timeseries.c \
    ../common/cli.c -o lstm_gru -lm
./lstm_gru                             # train both models
./lstm_gru --model gru --epochs 10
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
| `--grad-check` | verify gradients, no training (C only) | off |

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
    -o cnn_classifier -lm
./cnn_classifier --data-dir ./dataset --epochs 15
./cnn_classifier --predict image.ppm --model cnn_model.bin
python cnn_classifier.py --data-dir ./dataset --epochs 15
```

The C build above reads only PPM (P6) images. For JPG, PNG and BMP, put
[`stb_image.h`](https://github.com/nothings/stb) next to the source file and
add `-DUSE_STB` to the compile command.

Both versions also accept `--batch-size`, `--learning-rate` and `--output`
(where to save the model). Python additionally has `--workers`. The two model
file formats are not interchangeable.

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
  strong trend.
- **Classifiers** (multilayer and deep network) look at the changes between
  neighbouring values and report test accuracy next to the accuracy of always
  guessing the most common class.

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
to the inputs after rounding at 0.5 (0.5 and above counts as 1). No program
reads them yet: `--logic` accepts only 0 and 1 and trains on what it reads.

## Contributing

Coding rules, including those for AI coding agents, are in
[AGENTS.md](AGENTS.md).
