/*
 * Small convolutional neural network in plain C
 * =============================================
 *
 * C counterpart of cnn_classifier.py, for 3-class image classification.
 *
 *     Input        3 x 32 x 32 RGB image
 *     Conv 3x3     16 filters, padding 1, ReLU, 2x2 max pool  -> 16 x 16 x 16
 *     Conv 3x3     32 filters, padding 1, ReLU, 2x2 max pool  -> 32 x 8 x 8
 *     Linear       2048 -> 64, ReLU
 *     Linear       64 -> 3 logits
 *
 * Trained with cross-entropy loss and Adam on the CPU.
 *
 * Dataset layout (the same three class folders in both):
 *     dataset/train/<class>/...
 *     dataset/validation/<class>/...
 *
 * The learned parameters and predictions are saved in ../results (see
 * ../common/results.h). --predict classifies an image or a folder of images,
 * and --load uses saved parameters instead of training.
 *
 * Build, PPM (P6) images only, no dependencies:
 *     gcc -std=c99 -O3 -march=native -Wall -Wextra cnn_classifier.c \
 *         ../common/results.c ../common/history.c ../common/logic.c \
 *         -o cnn_classifier -lm
 *
 * Build with JPG, PNG and BMP support: put stb_image.h
 * (https://github.com/nothings/stb) next to this file and add -DUSE_STB.
 *
 * Train:
 *     ./cnn_classifier --data-dir ./dataset --epochs 15
 *
 * Record the filters and the loss for the viewer in ../viewer (the dense
 * layers are too large to record):
 *     ./cnn_classifier --data-dir ./dataset --history ../results/cnn.jsonl
 *
 * Classify new images with saved parameters:
 *     ./cnn_classifier --load ../results/cnn_c_dataset_params.bin \
 *         --predict image.jpg
 *
 * The saved model is this program's own format, not a PyTorch .pth file.
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#include "../common/history.h"
#include "../common/results.h"

#ifdef USE_STB
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#endif

#define KERNEL_SIZE 3
#define KERNEL_AREA (KERNEL_SIZE * KERNEL_SIZE)
#define SIZE 32
#define CHANNELS 3
#define C1 16
#define C2 32
#define FLAT (C2 * 8 * 8)
#define HIDDEN 64
#define CLASSES 3
#define IMAGE_VALUES (CHANNELS * SIZE * SIZE)
#define NAME_LENGTH 256
#define PATH_LENGTH 4096

/* All parameters live in one array so that Adam is a single loop.
 * Weights use PyTorch's ordering: [out][in][row][column] and [out][in]. */
enum {
    W1 = 0,
    B1 = W1 + C1 * CHANNELS * 9,
    W2 = B1 + C1,
    B2 = W2 + C2 * C1 * 9,
    W3 = B2 + C2,
    B3 = W3 + HIDDEN * FLAT,
    W4 = B3 + HIDDEN,
    B4 = W4 + CLASSES * HIDDEN,
    PARAM_COUNT = B4 + CLASSES
};

typedef struct {
    float params[PARAM_COUNT];
    float grads[PARAM_COUNT];
    float adam_m[PARAM_COUNT];
    float adam_v[PARAM_COUNT];
    long adam_step;

    /* Values saved by the forward pass for backpropagation. */
    float conv1[C1 * SIZE * SIZE];      /* after ReLU */
    float pool1[C1 * 16 * 16];
    float conv2[C2 * 16 * 16];          /* after ReLU */
    float pool2[FLAT];
    int from1[C1 * 16 * 16];            /* which input each max came from */
    int from2[FLAT];
    float hidden[HIDDEN];               /* after ReLU */
    float logits[CLASSES];
} CNN;

typedef struct {
    float *images;                      /* count x IMAGE_VALUES */
    int *labels;
    int count, capacity;
    char classes[CLASSES][NAME_LENGTH];
} Dataset;

static void die(const char *message, const char *detail)
{
    fprintf(stderr, "Error: %s%s%s\n", message,
            detail ? ": " : "", detail ? detail : "");
    exit(EXIT_FAILURE);
}

static void *xrealloc(void *old, size_t size)
{
    void *p = realloc(old, size);
    if (!p)
        die("out of memory", NULL);
    return p;
}

/* ------------------------------------------------------------------ */
/* Image loading and preprocessing                                    */
/* ------------------------------------------------------------------ */

/* Next decimal number in a PPM header, skipping spaces and # comments. */
static int ppm_number(FILE *file)
{
    int c = fgetc(file);

    while (c == '#' || isspace(c)) {
        if (c == '#')
            while (c != '\n' && c != EOF)
                c = fgetc(file);
        c = fgetc(file);
    }

    int value = 0, digits = 0;
    while (isdigit(c) && value <= 100000) {
        value = value * 10 + (c - '0');
        digits++;
        c = fgetc(file);
    }
    return digits && isspace(c) ? value : -1;
}

/* Returns width x height x 3 bytes, or NULL if the file is not usable. */
static unsigned char *load_ppm(const char *path, int *width, int *height)
{
    FILE *file = fopen(path, "rb");
    unsigned char *pixels = NULL;

    if (!file)
        return NULL;

    if (fgetc(file) == 'P' && fgetc(file) == '6') {
        int w = ppm_number(file);
        int h = ppm_number(file);
        int max = ppm_number(file);

        if (w > 0 && h > 0 && w <= 16384 && h <= 16384 && max == 255) {
            size_t size = (size_t)w * h * CHANNELS;

            pixels = xrealloc(NULL, size);
            if (fread(pixels, 1, size, file) == size) {
                *width = w;
                *height = h;
            } else {
                free(pixels);
                pixels = NULL;
            }
        }
    }

    fclose(file);
    return pixels;
}

static unsigned char *load_rgb(const char *path, int *width, int *height)
{
#ifdef USE_STB
    int channels;
    return stbi_load(path, width, height, &channels, CHANNELS);
#else
    return load_ppm(path, width, height);
#endif
}

/*
 * Resample one line of pixels to SIZE values with a triangle filter that
 * widens when shrinking (antialiasing). This is the bilinear method Pillow
 * uses, including its fixed-point rounding.
 */
static void resample_line(const unsigned char *in, int in_size, int in_step,
                          unsigned char *out, int out_step)
{
    double scale = (double)in_size / SIZE;
    double filter_scale = scale > 1.0 ? scale : 1.0;
    double *weights = xrealloc(NULL,
                               (2 * (size_t)filter_scale + 4) * sizeof(double));

    for (int o = 0; o < SIZE; o++) {
        double center = (o + 0.5) * scale;
        int first = (int)(center - filter_scale + 0.5);
        int last = (int)(center + filter_scale + 0.5);
        double total = 0.0;

        if (first < 0)
            first = 0;
        if (last > in_size)
            last = in_size;

        for (int i = first; i < last; i++) {
            double distance = fabs((i - center + 0.5) / filter_scale);

            weights[i - first] = distance < 1.0 ? 1.0 - distance : 0.0;
            total += weights[i - first];
        }

        long long sum = 1 << 21;
        for (int i = first; i < last; i++) {
            int fixed = (int)(0.5 + weights[i - first] / total * (1 << 22));
            sum += (long long)in[i * in_step] * fixed;
        }

        sum >>= 22;
        out[o * out_step] = (unsigned char)(sum > 255 ? 255 : sum);
    }
    free(weights);
}

/* Load, resize to 32x32, scale to [0, 1] and normalize to [-1, 1]. */
static void load_image(const char *path, float *out)
{
    int width, height;
    unsigned char *pixels = load_rgb(path, &width, &height);

    if (!pixels) {
#ifdef USE_STB
        die("cannot read image", path);
#else
        die("cannot read image (only 8-bit P6 PPM is supported; "
            "build with -DUSE_STB for JPG/PNG/BMP)", path);
#endif
    }

    unsigned char *narrow = xrealloc(NULL, (size_t)height * SIZE * CHANNELS);
    unsigned char small[SIZE * SIZE * CHANNELS];

    for (int y = 0; y < height; y++)
        for (int c = 0; c < CHANNELS; c++)
            resample_line(pixels + (size_t)y * width * CHANNELS + c, width,
                          CHANNELS,
                          narrow + (size_t)y * SIZE * CHANNELS + c, CHANNELS);

    for (int x = 0; x < SIZE; x++)
        for (int c = 0; c < CHANNELS; c++)
            resample_line(narrow + x * CHANNELS + c, height, SIZE * CHANNELS,
                          small + x * CHANNELS + c, SIZE * CHANNELS);

    /* Interleaved RGB bytes -> channel planes */
    for (int c = 0; c < CHANNELS; c++)
        for (int i = 0; i < SIZE * SIZE; i++)
            out[c * SIZE * SIZE + i] =
                (small[i * CHANNELS + c] / 255.0f - 0.5f) / 0.5f;

    free(narrow);
    free(pixels);   /* stb_image also allocates with malloc */
}

/* ------------------------------------------------------------------ */
/* Dataset                                                            */
/* ------------------------------------------------------------------ */

static int compare_names(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

/* Sorted names of the entries in a directory, ignoring hidden ones. */
static char **list_directory(const char *path, int *count)
{
    DIR *directory = opendir(path);
    char **names = NULL;
    struct dirent *entry;

    if (!directory)
        die("cannot open directory", path);

    *count = 0;
    while ((entry = readdir(directory)) != NULL) {
        if (entry->d_name[0] == '.')
            continue;
        names = xrealloc(names, (*count + 1) * sizeof(*names));
        names[*count] = xrealloc(NULL, strlen(entry->d_name) + 1);
        strcpy(names[(*count)++], entry->d_name);
    }
    closedir(directory);

    if (*count > 1)
        qsort(names, *count, sizeof(*names), compare_names);
    return names;
}

static void free_names(char **names, int count)
{
    for (int i = 0; i < count; i++)
        free(names[i]);
    free(names);
}

static void join_path(char *out, const char *directory, const char *name)
{
    if (snprintf(out, PATH_LENGTH, "%s/%s", directory, name) >= PATH_LENGTH)
        die("path too long", directory);
}

static int is_directory(const char *path)
{
    struct stat info;
    return stat(path, &info) == 0 && S_ISDIR(info.st_mode);
}

static int is_image_name(const char *name)
{
    static const char *extensions[] = {".ppm", ".jpg", ".jpeg", ".png", ".bmp"};
    const char *dot = strrchr(name, '.');

    for (int i = 0; dot && i < 5; i++)
        if (strcasecmp(dot, extensions[i]) == 0)
            return 1;
    return 0;
}

/* Add every image below a class folder, including subfolders. */
static void add_images(Dataset *data, const char *directory, int label)
{
    int count;
    char **names = list_directory(directory, &count);

    for (int i = 0; i < count; i++) {
        char path[PATH_LENGTH];
        join_path(path, directory, names[i]);

        if (is_directory(path)) {
            add_images(data, path, label);
        } else if (is_image_name(names[i])) {
            if (data->count == data->capacity) {
                data->capacity = data->capacity ? 2 * data->capacity : 64;
                data->images = xrealloc(data->images, (size_t)data->capacity
                                        * IMAGE_VALUES * sizeof(float));
                data->labels = xrealloc(data->labels,
                                        data->capacity * sizeof(int));
            }
            load_image(path, data->images
                       + (size_t)data->count * IMAGE_VALUES);
            data->labels[data->count++] = label;
        }
    }
    free_names(names, count);
}

/* Class labels follow the sorted folder names, as in torchvision. */
static void load_dataset(Dataset *data, const char *directory)
{
    int count, classes = 0;
    char **names = list_directory(directory, &count);

    memset(data, 0, sizeof(*data));

    for (int i = 0; i < count; i++) {
        char path[PATH_LENGTH];
        join_path(path, directory, names[i]);

        if (!is_directory(path))
            continue;
        if (classes == CLASSES || strlen(names[i]) >= NAME_LENGTH)
            die("expected exactly 3 class folders", directory);

        strcpy(data->classes[classes], names[i]);

        int before = data->count;
        add_images(data, path, classes++);
        if (data->count == before)
            die("class folder has no supported images", path);
    }
    free_names(names, count);

    if (classes != CLASSES)
        die("expected exactly 3 class folders", directory);
}

static void free_dataset(Dataset *data)
{
    free(data->images);
    free(data->labels);
}

/* ------------------------------------------------------------------ */
/* Layers                                                             */
/* ------------------------------------------------------------------ */

/* 3x3 convolution, stride 1, padding 1, on size x size feature maps. */
static void conv_forward(const float *in, int in_channels, float *out,
                         int out_channels, int size,
                         const float *weights, const float *bias)
{
    for (int o = 0; o < out_channels; o++) {
        float *map = out + o * size * size;

        for (int i = 0; i < size * size; i++)
            map[i] = bias[o];

        for (int c = 0; c < in_channels; c++) {
            for (int k = 0; k < 9; k++) {
                int dy = k / 3 - 1, dx = k % 3 - 1;
                float w = weights[(o * in_channels + c) * 9 + k];
                const float *source = in + c * size * size;

                for (int y = (dy < 0); y < size - (dy > 0); y++)
                    for (int x = (dx < 0); x < size - (dx > 0); x++)
                        map[y * size + x] +=
                            w * source[(y + dy) * size + x + dx];
            }
        }
    }
}

/* Adds the weight and bias gradients; also fills d_in unless it is NULL. */
static void conv_backward(const float *in, int in_channels,
                          const float *d_out, int out_channels, int size,
                          const float *weights, float *d_weights,
                          float *d_bias, float *d_in)
{
    if (d_in)
        memset(d_in, 0, (size_t)in_channels * size * size * sizeof(float));

    for (int o = 0; o < out_channels; o++) {
        const float *delta = d_out + o * size * size;

        for (int i = 0; i < size * size; i++)
            d_bias[o] += delta[i];

        for (int c = 0; c < in_channels; c++) {
            for (int k = 0; k < 9; k++) {
                int dy = k / 3 - 1, dx = k % 3 - 1;
                int index = (o * in_channels + c) * 9 + k;
                const float *source = in + c * size * size;
                float sum = 0.0f;

                for (int y = (dy < 0); y < size - (dy > 0); y++) {
                    for (int x = (dx < 0); x < size - (dx > 0); x++) {
                        int from = (y + dy) * size + x + dx;

                        sum += delta[y * size + x] * source[from];
                        if (d_in)
                            d_in[c * size * size + from] +=
                                delta[y * size + x] * weights[index];
                    }
                }
                d_weights[index] += sum;
            }
        }
    }
}

static void relu(float *values, int count)
{
    for (int i = 0; i < count; i++)
        if (values[i] < 0.0f)
            values[i] = 0.0f;
}

/* 2x2 max pooling with stride 2. */
static void pool_forward(const float *in, int channels, int size,
                         float *out, int *from)
{
    int half = size / 2;

    for (int c = 0; c < channels; c++) {
        for (int y = 0; y < half; y++) {
            for (int x = 0; x < half; x++) {
                int corner = c * size * size + 2 * y * size + 2 * x;
                int best = corner;
                int others[3] = {corner + 1, corner + size, corner + size + 1};

                for (int i = 0; i < 3; i++)
                    if (in[others[i]] > in[best])
                        best = others[i];

                int index = (c * half + y) * half + x;
                out[index] = in[best];
                from[index] = best;
            }
        }
    }
}

static void linear_forward(const float *in, int inputs, float *out,
                           int outputs, const float *weights,
                           const float *bias)
{
    for (int o = 0; o < outputs; o++) {
        float sum = bias[o];

        for (int i = 0; i < inputs; i++)
            sum += weights[o * inputs + i] * in[i];
        out[o] = sum;
    }
}

static void linear_backward(const float *in, int inputs, const float *d_out,
                            int outputs, const float *weights,
                            float *d_weights, float *d_bias, float *d_in)
{
    memset(d_in, 0, inputs * sizeof(float));

    for (int o = 0; o < outputs; o++) {
        d_bias[o] += d_out[o];

        for (int i = 0; i < inputs; i++) {
            d_weights[o * inputs + i] += d_out[o] * in[i];
            d_in[i] += d_out[o] * weights[o * inputs + i];
        }
    }
}

/* ------------------------------------------------------------------ */
/* Network                                                            */
/* ------------------------------------------------------------------ */

static void init_layer(float *params, int count, int fan_in)
{
    /* PyTorch's default range for both weights and biases */
    float limit = 1.0f / sqrtf((float)fan_in);

    for (int i = 0; i < count; i++)
        params[i] = limit * (2.0f * (rand() / (float)RAND_MAX) - 1.0f);
}

static CNN *cnn_create(void)
{
    CNN *net = calloc(1, sizeof(*net));
    if (!net)
        die("out of memory", NULL);

    init_layer(net->params + W1, W2 - W1, CHANNELS * 9);
    init_layer(net->params + W2, W3 - W2, C1 * 9);
    init_layer(net->params + W3, W4 - W3, FLAT);
    init_layer(net->params + W4, PARAM_COUNT - W4, HIDDEN);
    return net;
}

static void forward(CNN *net, const float *image)
{
    const float *p = net->params;

    conv_forward(image, CHANNELS, net->conv1, C1, SIZE, p + W1, p + B1);
    relu(net->conv1, C1 * SIZE * SIZE);
    pool_forward(net->conv1, C1, SIZE, net->pool1, net->from1);

    conv_forward(net->pool1, C1, net->conv2, C2, 16, p + W2, p + B2);
    relu(net->conv2, C2 * 16 * 16);
    pool_forward(net->conv2, C2, 16, net->pool2, net->from2);

    linear_forward(net->pool2, FLAT, net->hidden, HIDDEN, p + W3, p + B3);
    relu(net->hidden, HIDDEN);
    linear_forward(net->hidden, HIDDEN, net->logits, CLASSES, p + W4, p + B4);
}

static void softmax(const float *logits, float *probabilities)
{
    float largest = logits[0], total = 0.0f;

    for (int i = 1; i < CLASSES; i++)
        if (logits[i] > largest)
            largest = logits[i];

    for (int i = 0; i < CLASSES; i++) {
        probabilities[i] = expf(logits[i] - largest);
        total += probabilities[i];
    }
    for (int i = 0; i < CLASSES; i++)
        probabilities[i] /= total;
}

/* Cross-entropy of the last forward pass: log-sum-exp minus the target. */
static float cross_entropy(const CNN *net, int label)
{
    float largest = net->logits[0], total = 0.0f;

    for (int i = 1; i < CLASSES; i++)
        if (net->logits[i] > largest)
            largest = net->logits[i];
    for (int i = 0; i < CLASSES; i++)
        total += expf(net->logits[i] - largest);

    return largest + logf(total) - net->logits[label];
}

/* Add this sample's gradients, weighted by `weight` (1 / batch size). */
static void backward(CNN *net, const float *image, int label, float weight)
{
    const float *p = net->params;
    float *g = net->grads;
    float d_logits[CLASSES], d_hidden[HIDDEN];
    float d_pool2[FLAT], d_conv2[C2 * 16 * 16];
    float d_pool1[C1 * 16 * 16], d_conv1[C1 * SIZE * SIZE];

    softmax(net->logits, d_logits);
    d_logits[label] -= 1.0f;
    for (int i = 0; i < CLASSES; i++)
        d_logits[i] *= weight;

    linear_backward(net->hidden, HIDDEN, d_logits, CLASSES, p + W4,
                    g + W4, g + B4, d_hidden);
    for (int i = 0; i < HIDDEN; i++)
        if (net->hidden[i] <= 0.0f)
            d_hidden[i] = 0.0f;

    linear_backward(net->pool2, FLAT, d_hidden, HIDDEN, p + W3,
                    g + W3, g + B3, d_pool2);

    /* Max pooling passes each gradient back to the winning input. */
    memset(d_conv2, 0, sizeof(d_conv2));
    for (int i = 0; i < FLAT; i++)
        if (net->conv2[net->from2[i]] > 0.0f)
            d_conv2[net->from2[i]] = d_pool2[i];

    conv_backward(net->pool1, C1, d_conv2, C2, 16, p + W2,
                  g + W2, g + B2, d_pool1);

    memset(d_conv1, 0, sizeof(d_conv1));
    for (int i = 0; i < C1 * 16 * 16; i++)
        if (net->conv1[net->from1[i]] > 0.0f)
            d_conv1[net->from1[i]] = d_pool1[i];

    conv_backward(image, CHANNELS, d_conv1, C1, SIZE, p + W1,
                  g + W1, g + B1, NULL);
}

static void adam_update(CNN *net, double learning_rate)
{
    const double beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8;

    net->adam_step++;
    double correction1 = 1.0 - pow(beta1, (double)net->adam_step);
    double correction2 = 1.0 - pow(beta2, (double)net->adam_step);
    float step = (float)(learning_rate / correction1);
    float root = (float)(1.0 / sqrt(correction2));

    for (int i = 0; i < PARAM_COUNT; i++) {
        float g = net->grads[i];

        net->adam_m[i] = (float)beta1 * net->adam_m[i]
                       + (float)(1.0 - beta1) * g;
        net->adam_v[i] = (float)beta2 * net->adam_v[i]
                       + (float)(1.0 - beta2) * g * g;
        net->params[i] -= step * net->adam_m[i]
                        / (sqrtf(net->adam_v[i]) * root + (float)epsilon);
    }
}

static int predicted_class(const CNN *net)
{
    int best = 0;

    for (int i = 1; i < CLASSES; i++)
        if (net->logits[i] > net->logits[best])
            best = i;
    return best;
}

/* One pass over the data. Trains if order is not NULL, else evaluates. */
static void run_epoch(CNN *net, const Dataset *data, const int *order,
                      int batch_size, double learning_rate,
                      double *mean_loss, double *accuracy)
{
    double total_loss = 0.0;
    int correct = 0;

    for (int first = 0; first < data->count; ) {
        int left = data->count - first;
        int n = left < batch_size ? left : batch_size;

        if (order)
            memset(net->grads, 0, sizeof(net->grads));

        for (int s = first; s < first + n; s++) {
            int index = order ? order[s] : s;
            const float *image = data->images + (size_t)index * IMAGE_VALUES;
            int label = data->labels[index];

            forward(net, image);
            total_loss += cross_entropy(net, label);
            correct += predicted_class(net) == label;

            if (order)
                backward(net, image, label, 1.0f / n);
        }

        if (order)
            adam_update(net, learning_rate);
        first += n;
    }

    *mean_loss = total_loss / data->count;
    *accuracy = (double)correct / data->count;
}

/* ------------------------------------------------------------------ */
/* Model files                                                        */
/* ------------------------------------------------------------------ */

static const char MAGIC[8] = "CNNC001";

static void save_model(const CNN *net, char classes[][NAME_LENGTH],
                       const char *path)
{
    FILE *file = fopen(path, "wb");
    if (!file)
        die("cannot write model", path);

    int ok = fwrite(MAGIC, sizeof(MAGIC), 1, file) == 1
          && fwrite(classes, NAME_LENGTH, CLASSES, file) == CLASSES
          && fwrite(net->params, sizeof(float), PARAM_COUNT, file)
             == PARAM_COUNT;

    if (fclose(file) != 0 || !ok)
        die("cannot write model", path);
}

static void load_model(CNN *net, char classes[][NAME_LENGTH],
                       const char *path)
{
    FILE *file = fopen(path, "rb");
    char magic[sizeof(MAGIC)];

    if (!file)
        die("cannot open model", path);

    int ok = fread(magic, sizeof(magic), 1, file) == 1
          && memcmp(magic, MAGIC, sizeof(MAGIC)) == 0
          && fread(classes, NAME_LENGTH, CLASSES, file) == CLASSES
          && fread(net->params, sizeof(float), PARAM_COUNT, file)
             == PARAM_COUNT
          && fgetc(file) == EOF;
    fclose(file);

    if (!ok)
        die("not a valid model file", path);
    for (int i = 0; i < CLASSES; i++)
        classes[i][NAME_LENGTH - 1] = '\0';
}

/* ------------------------------------------------------------------ */
/* Commands                                                           */
/* ------------------------------------------------------------------ */

/* Running totals of one --predict run. */
typedef struct {
    FILE *csv;
    CNN *net;
    char classes[CLASSES][NAME_LENGTH];
    int images, labelled, correct;
} Report;

/*
 * Write a text as a quoted CSV field.
 *
 * Purpose: file names may contain commas or quotes.
 *
 * Parameters:
 *   file - CSV file being written
 *   text - the field
 */
static void write_quoted(FILE *file, const char *text)
{
    fputc('"', file);
    for (; *text; text++) {
        if (*text == '"')
            fputc('"', file);
        fputc(*text, file);
    }
    fputc('"', file);
}

/*
 * Find the true class of an image from the folders it is in.
 *
 * Purpose: measure accuracy when new images are sorted like a dataset.
 *
 * Parameters:
 *   path    - image path
 *   classes - class names of the model
 *
 * Returns: the class of the nearest folder with a class name, or -1.
 */
static int folder_class(const char *path, char classes[][NAME_LENGTH])
{
    int label = -1;

    for (const char *part = path; ; ) {
        const char *slash = strchr(part, '/');

        if (!slash)
            return label;               /* the rest is the file name */
        for (int i = 0; i < CLASSES; i++)
            if (strlen(classes[i]) == (size_t)(slash - part)
                && strncmp(part, classes[i], slash - part) == 0)
                label = i;
        part = slash + 1;
    }
}

/*
 * Print the classes of one image from most to least likely.
 *
 * Purpose: answer on the screen when a single image was asked about.
 *
 * Parameters:
 *   classes       - class names
 *   probabilities - one per class
 */
static void print_ranking(char classes[][NAME_LENGTH],
                          const float *probabilities)
{
    int printed[CLASSES] = {0};

    for (int rank = 0; rank < CLASSES; rank++) {
        int best = -1;

        for (int i = 0; i < CLASSES; i++)
            if (!printed[i]
                && (best < 0 || probabilities[i] > probabilities[best]))
                best = i;

        printed[best] = 1;
        printf("%s: %.2f%%\n", classes[best], 100.0f * probabilities[best]);
    }
}

/*
 * Classify one image and add it to the CSV file.
 *
 * Purpose: one row of the results.
 *
 * Parameters:
 *   report        - the running prediction
 *   path          - image to classify
 *   probabilities - receives one value per class
 */
static void classify_image(Report *report, const char *path,
                           float *probabilities)
{
    float image[IMAGE_VALUES];

    load_image(path, image);
    forward(report->net, image);
    softmax(report->net->logits, probabilities);

    int predicted = predicted_class(report->net);
    int actual = folder_class(path, report->classes);

    write_quoted(report->csv, path);
    fputc(',', report->csv);
    if (actual >= 0) {
        write_quoted(report->csv, report->classes[actual]);
        report->labelled++;
        report->correct += predicted == actual;
    }
    fputc(',', report->csv);
    write_quoted(report->csv, report->classes[predicted]);
    for (int i = 0; i < CLASSES; i++)
        fprintf(report->csv, ",%.6f", probabilities[i]);
    fputc('\n', report->csv);
    report->images++;
}

/*
 * Classify every image below a folder.
 *
 * Purpose: handle a whole new data set.
 *
 * Parameters:
 *   report    - the running prediction
 *   directory - folder to search, including its subfolders
 */
static void classify_folder(Report *report, const char *directory)
{
    int count;
    char **names = list_directory(directory, &count);

    for (int i = 0; i < count; i++) {
        char path[PATH_LENGTH];
        float probabilities[CLASSES];

        join_path(path, directory, names[i]);
        if (is_directory(path))
            classify_folder(report, path);
        else if (is_image_name(names[i]))
            classify_image(report, path, probabilities);
    }
    free_names(names, count);
}

/*
 * Classify an image or a folder of images and save the results.
 *
 * Purpose: the --predict option, also used for the validation images after
 * training.
 *
 * Parameters:
 *   input      - image file or folder
 *   model_path - saved parameters
 *   csv_path   - results file to write
 */
static void predict(const char *input, const char *model_path,
                    const char *csv_path)
{
    Report report = {0};

    report.net = cnn_create();
    load_model(report.net, report.classes, model_path);
    report.csv = results_create(csv_path);

    fprintf(report.csv, "image,real_class,predicted_class");
    for (int i = 0; i < CLASSES; i++) {
        fputc(',', report.csv);
        write_quoted(report.csv, report.classes[i]);
    }
    fputc('\n', report.csv);

    if (is_directory(input)) {
        classify_folder(&report, input);
    } else {
        float probabilities[CLASSES];

        classify_image(&report, input, probabilities);
        print_ranking(report.classes, probabilities);
    }
    if (report.images == 0)
        die("no supported images in", input);
    results_close(report.csv, csv_path);

    if (report.labelled > 0)
        printf("Accuracy on %d images: %.1f%%\n", report.labelled,
               100.0 * report.correct / report.labelled);
    free(report.net);
}

/* Loss and accuracy of one epoch on the training and validation images. */
typedef struct {
    double train_loss, train_accuracy;
    double validation_loss, validation_accuracy;
} Scores;

/* The two convolution layers, as the history header describes them. Image
 * filters have no dilation, so that field stays 0 and is not written. */
static const HistoryConvolution CONVOLUTIONS[] = {
    { CHANNELS, C1, KERNEL_SIZE, 0 },
    { C1, C2, KERNEL_SIZE, 0 },
};
#define CONVOLUTION_COUNT 2

/* Aim for about this many snapshots when --history-every is not given. */
#define HISTORY_SNAPSHOTS 50

/*
 * Write the filters of one convolution layer as a history snapshot field.
 *
 * Purpose: the viewer draws each filter as a column of weights. Row i of the
 * written matrix is one input value of a filter (an input channel and a
 * position in the 3 x 3 window), column j is filter j, so it reads like the
 * weights of a dense layer.
 *
 * Parameters:
 *   file    - history file, positioned inside the snapshot line
 *   weights - [filter][channel][row][column] values of the layer
 *   biases  - one bias per filter
 *   filters - number of filters
 *   inputs  - values per filter: channels x KERNEL_AREA
 */
static void write_filters(FILE *file, const float *weights,
                          const float *biases, int filters, int inputs)
{
    fputs("{\"weights\":[", file);
    for (int i = 0; i < inputs; i++) {
        fputs(i ? ",[" : "[", file);
        for (int j = 0; j < filters; j++) {
            if (j > 0)
                fputc(',', file);
            history_write_number(file, weights[j * inputs + i]);
        }
        fputc(']', file);
    }
    fputs("],\"biases\":[", file);
    for (int j = 0; j < filters; j++) {
        if (j > 0)
            fputc(',', file);
        history_write_number(file, biases[j]);
    }
    fputs("]}", file);
}

/*
 * Write one snapshot of the training to the history file.
 *
 * Purpose: record the filters and the scores after an epoch. The dense
 * layers hold 131 thousand weights, too many for a file the browser opens,
 * so only the convolution filters are recorded.
 *
 * Parameters:
 *   history - history file; nothing is written if it is disabled
 *   net     - network with the current parameters
 *   epoch   - epochs trained so far, 0 before training
 *   scores  - loss and accuracy of that epoch
 */
static void record_history(const History *history, const CNN *net, int epoch,
                           const Scores *scores)
{
    FILE *file = history->file;

    if (!file)
        return;
    history_begin_fields(history, epoch, scores->train_loss,
                         scores->train_accuracy);
    fputs(",\"validation_loss\":", file);
    history_write_number(file, scores->validation_loss);
    fprintf(file, ",\"validation_accuracy\":%.6f,\"convolutions\":[",
            scores->validation_accuracy);
    write_filters(file, net->params + W1, net->params + B1, C1,
                  CHANNELS * KERNEL_AREA);
    fputc(',', file);
    write_filters(file, net->params + W2, net->params + B2, C2,
                  C1 * KERNEL_AREA);
    fputs("]}\n", file);
}

/*
 * Train the network and save the parameters of the best epoch.
 *
 * Purpose: the --data-dir mode.
 *
 * Parameters:
 *   data_dir      - folder with train/ and validation/ class folders
 *   epochs        - number of passes over the training images
 *   batch_size    - images per parameter update
 *   learning_rate - Adam step size
 *   output        - file for the best model
 *   history_path  - history file for the viewer, or NULL for none
 *   history_every - snapshot interval in epochs, 0 to choose one
 */
static void train(const char *data_dir, int epochs, int batch_size,
                  double learning_rate, const char *output,
                  const char *history_path, int history_every)
{
    char train_dir[PATH_LENGTH], validation_dir[PATH_LENGTH];
    Dataset training, validation;

    join_path(train_dir, data_dir, "train");
    join_path(validation_dir, data_dir, "validation");
    if (!is_directory(train_dir) || !is_directory(validation_dir))
        die("expected train/ and validation/ directories in", data_dir);

    printf("Using device: cpu\n");
    load_dataset(&training, train_dir);
    load_dataset(&validation, validation_dir);

    for (int i = 0; i < CLASSES; i++)
        if (strcmp(training.classes[i], validation.classes[i]) != 0)
            die("training and validation folders must contain "
                "the same class names", NULL);

    printf("Class mapping: {0: '%s', 1: '%s', 2: '%s'}\n",
           training.classes[0], training.classes[1], training.classes[2]);
    printf("Images: %d training, %d validation\n",
           training.count, validation.count);

    CNN *net = cnn_create();
    int *order = xrealloc(NULL, training.count * sizeof(int));
    double best_accuracy = -1.0;
    History history = {0};
    Scores scores;

    /* Opened only now, so a bad dataset does not leave an empty file. */
    if (history_path) {
        history_open(&history, history_path, history_every > 0
                     ? history_every
                     : (epochs + HISTORY_SNAPSHOTS - 1) / HISTORY_SNAPSHOTS);
        history_write_header(&history, &(HistoryHeader){
            .network = "cnn", .task = "images", .activation = "relu",
            .epochs = epochs, .convolutions = CONVOLUTIONS,
            .convolution_count = CONVOLUTION_COUNT});

        /* Epoch 0: how the untrained network scores. */
        run_epoch(net, &training, NULL, batch_size, learning_rate,
                  &scores.train_loss, &scores.train_accuracy);
        run_epoch(net, &validation, NULL, batch_size, learning_rate,
                  &scores.validation_loss, &scores.validation_accuracy);
        record_history(&history, net, 0, &scores);
    }

    for (int i = 0; i < training.count; i++)
        order[i] = i;

    for (int epoch = 1; epoch <= epochs; epoch++) {
        for (int i = training.count - 1; i > 0; i--) {
            int j = rand() % (i + 1);
            int tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }

        run_epoch(net, &training, order, batch_size, learning_rate,
                  &scores.train_loss, &scores.train_accuracy);
        run_epoch(net, &validation, NULL, batch_size, learning_rate,
                  &scores.validation_loss, &scores.validation_accuracy);
        double train_loss = scores.train_loss;
        double train_accuracy = scores.train_accuracy;
        double val_loss = scores.validation_loss;
        double val_accuracy = scores.validation_accuracy;

        printf("Epoch %02d/%d | train loss: %.4f | train accuracy: %.1f%% | "
               "validation loss: %.4f | validation accuracy: %.1f%%\n",
               epoch, epochs, train_loss, 100.0 * train_accuracy,
               val_loss, 100.0 * val_accuracy);

        if (history_wanted(&history, epoch, epochs))
            record_history(&history, net, epoch, &scores);

        if (val_accuracy > best_accuracy) {
            best_accuracy = val_accuracy;
            save_model(net, training.classes, output);
            printf("  Saved best model to %s\n", output);
        }
        fflush(stdout);
    }

    printf("Best validation accuracy: %.1f%%\n", 100.0 * best_accuracy);
    printf("Training complete.\n");

    history_close(&history);
    free(order);
    free(net);
    free_dataset(&training);
    free_dataset(&validation);
}

static void usage(const char *program)
{
    fprintf(stderr,
            "Usage: %s --data-dir DIR [--epochs N] [--batch-size N]\n"
            "          [--learning-rate X] [--output FILE]\n"
            "          [--history FILE] [--history-every N]\n"
            "          [--predict IMAGE|DIR]\n"
            "       %s --load FILE --predict IMAGE|DIR\n",
            program, program);
    exit(EXIT_FAILURE);
}

static double parse_number(const char *program, const char *text,
                           double min, double max)
{
    char *end;
    double value = strtod(text, &end);

    if (end == text || *end != '\0' || !(value >= min && value <= max))
        usage(program);
    return value;
}

/*
 * Train or load a network, then classify new images if asked.
 *
 * Purpose: program entry point.
 *
 * Parameters:
 *   argc - number of arguments
 *   argv - the arguments; see the header comment
 *
 * Returns: EXIT_SUCCESS; errors exit with EXIT_FAILURE.
 */
int main(int argc, char **argv)
{
    const char *data_dir = NULL, *input = NULL;
    const char *output = NULL, *load_path = NULL, *history_path = NULL;
    int epochs = 15, batch_size = 32, history_every = 0;
    double learning_rate = 0.001;
    int training_option = 0;

    for (int a = 1; a < argc; a += 2) {
        const char *name = argv[a];

        if (a + 1 >= argc)
            usage(argv[0]);
        const char *value = argv[a + 1];

        /* --model is the older name of --load. */
        if (strcmp(name, "--load") == 0 || strcmp(name, "--model") == 0) {
            load_path = value;
            continue;
        }
        if (strcmp(name, "--predict") == 0) {
            input = value;
            continue;
        }

        training_option = 1;
        if (strcmp(name, "--data-dir") == 0)
            data_dir = value;
        else if (strcmp(name, "--epochs") == 0)
            epochs = (int)parse_number(argv[0], value, 1, 1000000);
        else if (strcmp(name, "--batch-size") == 0)
            batch_size = (int)parse_number(argv[0], value, 1, 1000000);
        else if (strcmp(name, "--learning-rate") == 0)
            learning_rate = parse_number(argv[0], value, 1e-12, 10.0);
        else if (strcmp(name, "--output") == 0)
            output = value;
        else if (strcmp(name, "--history") == 0)
            history_path = value;
        else if (strcmp(name, "--history-every") == 0)
            history_every = (int)parse_number(argv[0], value, 1, 1000000);
        else
            usage(argv[0]);
    }
    if (load_path ? training_option || !input : !data_dir)
        usage(argv[0]);
    if (history_every && !history_path)
        die("--history-every needs --history", NULL);

    srand(42);

    char run[RESULTS_PATH_SIZE], path[RESULTS_PATH_SIZE];
    char default_output[RESULTS_PATH_SIZE];

    if (load_path) {
        results_loaded_run_name(run, load_path);
    } else {
        results_run_name(run, "cnn", data_dir);
        if (snprintf(default_output, sizeof(default_output),
                     "%s/%s_params.bin", results_dir(), run)
            >= (int)sizeof(default_output))
            die("path too long", data_dir);
        load_path = output ? output : default_output;
        train(data_dir, epochs, batch_size, learning_rate, load_path,
              history_path, history_every);

        /* Record how the best model classifies the validation images. */
        char validation_dir[PATH_LENGTH];

        join_path(validation_dir, data_dir, "validation");
        results_predictions_path(path, run, NULL);
        predict(validation_dir, load_path, path);
    }

    if (input) {
        results_predictions_path(path, run, input);
        predict(input, load_path, path);
    }
    return EXIT_SUCCESS;
}
