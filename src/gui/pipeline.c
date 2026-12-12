#include "pipeline.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The OCR network only does inference here, so the backward functions and the
// loss are never called. They still have to exist because the API stores them.
static void lrelu_forward(float *Z, float *A, size_t n){
    for (size_t i = 0; i < n; i++){
        A[i] = fmaxf(0.001f * Z[i], Z[i]);
    }
}

static void lrelu_backward(float *dA, float *Z, float *A, float *dZ, size_t n){
    (void)A;
    for (size_t i = 0; i < n; i++){
        dZ[i] = dA[i] * (Z[i] > 0.0f ? 1.0f : 0.001f);
    }
}

static void identity_forward(float *Z, float *A, size_t n){
    for (size_t i = 0; i < n; i++){
        A[i] = Z[i];
    }
}

static void identity_backward(float *dA, float *Z, float *A, float *dZ, size_t n){
    (void)Z;
    (void)A;
    for (size_t i = 0; i < n; i++){
        dZ[i] = dA[i];
    }
}

static float dummy_loss(float *pred, float *target, size_t n){
    (void)pred;
    (void)target;
    (void)n;
    return 0.0f;
}

static void dummy_loss_backward(float *pred, float *target, float *dA, size_t n){
    (void)pred;
    (void)target;
    for (size_t i = 0; i < n; i++){
        dA[i] = 0.0f;
    }
}

static char *dup_string(const char *s){
    if (!s){
        return NULL;
    }
    size_t len = strlen(s);
    char *out = malloc(len + 1);
    if (!out){
        return NULL;
    }
    memcpy(out, s, len + 1);
    return out;
}

static char *dup_upper(const char *s){
    char *out = dup_string(s);
    if (!out){
        return NULL;
    }
    for (char *p = out; *p; p++){
        *p = (char)toupper((unsigned char)*p);
    }
    return out;
}

// The model file starts with the number of layers, so we can build an
// activation array that matches whatever model the user passes.
static struct neural_network *load_ocr_model(const char *path){
    FILE *file = fopen(path, "rb");
    if (!file){
        return NULL;
    }
    size_t n_layers = 0;
    if (fread(&n_layers, sizeof(size_t), 1, file) != 1
        || n_layers < 2 || n_layers > 256){
        fclose(file);
        return NULL;
    }
    fclose(file);

    Activation *activations = calloc(n_layers - 1, sizeof(Activation));
    if (!activations){
        return NULL;
    }
    for (size_t i = 0; i < n_layers - 1; i++){
        activations[i].forward = lrelu_forward;
        activations[i].backward = lrelu_backward;
    }
    activations[n_layers - 2].forward = identity_forward;
    activations[n_layers - 2].backward = identity_backward;

    Loss loss = {dummy_loss, dummy_loss_backward};
    struct neural_network *nn = load_model((char *)path, loss, activations);
    free(activations);
    return nn;
}

// Crop the letter to its ink, put it on a white square, resize it to 18x18 and
// center it in a 28x28 image. This matches the training data much better than
// feeding the whole cell straight to the network.
static Image *normalize_letter(const Image *cell, int ink_threshold,
                               int pad, int target){
    int min_x = cell->w;
    int min_y = cell->h;
    int max_x = -1;
    int max_y = -1;

    for (int y = 0; y < cell->h; y++){
        for (int x = 0; x < cell->w; x++){
            if (cell->data[y * cell->w + x] < ink_threshold){
                if (x < min_x){
                    min_x = x;
                }
                if (x > max_x){
                    max_x = x;
                }
                if (y < min_y){
                    min_y = y;
                }
                if (y > max_y){
                    max_y = y;
                }
            }
        }
    }
    if (max_x < 0){
        return NULL;        // empty cell
    }

    // Keep a small white border around the ink so the resize does not clip
    // the extremities of wide letters such as M or W.
    min_x -= pad;
    min_y -= pad;
    max_x += pad;
    max_y += pad;
    if (min_x < 0){
        min_x = 0;
    }
    if (min_y < 0){
        min_y = 0;
    }
    if (max_x >= cell->w){
        max_x = cell->w - 1;
    }
    if (max_y >= cell->h){
        max_y = cell->h - 1;
    }

    int w = max_x - min_x + 1;
    int h = max_y - min_y + 1;
    int side = (w > h) ? w : h;

    Image *square = image_create(side, side);
    if (!square){
        return NULL;
    }
    memset(square->data, 255, (size_t)side * side);
    int ox = (side - w) / 2;
    int oy = (side - h) / 2;
    for (int y = 0; y < h; y++){
        for (int x = 0; x < w; x++){
            square->data[(oy + y) * side + ox + x] =
                cell->data[(min_y + y) * cell->w + min_x + x];
        }
    }

    Image *small = image_resize_to(square, target, target);
    free_image(square);
    if (!small){
        return NULL;
    }

    Image *canvas = image_create(28, 28);
    if (!canvas){
        free_image(small);
        return NULL;
    }
    memset(canvas->data, 255, 28 * 28);
    int cx = (28 - target) / 2;
    int cy = (28 - target) / 2;
    for (int y = 0; y < target; y++){
        for (int x = 0; x < target; x++){
            canvas->data[(cy + y) * 28 + cx + x] = small->data[y * target + x];
        }
    }
    free_image(small);
    return canvas;
}

static char predict_letter(Pipeline *p, const Image *cell, int from_word_list){
    if (!p->ocr_ok || !p->nn || !p->caches){
        return '?';
    }

    // The grid cells and the word-list letters have slightly different
    // stroke sizes, so they use their own normalisation settings.
    Image *normalized = from_word_list
        ? normalize_letter(cell, 64, 2, 21)
        : normalize_letter(cell, 96, 2, 20);
    if (!normalized){
        return '?';
    }

    float input[784];
    for (int i = 0; i < 784; i++){
        input[i] = (normalized->data[i] < 128) ? 1.0f : 0.0f;
    }
    free_image(normalized);

    forward(p->nn, input, p->caches);

    float *out = p->caches[p->nn->len].A;
    size_t count = p->nn->output_neural_len;
    size_t best = 0;
    for (size_t i = 1; i < count; i++){
        if (out[i] > out[best]){
            best = i;
        }
    }
    if (best >= 26){
        return '?';
    }
    return (char)('A' + best);
}

static char *ocr_word(Pipeline *p, const Word *word){
    if (word->count <= 0){
        return NULL;
    }
    char *text = malloc((size_t)word->count + 1);
    if (!text){
        return NULL;
    }
    for (int i = 0; i < word->count; i++){
        text[i] = predict_letter(p, word->letters[i], 1);
    }
    text[word->count] = '\0';
    return text;
}

static void free_string_array(char **array, int count){
    if (!array){
        return;
    }
    for (int i = 0; i < count; i++){
        free(array[i]);
    }
    free(array);
}

static int copy_targets(Pipeline *p, char **words, int count){
    p->targets = calloc(count, sizeof(char *));
    if (!p->targets){
        return -1;
    }
    for (int i = 0; i < count; i++){
        p->targets[i] = dup_upper(words[i]);
        if (!p->targets[i]){
            free_string_array(p->targets, i);
            p->targets = NULL;
            return -1;
        }
    }
    p->target_count = count;
    return 0;
}

// If the caller did not give a reference word list, use what the OCR read.
static int targets_from_ocr(Pipeline *p){
    int count = 0;
    for (int i = 0; i < p->ocr_word_count; i++){
        if (p->ocr_words[i] && p->ocr_words[i][0] != '\0'){
            count++;
        }
    }
    if (count == 0){
        return 0;
    }
    p->targets = calloc(count, sizeof(char *));
    if (!p->targets){
        return -1;
    }
    int out = 0;
    for (int i = 0; i < p->ocr_word_count; i++){
        if (p->ocr_words[i] && p->ocr_words[i][0] != '\0'){
            p->targets[out] = dup_upper(p->ocr_words[i]);
            if (!p->targets[out]){
                free_string_array(p->targets, out);
                p->targets = NULL;
                return -1;
            }
            out++;
        }
    }
    p->target_count = out;
    return 0;
}

static int solve_targets(Pipeline *p){
    if (p->target_count <= 0){
        return 0;
    }
    p->results = calloc(p->target_count, sizeof(SolveResult));
    if (!p->results){
        return -1;
    }
    for (int i = 0; i < p->target_count; i++){
        p->results[i].word = p->targets[i];
        int out[4];
        if (solve(&p->grid, p->targets[i], out)){
            p->results[i].found = 1;
            p->results[i].x0 = out[0];
            p->results[i].y0 = out[1];
            p->results[i].x1 = out[2];
            p->results[i].y1 = out[3];
        }
    }
    return 0;
}

Pipeline *pipeline_run(const char *image_path, const char *model_path,
                       char **targets, int target_count){
    Pipeline *p = calloc(1, sizeof(Pipeline));
    if (!p){
        return NULL;
    }

    Image *img = image_load(image_path);
    if (!img){
        fprintf(stderr, "pipeline: cannot load image '%s'\n", image_path);
        pipeline_free(p);
        return NULL;
    }

    Image *clean = median_filter(img, 1);
    free_image(img);
    if (!clean){
        pipeline_free(p);
        return NULL;
    }
    Image *contrasted = stretch_contrast(clean);
    free_image(clean);
    if (!contrasted){
        pipeline_free(p);
        return NULL;
    }

    int t0 = otsu_treshold(contrasted);
    Image *bin0 = treshold(contrasted, t0);
    if (!bin0){
        free_image(contrasted);
        pipeline_free(p);
        return NULL;
    }
    p->skew_angle = estimate_skew_angle(bin0);
    free_image(bin0);

    Image *straight = image_rotate(contrasted, p->skew_angle, 255);
    free_image(contrasted);
    if (!straight){
        pipeline_free(p);
        return NULL;
    }
    int t = otsu_treshold(straight);
    Image *bin = treshold(straight, t);
    if (!bin){
        free_image(straight);
        pipeline_free(p);
        return NULL;
    }
    p->source = straight;
    p->binary = bin;

    int found = detect_grid_lines(bin, &p->cols, &p->ncols, &p->rows, &p->nrows);
    if (found == 0
        && !(lines_are_regular(p->cols, p->ncols)
             && lines_are_regular(p->rows, p->nrows))){
        free(p->cols);
        free(p->rows);
        p->cols = NULL;
        p->rows = NULL;
        found = -1;
    }
    if (found != 0){
        found = detect_grid_from_letters(bin, &p->cols, &p->ncols,
                                         &p->rows, &p->nrows);
    }
    if (found != 0){
        fprintf(stderr, "pipeline: no grid detected\n");
        pipeline_free(p);
        return NULL;
    }

    p->cells = extract_cells(straight, p->cols, p->ncols, p->rows, p->nrows);
    p->word_images = extract_words(straight, bin, p->cols, p->ncols,
                                   p->rows, p->nrows);
    if (!p->cells){
        fprintf(stderr, "pipeline: cannot extract grid cells\n");
        pipeline_free(p);
        return NULL;
    }

    p->grid_rows = p->cells->rows;
    p->grid_cols = p->cells->cols;
    p->grid.rows = p->cells->rows;
    p->grid.cols = p->cells->cols;
    if (p->grid.rows > MAX_SIZE || p->grid.cols > MAX_SIZE){
        fprintf(stderr, "pipeline: grid is too big\n");
        pipeline_free(p);
        return NULL;
    }

    p->nn = load_ocr_model(model_path);
    if (p->nn){
        p->caches = create_caches(p->nn);
        p->ocr_ok = (p->caches != NULL && p->nn->len > 0
                     && p->nn->layers[0].in == 784);
    }
    if (!p->ocr_ok){
        fprintf(stderr, "pipeline: OCR model '%s' could not be used\n",
                model_path);
    }

    for (int r = 0; r < p->grid.rows; r++){
        for (int c = 0; c < p->grid.cols; c++){
            p->grid.grid[r][c] = p->ocr_ok
                ? predict_letter(p, p->cells->cells[r][c], 0) : '?';
        }
    }

    if (p->word_images && p->word_images->count > 0){
        p->ocr_word_count = p->word_images->count;
        p->ocr_words = calloc((size_t)p->ocr_word_count, sizeof(char *));
        if (!p->ocr_words){
            pipeline_free(p);
            return NULL;
        }
        for (int i = 0; i < p->ocr_word_count; i++){
            p->ocr_words[i] = ocr_word(p, &p->word_images->words[i]);
        }
    }

    if (target_count > 0 && targets){
        if (copy_targets(p, targets, target_count) != 0){
            pipeline_free(p);
            return NULL;
        }
    } else {
        if (targets_from_ocr(p) != 0){
            pipeline_free(p);
            return NULL;
        }
    }

    if (solve_targets(p) != 0){
        pipeline_free(p);
        return NULL;
    }

    return p;
}

void pipeline_free(Pipeline *p){
    if (!p){
        return;
    }
    free_string_array(p->ocr_words, p->ocr_word_count);
    free_string_array(p->targets, p->target_count);
    free(p->results);       // the word pointers belong to p->targets
    free_word_list(p->word_images);
    free_cell_grid(p->cells);
    if (p->caches){
        destroy_caches(p->caches, p->nn->len + 1);
    }
    if (p->nn){
        destroy_nn(p->nn);
    }
    free(p->cols);
    free(p->rows);
    free_image(p->binary);
    free_image(p->source);
    free(p);
}
