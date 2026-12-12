#include "pipeline.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    OCR_SQUARE = 0,
    OCR_WH = 1
} OcrMode;

typedef struct {
    OcrMode mode;
    int ink;
    int pad;
    int target;   // side of the resized square pane
    int tw, th;   // size of the resized rectangular pane
} OcrConfig;

#define WORD_CONFIG_COUNT 3
#define GRID_CONFIG_COUNT 2

// The word-list letters and the grid letters have different stroke sizes, and
// no single normalisation works for every screenshot, so we try a few and keep
// the one the solver agrees with the most.
static const OcrConfig WORD_CONFIGS[WORD_CONFIG_COUNT] = {
    {OCR_SQUARE, 64, 2, 21, 0, 0},
    {OCR_SQUARE, 128, 2, 24, 0, 0},
    {OCR_WH, 128, 1, 0, 18, 20},
};

static const OcrConfig GRID_CONFIGS[GRID_CONFIG_COUNT] = {
    {OCR_SQUARE, 96, 2, 20, 0, 0},
    {OCR_WH, 128, 1, 0, 18, 20},
};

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

static Image *normalize_letter_wh(const Image *cell, int ink_threshold,
                                  int pad, int tw, int th){
    int min_x = cell->w;
    int min_y = cell->h;
    int max_x = -1;
    int max_y = -1;

    for (int y = 0; y < cell->h; y++){
        for (int x = 0; x < cell->w; x++){
            if (cell->data[y * cell->w + x] < ink_threshold){
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
            }
        }
    }
    if (max_x < 0){
        return NULL;
    }

    min_x -= pad;
    min_y -= pad;
    max_x += pad;
    max_y += pad;
    if (min_x < 0) min_x = 0;
    if (min_y < 0) min_y = 0;
    if (max_x >= cell->w) max_x = cell->w - 1;
    if (max_y >= cell->h) max_y = cell->h - 1;

    int w = max_x - min_x + 1;
    int h = max_y - min_y + 1;
    Image *crop = image_create(w, h);
    if (!crop){
        return NULL;
    }
    for (int y = 0; y < h; y++){
        for (int x = 0; x < w; x++){
            crop->data[y * w + x] =
                cell->data[(min_y + y) * cell->w + min_x + x];
        }
    }

    Image *small = image_resize_to(crop, tw, th);
    free_image(crop);
    if (!small){
        return NULL;
    }

    Image *canvas = image_create(28, 28);
    if (!canvas){
        free_image(small);
        return NULL;
    }
    memset(canvas->data, 255, 28 * 28);
    int cx = (28 - tw) / 2;
    int cy = (28 - th) / 2;
    for (int y = 0; y < th; y++){
        for (int x = 0; x < tw; x++){
            canvas->data[(cy + y) * 28 + cx + x] = small->data[y * tw + x];
        }
    }
    free_image(small);
    return canvas;
}

static char predict_letter_cfg(Pipeline *p, const Image *cell,
                               const OcrConfig *cfg){
    if (!p->ocr_ok || !p->nn || !p->caches){
        return '?';
    }

    Image *normalized = NULL;
    if (cfg->mode == OCR_WH){
        normalized = normalize_letter_wh(cell, cfg->ink, cfg->pad,
                                        cfg->tw, cfg->th);
    } else {
        normalized = normalize_letter(cell, cfg->ink, cfg->pad, cfg->target);
    }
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

static char *ocr_word_cfg(Pipeline *p, const Word *word,
                          const OcrConfig *cfg){
    if (word->count <= 0){
        return NULL;
    }
    char *text = malloc((size_t)word->count + 1);
    if (!text){
        return NULL;
    }
    for (int i = 0; i < word->count; i++){
        text[i] = predict_letter_cfg(p, word->letters[i], cfg);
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

static void predict_probs_cfg(Pipeline *p, const Image *cell,
                              const OcrConfig *cfg, float probs[26]){
    for (int i = 0; i < 26; i++){
        probs[i] = 0.0f;
    }
    if (!p->ocr_ok || !p->nn || !p->caches){
        return;
    }

    Image *normalized = NULL;
    if (cfg->mode == OCR_WH){
        normalized = normalize_letter_wh(cell, cfg->ink, cfg->pad,
                                        cfg->tw, cfg->th);
    } else {
        normalized = normalize_letter(cell, cfg->ink, cfg->pad, cfg->target);
    }
    if (!normalized){
        return;
    }

    float input[784];
    for (int i = 0; i < 784; i++){
        input[i] = (normalized->data[i] < 128) ? 1.0f : 0.0f;
    }
    free_image(normalized);

    forward(p->nn, input, p->caches);
    float *out = p->caches[p->nn->len].A;
    size_t count = p->nn->output_neural_len;
    double sum = 0.0;
    for (size_t i = 0; i < count && i < 26; i++){
        sum += exp((double)out[i]);
    }
    if (sum <= 0.0){
        return;
    }
    for (size_t i = 0; i < count && i < 26; i++){
        probs[i] = (float)(exp((double)out[i]) / sum);
    }
}

static void build_grid_cfg(Pipeline *p, const OcrConfig *cfg, Grid *out){
    out->rows = p->cells->rows;
    out->cols = p->cells->cols;
    for (int r = 0; r < out->rows; r++){
        for (int c = 0; c < out->cols; c++){
            out->grid[r][c] = predict_letter_cfg(p, p->cells->cells[r][c],
                                                 cfg);
        }
    }
}

static int count_found(const Grid *grid, char **words, int count){
    int found = 0;
    for (int i = 0; i < count; i++){
        if (!words[i] || words[i][0] == '\0'){
            continue;
        }
        int out[4];
        if (solve(grid, words[i], out)){
            found++;
        }
    }
    return found;
}

// When the OCR text is close to the real word but not exact, the solver cannot
// match it. Search the grid for the most likely path instead, so the answer is
// still located. The word keeps the OCR spelling, but the line is useful.
static void probability_fallback(Pipeline *p, const OcrConfig *cfg){
    int rows = p->grid.rows;
    int cols = p->grid.cols;
    if (rows <= 0 || cols <= 0){
        return;
    }

    int missing = 0;
    for (int i = 0; i < p->target_count; i++){
        if (!p->results[i].found){
            missing++;
        }
    }
    if (missing == 0){
        return;
    }

    float (*probs)[26] = malloc((size_t)rows * cols * sizeof(*probs));
    if (!probs){
        return;
    }
    for (int r = 0; r < rows; r++){
        for (int c = 0; c < cols; c++){
            predict_probs_cfg(p, p->cells->cells[r][c], cfg,
                              probs[r * cols + c]);
        }
    }

    static const int dirs[8][2] = {
        {0, 1}, {1, 0}, {0, -1}, {-1, 0},
        {1, 1}, {1, -1}, {-1, 1}, {-1, -1}
    };

    for (int i = 0; i < p->target_count; i++){
        if (p->results[i].found){
            continue;
        }
        const char *word = p->targets[i];
        if (!word){
            continue;
        }
        int len = (int)strlen(word);
        if (len <= 0 || len > MAX_SIZE){
            continue;
        }

        double best = -1e300;
        int best_r = -1;
        int best_c = -1;
        int best_d = -1;
        for (int r = 0; r < rows; r++){
            for (int c = 0; c < cols; c++){
                for (int d = 0; d < 8; d++){
                    int dr = dirs[d][0];
                    int dc = dirs[d][1];
                    int er = r + dr * (len - 1);
                    int ec = c + dc * (len - 1);
                    if (er < 0 || er >= rows || ec < 0 || ec >= cols){
                        continue;
                    }
                    double score = 0.0;
                    int rr = r;
                    int cc = c;
                    for (int k = 0; k < len; k++){
                        int ch = word[k] - 'A';
                        if (ch < 0 || ch >= 26){
                            score = -1e300;
                            break;
                        }
                        double pr = probs[rr * cols + cc][ch];
                        if (pr < 1e-12){
                            pr = 1e-12;
                        }
                        score += log(pr);
                        rr += dr;
                        cc += dc;
                    }
                    if (score > best){
                        best = score;
                        best_r = r;
                        best_c = c;
                        best_d = d;
                    }
                }
            }
        }

        if (best_r >= 0 && best / len > -4.0){
            int dr = dirs[best_d][0];
            int dc = dirs[best_d][1];
            p->results[i].found = 1;
            p->results[i].x0 = best_c;
            p->results[i].y0 = best_r;
            p->results[i].x1 = best_c + dc * (len - 1);
            p->results[i].y1 = best_r + dr * (len - 1);
        }
    }
    free(probs);
}

static int solve_targets(Pipeline *p, const OcrConfig *grid_cfg){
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
    probability_fallback(p, grid_cfg);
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

    int word_count = (p->word_images && p->word_images->count > 0)
                     ? p->word_images->count : 0;

    char **word_texts[WORD_CONFIG_COUNT] = {0};
    for (int wc = 0; wc < WORD_CONFIG_COUNT; wc++){
        if (word_count == 0){
            break;
        }
        word_texts[wc] = calloc((size_t)word_count, sizeof(char *));
        if (!word_texts[wc]){
            for (int j = 0; j < wc; j++){
                free_string_array(word_texts[j], word_count);
            }
            pipeline_free(p);
            return NULL;
        }
        for (int i = 0; i < word_count; i++){
            word_texts[wc][i] = ocr_word_cfg(p, &p->word_images->words[i],
                                             &WORD_CONFIGS[wc]);
        }
    }

    Grid *grids = calloc(GRID_CONFIG_COUNT, sizeof(Grid));
    if (!grids){
        for (int wc = 0; wc < WORD_CONFIG_COUNT; wc++){
            free_string_array(word_texts[wc], word_count);
        }
        pipeline_free(p);
        return NULL;
    }
    for (int gc = 0; gc < GRID_CONFIG_COUNT; gc++){
        build_grid_cfg(p, &GRID_CONFIGS[gc], &grids[gc]);
    }

    int best_word = -1;
    int best_grid = 0;
    int best_matches = -1;

    if (target_count > 0 && targets){
        for (int gc = 0; gc < GRID_CONFIG_COUNT; gc++){
            int matches = count_found(&grids[gc], targets, target_count);
            if (matches > best_matches){
                best_matches = matches;
                best_grid = gc;
            }
        }
        int best_word_matches = -1;
        for (int wc = 0; wc < WORD_CONFIG_COUNT; wc++){
            if (word_count == 0){
                break;
            }
            int matches = count_found(&grids[best_grid], word_texts[wc],
                                      word_count);
            if (matches > best_word_matches){
                best_word_matches = matches;
                best_word = wc;
            }
        }
    } else {
        for (int wc = 0; wc < WORD_CONFIG_COUNT; wc++){
            if (word_count == 0){
                break;
            }
            for (int gc = 0; gc < GRID_CONFIG_COUNT; gc++){
                int matches = count_found(&grids[gc], word_texts[wc],
                                          word_count);
                if (matches > best_matches){
                    best_matches = matches;
                    best_word = wc;
                    best_grid = gc;
                }
            }
        }
    }

    p->grid = grids[best_grid];
    free(grids);

    if (word_count > 0 && best_word >= 0){
        p->ocr_words = word_texts[best_word];
        p->ocr_word_count = word_count;
        word_texts[best_word] = NULL;
    }
    for (int wc = 0; wc < WORD_CONFIG_COUNT; wc++){
        if (word_texts[wc]){
            free_string_array(word_texts[wc], word_count);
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

    if (solve_targets(p, &GRID_CONFIGS[best_grid]) != 0){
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
