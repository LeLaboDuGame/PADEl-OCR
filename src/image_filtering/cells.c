#include "images.h"

//returns the cropped image of the w*h rectangle of src whose top left corner is x,y
Image *image_crop(const Image *src, int x, int y, int w, int h){
    //reject empty rectangles and rectangles that stick out of the source image
    if (x < 0 || y < 0 || w <= 0 || h <= 0 || x + w > src->w || y + h > src->h){
        return NULL;
    }
    Image *out = image_create(w, h);
    if (!out){
        return NULL;
    }
    for (int j = 0; j < h; j++){
        for (int i = 0; i < w; i++){
            //pixel i,j of the output is pixel x+i,y+j of the source
            out->data[j * w + i] = src->data[(y + j) * src->w + (x + i)];
        }
    }
    return out;
}

// Bilinear resize to any size. Used both for the 28x28 cells and for the
// tighter OCR normalization (crop to the ink, then resize to a smaller square).
Image *image_resize_to(const Image *src, int target_w, int target_h) {
    if (!src || target_w <= 0 || target_h <= 0) {
        return NULL;
    }

    Image *out = image_create(target_w, target_h);
    if (!out) {
        return NULL;
    }

    float scale_x = (float)src->w / target_w;
    float scale_y = (float)src->h / target_h;

    for (int j = 0; j < target_h; j++) {
        for (int i = 0; i < target_w; i++) {
            // Sample at the centre of the source pixel (same mapping as PIL)
            float gx = (i + 0.5f) * scale_x - 0.5f;
            float gy = (j + 0.5f) * scale_y - 0.5f;
            if (gx < 0.0f) {
                gx = 0.0f;
            }
            if (gy < 0.0f) {
                gy = 0.0f;
            }

            // Coordonnates of the 4 pixels around
            int gxi = (int)gx;
            int gyi = (int)gy;
            if (gxi >= src->w) {
                gxi = src->w - 1;
            }
            if (gyi >= src->h) {
                gyi = src->h - 1;
            }

            // interpolation wheight computation
            float tx = gx - gxi;
            float ty = gy - gyi;

            // src img edge handling 
            int next_x = (gxi + 1 < src->w) ? gxi + 1 : gxi;
            int next_y = (gyi + 1 < src->h) ? gyi + 1 : gyi;

            // Gets the 4 pixels back
            unsigned char c00 = src->data[gyi * src->w + gxi];
            unsigned char c10 = src->data[gyi * src->w + next_x];
            unsigned char c01 = src->data[next_y * src->w + gxi];
            unsigned char c11 = src->data[next_y * src->w + next_x];

            // bilinear interpolation 
            float top = c00 + tx * (c10 - c00);
            float bottom = c01 + tx * (c11 - c01);
            float value = top + ty * (bottom - top);

            // Fills the pixels in out (round instead of truncate so the
            // result matches the reference bilinear resampling)
            if (value < 0.0f) {
                value = 0.0f;
            } else if (value > 255.0f) {
                value = 255.0f;
            }
            out->data[j * target_w + i] = (unsigned char)(value + 0.5f);
        }
    }

    return out;
}

Image *image_resize_28(const Image *src) {
    return image_resize_to(src, 28, 28);
}

//cuts every cell of the grid out of the grayscale image and saves each one as cells/cell_(rows)_(cols).png
int save_cells(const Image *gray, const int *cols, int ncols, const int *rows, int nrows){
    //cols and rows are the grid line positions found by detect_grid_lines so the grid has (ncols - 1) x (nrows - 1) cells
    //the margin is arbitrary but fits the first two images so its fine for now. It's based on the first cell's width and is applied to all
    int margin = (cols[1] - cols[0]) / 8;

    for (int i = 0; i < nrows - 1; i++){
        for (int j = 0; j < ncols - 1; j++){
            // the cell lies between lines j and j+1 horizontally and i and i+1 vertically and all are shrunk by the margin on each side
            int x = cols[j] + margin;
            int y = rows[i] + margin;
            int w = cols[j + 1] - cols[j] - 2 * margin;
            int h = rows[i + 1] - rows[i] - 2 * margin;

            Image *cell = image_crop(gray, x, y, w, h);
            if (!cell){
                return -1;
            }

			Image *resized_cell = image_resize_28(cell);
			free_image(cell);

			if (!resized_cell){
			    return -1;
			}
			
            char name[64];
            snprintf(name, sizeof(name), "cells/cell_%02d_%02d.png", i, j);
            image_save(resized_cell, name);
            free_image(resized_cell); // the crop is no longer needed once saved
        }
    }
    return 0;
}


// Number of ink pixels (value 0) on each row of img. The caller must free the result.
static int *ink_per_row(const Image *img){
    int *p = calloc(img->h, sizeof(int));
    if (!p){
        return NULL;
    }
    for (int y = 0; y < img->h; y++){
        for (int x = 0; x < img->w; x++){
            if (img->data[y * img->w + x] == 0){
                p[y]++;
            }
        }
    }
    return p;
}

// Number of ink pixels on each column of img. The caller must free the result.
static int *ink_per_col(const Image *img){
    int *p = calloc(img->w, sizeof(int));
    if (!p){
        return NULL;
    }
    for (int y = 0; y < img->h; y++){
        for (int x = 0; x < img->w; x++){
            if (img->data[y * img->w + x] == 0){
                p[x]++;
            }
        }
    }
    return p;
}

static int max_of(const int *p, int len){
    int m = 0;
    for (int i = 0; i < len; i++){
        if (p[i] > m){
            m = p[i];
        }
    }
    return m;
}

// Finds the runs of consecutive indices where proj[i] >= threshold.
// starts[k] / ends[k] are the first / last index (inclusive) of run k.
// Returns the number of runs; the arrays need room for len / 2 + 2 entries.
static int find_runs(const int *proj, int len, int threshold, int *starts, int *ends){
    int count = 0;
    int start = -1;
    for (int i = 0; i < len; i++){
        if (proj[i] >= threshold){
            if (start == -1){
                start = i;
            }
        } else if (start != -1){
            starts[count] = start;
            ends[count] = i - 1;
            count++;
            start = -1;
        }
    }
    if (start != -1){           // a run that reaches the last index
        starts[count] = start;
        ends[count] = len - 1;
        count++;
    }
    return count;
}

// Sets the rectangle [x0, x1] x [y0, y1] to background (255), clamped to the image.
static void erase_rect(Image *img, int x0, int y0, int x1, int y1){
    if (x0 < 0){
        x0 = 0;
    }
    if (y0 < 0){
        y0 = 0;
    }
    if (x1 > img->w - 1){
        x1 = img->w - 1;
    }
    if (y1 > img->h - 1){
        y1 = img->h - 1;
    }
    for (int y = y0; y <= y1; y++){
        for (int x = x0; x <= x1; x++){
            img->data[y * img->w + x] = 255;
        }
    }
}

// Builds a white square image of the given side and copies the rectangle
// (x, y, w, h) of src at its center. Only that rectangle is copied, so the
// neighbors of the letter never end up in the result.
// Returns NULL on failure.
static Image *letter_on_square(const Image *src, int x, int y, int w, int h, int side){
    Image *out = image_create(side, side);
    if (!out){
        return NULL;
    }
    memset(out->data, 255, (size_t)side * side);

    int ox = (side - w) / 2;    // offsets that center the rectangle in the square
    int oy = (side - h) / 2;
    for (int j = 0; j < h; j++){
        for (int i = 0; i < w; i++){
            int sx = x + i;
            int sy = y + j;
            int dx = ox + i;
            int dy = oy + j;
            if (sx < 0 || sx >= src->w || sy < 0 || sy >= src->h){
                continue;       // outside the source image
            }
            if (dx < 0 || dx >= side || dy < 0 || dy >= side){
                continue;       // outside the square (can't happen if side >= w and h)
            }
            out->data[dy * side + dx] = src->data[sy * src->w + sx];
        }
    }
    return out;
}

/*
 * Cuts the letters of one word (one line of text, rows ys..ye of the binary
 * image `work`) out of the grayscale image and saves them as
 * words/word_WW_LL.png. Returns the number of letters saved, or -1 on failure.
 */
static int save_word(const Image *gray, const Image *work, int ys, int ye, int word_index){
    int band_h = ye - ys + 1;
    Image *band = image_crop(work, 0, ys, work->w, band_h);
    if (!band){
        return -1;
    }
    int *proj = ink_per_col(band);
    free_image(band);
    if (!proj){
        return -1;
    }

    int *xs = malloc((work->w / 2 + 2) * sizeof(int));
    int *xe = malloc((work->w / 2 + 2) * sizeof(int));
    if (!xs || !xe){
        free(proj);
        free(xs);
        free(xe);
        return -1;
    }
    // A letter is a run of columns that contain ink
    int n = find_runs(proj, work->w, 1, xs, xe);
    free(proj);

    int saved = 0;
    for (int k = 0; k < n; k++){
        int bw = xe[k] - xs[k] + 1;
        if (bw < 3){
            continue;           // a speck of noise, not a letter
        }
        // One pixel of margin around the letter keeps the soft edges of the gray image
        int lw = bw + 2;
        int lh = band_h + 2;
        // The letter fills about 2/3 of the square, like in the grid cells
        int side = ((lw > lh) ? lw : lh) * 3 / 2;

        Image *letter = letter_on_square(gray, xs[k] - 1, ys - 1, lw, lh, side);
        if (!letter){
            free(xs);
            free(xe);
            return -1;
        }
        char name[64];
        snprintf(name, sizeof(name), "words/word_%02d_%02d.png", word_index, saved);
        image_save(letter, name);
        free_image(letter);
        saved++;
    }
    free(xs);
    free(xe);
    return saved;
}
/*
 * Cuts the word list out of the image: everything that is not inside the grid.
 * gray: straightened grayscale image, bin: its binary version,
 * cols / rows: grid lines (as found by detect_grid_lines or detect_grid_from_letters).
 * The "words" directory must already exist.
 * Returns the number of words found, or -1 on failure.
 */
int save_words(const Image *gray, const Image *bin, const int *cols, int ncols,
               const int *rows, int nrows){
    // Work on a copy of the binary image where the grid is erased:
    // what remains is the word list
    Image *work = image_create(bin->w, bin->h);
    if (!work){
        return -1;
    }
    memcpy(work->data, bin->data, (size_t)bin->w * bin->h);
    int pad = 4;                // also erases the border lines of the grid
    erase_rect(work, cols[0] - pad, rows[0] - pad,
               cols[ncols - 1] + pad, rows[nrows - 1] + pad);

    // Each word is a line of text: a run of rows that contain ink
    int *proj = ink_per_row(work);
    int *ys = malloc((work->h / 2 + 2) * sizeof(int));
    int *ye = malloc((work->h / 2 + 2) * sizeof(int));
    if (!proj || !ys || !ye){
        free(proj);
        free(ys);
        free(ye);
        free_image(work);
        return -1;
    }
    int threshold = max_of(proj, work->h) / 30;     // ignores specks of noise
    if (threshold < 1){
        threshold = 1;
    }
    int n = find_runs(proj, work->h, threshold, ys, ye);
    free(proj);

    int words = 0;
    int status = 0;
    for (int k = 0; k < n; k++){
        if (ye[k] - ys[k] + 1 < 8){
            continue;           // too thin to be a line of text
        }
        if (save_word(gray, work, ys[k], ye[k], words) < 0){
            status = -1;
            break;
        }
        words++;
    }
    free(ys);
    free(ye);
    free_image(work);
    return (status == 0) ? words : -1;
}

// ---------------------------------------------------------------------------
// In-memory extraction (used by the GUI)
// ---------------------------------------------------------------------------

CellGrid *extract_cells(const Image *gray, const int *cols, int ncols,
                        const int *rows, int nrows){
    if (!gray || !cols || !rows || ncols < 2 || nrows < 2){
        return NULL;
    }

    int rows_count = nrows - 1;
    int cols_count = ncols - 1;

    CellGrid *grid = malloc(sizeof(CellGrid));
    if (!grid){
        return NULL;
    }
    grid->rows = rows_count;
    grid->cols = cols_count;
    grid->cells = malloc(sizeof(Image **) * rows_count);
    if (!grid->cells){
        free(grid);
        return NULL;
    }
    for (int r = 0; r < rows_count; r++){
        grid->cells[r] = calloc(cols_count, sizeof(Image *));
        if (!grid->cells[r]){
            free_cell_grid(grid);
            return NULL;
        }
    }

    int margin = (cols[1] - cols[0]) / 8;
    for (int r = 0; r < rows_count; r++){
        for (int c = 0; c < cols_count; c++){
            int x = cols[c] + margin;
            int y = rows[r] + margin;
            int w = cols[c + 1] - cols[c] - 2 * margin;
            int h = rows[r + 1] - rows[r] - 2 * margin;

            // Keep the raw crop: the OCR normalisation crops the ink and
            // resizes it only once, which preserves thin details like the
            // middle of an 'M'.
            Image *cell = image_crop(gray, x, y, w, h);
            if (!cell){
                free_cell_grid(grid);
                return NULL;
            }
            grid->cells[r][c] = cell;
        }
    }
    return grid;
}

void free_cell_grid(CellGrid *grid){
    if (!grid){
        return;
    }
    if (grid->cells){
        for (int r = 0; r < grid->rows; r++){
            if (grid->cells[r]){
                for (int c = 0; c < grid->cols; c++){
                    free_image(grid->cells[r][c]);
                }
                free(grid->cells[r]);
            }
        }
        free(grid->cells);
    }
    free(grid);
}

static void free_word_letters(Word *w){
    if (!w){
        return;
    }
    for (int i = 0; i < w->count; i++){
        free_image(w->letters[i]);
    }
    free(w->letters);
    w->letters = NULL;
    w->count = 0;
}

static int push_letter(Word *w, int *capacity, Image *letter){
    if (w->count == *capacity){
        int new_capacity = (*capacity) ? (*capacity) * 2 : 8;
        Image **tmp = realloc(w->letters, sizeof(Image *) * new_capacity);
        if (!tmp){
            return -1;
        }
        w->letters = tmp;
        *capacity = new_capacity;
    }
    w->letters[w->count++] = letter;
    return 0;
}

// Append the letters of the current word to the list. Very short groups are
// dropped: they are usually the separators between two words in the list.
static int append_word(WordList *list, int *capacity, Word *current){
    if (current->count == 0){
        return 0;
    }
    if (current->count < 2){
        free_word_letters(current);
        return 0;
    }
    if (list->count == *capacity){
        int new_capacity = (*capacity) ? (*capacity) * 2 : 8;
        Word *tmp = realloc(list->words, sizeof(Word) * new_capacity);
        if (!tmp){
            return -1;
        }
        list->words = tmp;
        *capacity = new_capacity;
    }
    list->words[list->count++] = *current;
    current->letters = NULL;
    current->count = 0;
    return 0;
}

static int int_compare(const void *a, const void *b){
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

/*
 * Two letters can touch (for example "AY" or "TA" in some fonts), which makes
 * the column projection report a single wide run. Split those runs when they
 * are much wider than the median glyph and have a deep projection valley in
 * their central part. The valley is what separates the two letters; normal
 * wide glyphs such as M or W do not have a deep enough valley.
 */
static int split_wide_runs(int *xs, int *xe, int n, const int *proj,
                           int band_h){
    if (n <= 1){
        return n;
    }
    int *widths = malloc((size_t)n * sizeof(int));
    if (!widths){
        return n;
    }
    for (int i = 0; i < n; i++){
        widths[i] = xe[i] - xs[i] + 1;
    }
    qsort(widths, (size_t)n, sizeof(int), int_compare);
    int median;
    if (n >= 3){
        median = widths[n / 2];
    } else if (n == 2){
        median = widths[0];
    } else {
        median = band_h * 2 / 3;
    }
    free(widths);
    if (median < 1){
        median = 1;
    }

    int *out_s = malloc((size_t)(2 * n + 2) * sizeof(int));
    int *out_e = malloc((size_t)(2 * n + 2) * sizeof(int));
    if (!out_s || !out_e){
        free(out_s);
        free(out_e);
        return n;
    }

    int m = 0;
    for (int i = 0; i < n; i++){
        int s = xs[i];
        int e = xe[i];
        int w = e - s + 1;
        int split = -1;

        if (w > median * 16 / 10 && w >= 8){
            int lo = s + w / 4;
            int hi = s + (w * 3) / 4;
            int min_x = lo;
            for (int x = lo + 1; x <= hi; x++){
                if (proj[x] < proj[min_x]){
                    min_x = x;
                }
            }
            int max_v = 0;
            for (int x = s; x <= e; x++){
                if (proj[x] > max_v){
                    max_v = proj[x];
                }
            }
            if (max_v > 0 && proj[min_x] * 100 <= max_v * 35
                && min_x - s >= 3 && e - min_x >= 3){
                split = min_x;
            }
        }

        if (split > 0){
            out_s[m] = s;
            out_e[m] = split;
            m++;
            out_s[m] = split + 1;
            out_e[m] = e;
            m++;
        } else {
            out_s[m] = s;
            out_e[m] = e;
            m++;
        }
    }

    for (int i = 0; i < m; i++){
        xs[i] = out_s[i];
        xe[i] = out_e[i];
    }
    free(out_s);
    free(out_e);
    return m;
}

// Same logic as save_word(), but keeps the letters in memory instead of
// writing them to words/word_WW_LL.png. A wide gap starts a new word so the
// OCR result is split like the reference list.
static int extract_word_letters(const Image *gray, const Image *work,
                                int ys, int ye, WordList *list, int *capacity){
    int band_h = ye - ys + 1;
    Image *band = image_crop(work, 0, ys, work->w, band_h);
    if (!band){
        return -1;
    }
    int *proj = ink_per_col(band);
    if (!proj){
        free_image(band);
        return -1;
    }

    int *xs = malloc((2 * work->w + 2) * sizeof(int));
    int *xe = malloc((2 * work->w + 2) * sizeof(int));
    if (!xs || !xe){
        free(proj);
        free(xs);
        free(xe);
        free_image(band);
        return -1;
    }
    int n = find_runs(proj, work->w, 1, xs, xe);
    n = split_wide_runs(xs, xe, n, proj, band_h);
    free(proj);

    int gap_threshold = band_h * 3 / 2;
    if (gap_threshold < 4){
        gap_threshold = 4;
    }

    Word current;
    current.letters = NULL;
    current.count = 0;
    int current_capacity = 0;
    int last_xe = -1;

    for (int k = 0; k < n; k++){
        int bw = xe[k] - xs[k] + 1;
        if (bw < 3){
            continue;
        }

        // Measure the ink height of this run. A short glyph (dash, dot,
        // comma...) is a separator between two words, not a letter.
        int top = band_h;
        int bottom = -1;
        for (int x = xs[k]; x <= xe[k]; x++){
            for (int y = 0; y < band_h; y++){
                if (band->data[y * band->w + x] < 128){
                    if (y < top){
                        top = y;
                    }
                    if (y > bottom){
                        bottom = y;
                    }
                }
            }
        }
        int glyph_h = (bottom >= 0) ? bottom - top + 1 : 0;
        int is_separator = glyph_h > 0 && glyph_h < band_h / 2;

        if (is_separator || (last_xe >= 0 && xs[k] - last_xe > gap_threshold)){
            if (append_word(list, capacity, &current) != 0){
                free_word_letters(&current);
                free(xs);
                free(xe);
                free_image(band);
                return -1;
            }
            current_capacity = 0;
        }
        last_xe = xe[k];
        if (is_separator){
            continue;
        }
        int lw = bw + 2;
        int lh = band_h + 2;
        int side = ((lw > lh) ? lw : lh) * 3 / 2;
        if (side < 1){
            side = 1;
        }

        Image *letter = letter_on_square(gray, xs[k] - 1, ys - 1, lw, lh, side);
        if (!letter){
            free_word_letters(&current);
            free(xs);
            free(xe);
            free_image(band);
            return -1;
        }
        // Keep the padded square as-is: predict_letter() normalises it the
        // same way as the grid cells (single resize).
        if (push_letter(&current, &current_capacity, letter) != 0){
            free_image(letter);
            free_word_letters(&current);
            free(xs);
            free(xe);
            free_image(band);
            return -1;
        }
    }

    if (append_word(list, capacity, &current) != 0){
        free_word_letters(&current);
        free(xs);
        free(xe);
        free_image(band);
        return -1;
    }

    free(xs);
    free(xe);
    free_image(band);
    return 0;
}

WordList *extract_words(const Image *gray, const Image *bin,
                        const int *cols, int ncols,
                        const int *rows, int nrows){
    if (!gray || !bin || !cols || !rows || ncols < 2 || nrows < 2){
        return NULL;
    }

    Image *work = image_create(bin->w, bin->h);
    if (!work){
        return NULL;
    }
    memcpy(work->data, bin->data, (size_t)bin->w * bin->h);
    int pad = 4;
    erase_rect(work, cols[0] - pad, rows[0] - pad,
               cols[ncols - 1] + pad, rows[nrows - 1] + pad);

    int *proj = ink_per_row(work);
    int *ys = malloc((work->h / 2 + 2) * sizeof(int));
    int *ye = malloc((work->h / 2 + 2) * sizeof(int));
    if (!proj || !ys || !ye){
        free(proj);
        free(ys);
        free(ye);
        free_image(work);
        return NULL;
    }
    int threshold = max_of(proj, work->h) / 30;
    if (threshold < 1){
        threshold = 1;
    }
    int n = find_runs(proj, work->h, threshold, ys, ye);
    free(proj);

    WordList *list = calloc(1, sizeof(WordList));
    if (!list){
        free(ys);
        free(ye);
        free_image(work);
        return NULL;
    }

    int capacity = 0;
    for (int k = 0; k < n; k++){
        if (ye[k] - ys[k] + 1 < 8){
            continue;
        }
        if (extract_word_letters(gray, work, ys[k], ye[k],
                                 list, &capacity) != 0){
            free(ys);
            free(ye);
            free_image(work);
            free_word_list(list);
            return NULL;
        }
    }

    free(ys);
    free(ye);
    free_image(work);
    return list;
}

void free_word_list(WordList *list){
    if (!list){
        return;
    }
    for (int i = 0; i < list->count; i++){
        free_word_letters(&list->words[i]);
    }
    free(list->words);
    free(list);
}
