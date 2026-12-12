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

Image *image_resize_28(const Image *src) {
    int target_w = 28;
    int target_h = 28;
    
    Image *out = image_create(target_w, target_h);
    if (!out) {
        return NULL;
    }

    float scale_x = (float)src->w / target_w;
    float scale_y = (float)src->h / target_h;

    for (int j = 0; j < target_h; j++) {
        for (int i = 0; i < target_w; i++) {
            // Position of the src img
            float gx = i * scale_x;
            float gy = j * scale_y;

            // Coordonnates of the 4 pixels around
            int gxi = (int)gx;
            int gyi = (int)gy;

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

            // Fills the pixels in out
            out->data[j * target_w + i] = (unsigned char)value;
        }
    }

    return out;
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
