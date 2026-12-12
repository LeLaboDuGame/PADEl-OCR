#include "images.h"

//fills hist with the grayscale histogram of src: hist[v] = number of pixels whose gray value is exactly v (v from 0 to 255)
void compute_histogram(const Image *src, int hist[256]){
    memset(hist, 0, 256*sizeof(int)); // a local array is not zero-initialized
    int total = src->w * src->h;
    for(int i = 0; i < total; i++){
        // The pixel value is used as an index
        hist[src->data[i]]++;
    }
}

//Otsu's method is about picking the threshold that best separates the image between dark and clear pixels
//for every threshold t (0-255), pxl with a value <= t form the dark grp and the rest form the clear grp
//each t is scored with a the between-class variance which is large when the two grps are far apart and low when similar in size
//the threshold is computed with the histogram of the image, making it adapt to the image instead of being a fixed value
int otsu_treshold(const Image *src){
    int hist[256];
    compute_histogram(src, hist);

    long total = (long)src->w * src->h;
    //sum of all grey values of all the pxls
    double sum = 0;
    for (int v = 0; v < 256; v++){
        sum += (double)v * hist[v];
    }
    // we put double and long bc int isn't big enough for the kind of calculus we have to perform on pixels
    double sum_b = 0; //sum of grey on dark grp 
    long w_b = 0; //nbr pxl dark grp
    double best_var = -1; //best of variances
    int best_t = 0; //best variance threshold

    for (int t = 0; t < 256; t++){
        w_b += hist[t];
        if (w_b == 0){
            continue; //case of no dark pixels yet, empty pixel grp
        }
        long w_f = total - w_b;
        if (w_f == 0){
            break; //case of no more clear pixels, we're finished
        }
        sum_b += (double)t * hist[t];
        //grey value average fo dark and clear grp
        double m_b = sum_b / w_b;
        double m_f = (sum - sum_b) / w_f;

        double var = (double)w_b * (double)w_f * (m_b - m_f) * (m_b - m_f); //computation of interclass variance 
        if (var > best_var){
            best_var = var;
            best_t = t;
        }
    }
    return best_t;
}

//Binarizes src with threshold t and returns the result as a new image with pxls <= t becoming black and the rest becoming clear
Image *treshold(const Image *src, int t){
    Image *new_img = image_create(src->w, src->h);
    if (!new_img){
        return NULL;
    }
    int total = src->w * src->h;
    for (int i = 0; i < total; i++){
        // Each pixel is processed independently, so a flat loop is enough
        if (src->data[i] <= t){
            new_img->data[i] = 0;
        } else {
            new_img->data[i] = 255;
        }
    }
    return new_img;
}

// Keeps v inside [lo, hi]. Used to handle the borders of the image.
static int clamp(int v, int lo, int hi){
    if (v < lo){
        return lo;
    }
    if (v > hi){
        return hi;
    }
    return v;
}

// Sorts the n values with an insertion sort (fine for small n)
// and returns the median, i.e. the middle value.
static unsigned char median_of(unsigned char *values, int n){
    for (int i = 1; i < n; i++){
        unsigned char key = values[i];
        int j = i - 1;
        while (j >= 0 && values[j] > key){
            values[j + 1] = values[j];
            j--;
        }
        values[j + 1] = key;
    }
    return values[n / 2];
}

Image *median_filter(const Image *src, int radius){
    if (radius < 1){
        return NULL;
    }
    int size = 2 * radius + 1;
    int n = size * size;

    Image *out = image_create(src->w, src->h);
    if (!out){
        return NULL;
    }
    unsigned char *window = malloc(n * sizeof(unsigned char));
    if (!window){
        free_image(out);
        return NULL;
    }

    for (int y = 0; y < src->h; y++){
        for (int x = 0; x < src->w; x++){
            int k = 0;
            for (int dy = -radius; dy <= radius; dy++){
                for (int dx = -radius; dx <= radius; dx++){
                    int sx = clamp(x + dx, 0, src->w - 1);
                    int sy = clamp(y + dy, 0, src->h - 1);
                    window[k] = src->data[sy * src->w + sx];
                    k++;
                }
            }
            out->data[y * src->w + x] = median_of(window, n);
        }
    }

    free(window);
    return out;
}

Image *stretch_contrast(const Image *src){
    int hist[256];
    compute_histogram(src, hist);

    long total = (long)src->w * src->h;
    long cut = total / 200;     // 0.5 % of the pixels

    // Low bound: first value where the cumulative count exceeds cut
    int lo = 0;
    long acc = 0;
    for (int v = 0; v < 256; v++){
        acc += hist[v];
        if (acc > cut){
            lo = v;
            break;
        }
    }

    // High bound: same thing, counting from the top
    int hi = 255;
    acc = 0;
    for (int v = 255; v >= 0; v--){
        acc += hist[v];
        if (acc > cut){
            hi = v;
            break;
        }
    }

    if (hi <= lo){      // nearly flat image: leave the values unchanged
        lo = 0;
        hi = 255;
    }

    Image *out = image_create(src->w, src->h);
    if (!out){
        return NULL;
    }
    for (long i = 0; i < total; i++){
        int v = (src->data[i] - lo) * 255 / (hi - lo);
        out->data[i] = (unsigned char)clamp(v, 0, 255);
    }
    return out;
}

// Integral image: integral[(y+1)*(w+1) + (x+1)] = sum of all pixels
// in the rectangle from (0, 0) to (x, y). The extra row and column of
// zeros avoid special cases on the borders.
static unsigned long *build_integral(const Image *src){
    int iw = src->w + 1;
    unsigned long *integral = calloc((size_t)iw * (src->h + 1), sizeof(unsigned long));
    if (!integral){
        return NULL;
    }
    for (int y = 0; y < src->h; y++){
        unsigned long row_sum = 0;      // sum of the current row up to x
        for (int x = 0; x < src->w; x++){
            row_sum += src->data[y * src->w + x];
            integral[(y + 1) * iw + (x + 1)] = integral[y * iw + (x + 1)] + row_sum;
        }
    }
    return integral;
}

/*
 * Adaptive threshold: a pixel is ink (0) if it is darker than the mean of its
 * window by more than a fraction k (relative), and background (255) otherwise.
 * window: side of the square window in pixels (odd, larger than the thickest stroke).
 * k: e.g. 0.07; lower values catch fainter lines but also more noise.
 * Returns a new image, or NULL on failure.
 */
Image *adaptive_threshold(const Image *src, int window, float k){
    int r = window / 2;
    unsigned long *integral = build_integral(src);
    if (!integral){
        return NULL;
    }
    Image *out = image_create(src->w, src->h);
    if (!out){
        free(integral);
        return NULL;
    }
    int iw = src->w + 1;

    for (int y = 0; y < src->h; y++){
        for (int x = 0; x < src->w; x++){
            // Window clipped to the image
            int x0 = clamp(x - r, 0, src->w - 1);
            int x1 = clamp(x + r, 0, src->w - 1);
            int y0 = clamp(y - r, 0, src->h - 1);
            int y1 = clamp(y + r, 0, src->h - 1);
            long count = (long)(x1 - x0 + 1) * (y1 - y0 + 1);

            // Sum of the window in 4 reads (added first to avoid unsigned underflow)
            unsigned long sum = (integral[(y1 + 1) * iw + (x1 + 1)] + integral[y0 * iw + x0])
                              - integral[y0 * iw + (x1 + 1)] - integral[(y1 + 1) * iw + x0];

            // pixel < mean * (1 - k), written without a division
            if ((double)src->data[y * src->w + x] * count < (double)sum * (1.0 - k)){
                out->data[y * src->w + x] = 0;
            } else {
                out->data[y * src->w + x] = 255;
            }
        }
    }
    free(integral);
    return out;
}
