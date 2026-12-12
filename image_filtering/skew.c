#include <math.h>
#include <stdlib.h>
#include "images.h"

/*
 * Score of one candidate angle: where would each ink pixel land (vertically)
 * if the image were rotated by angle_deg? We build the histogram of those
 * positions and return the sum of its squares, which is large when the
 * rows of text are well aligned.
 *
 * Uses the same convention as image_rotate: a positive angle turns the
 * image clockwise, and the new vertical position of a pixel is x*sin + y*cos.
 * Returns -1 if the allocation fails.
 */
static double angle_score(const int *xs, const int *ys, long n,
                          int w, int h, double angle_deg){
    double rad = angle_deg * PI / 180.0;
    double s = sin(rad);
    double c = cos(rad);

    // The vertical position x*s + y*c can be negative when s < 0,
    // so we shift it by an offset to get valid histogram indices
    double offset = (s < 0) ? -s * w : 0.0;
    int nbins = (int)ceil(fabs(s) * w + fabs(c) * h) + 2;

    long *bins = calloc(nbins, sizeof(long));
    if (!bins){
        return -1.0;
    }
    for (long i = 0; i < n; i++){
        int b = (int)(xs[i] * s + ys[i] * c + offset);
        if (b >= 0 && b < nbins){
            bins[b]++;
        }
    }

    double score = 0;
    for (int b = 0; b < nbins; b++){
        score += (double)bins[b] * bins[b];
    }
    free(bins);
    return score;
}

/*
 * Estimates the angle (in degrees, between -45 and +45) to give to image_rotate
 * to straighten a binary image (ink = 0). Positive = clockwise.
 * Returns 0 if the image has no ink or if an allocation fails.
 */
double estimate_skew_angle(const Image *bin){
    long total = (long)bin->w * bin->h;

    // Collect the coordinates of the ink pixels once, instead of
    // scanning the whole image for every candidate angle
    long n = 0;
    for (long i = 0; i < total; i++){
        if (bin->data[i] == 0){
            n++;
        }
    }
    if (n == 0){
        return 0.0;
    }
    int *xs = malloc(n * sizeof(int));
    int *ys = malloc(n * sizeof(int));
    if (!xs || !ys){
        free(xs);
        free(ys);
        return 0.0;
    }
    long k = 0;
    for (int y = 0; y < bin->h; y++){
        for (int x = 0; x < bin->w; x++){
            if (bin->data[y * bin->w + x] == 0){
                xs[k] = x;
                ys[k] = y;
                k++;
            }
        }
    }

    // Coarse search: every degree from -45 to +45
    double best_angle = 0.0;
    double best_score = -1.0;
    for (int a = -45; a <= 45; a++){
        double sc = angle_score(xs, ys, n, bin->w, bin->h, a);
        if (sc > best_score){
            best_score = sc;
            best_angle = a;
        }
    }

    // Fine search: every 0.1 degree within one degree of the best angle
    // (an integer loop avoids the drift of repeated += 0.1)
    double center = best_angle;
    for (int i = -10; i <= 10; i++){
        double a = center + i * 0.1;
        double sc = angle_score(xs, ys, n, bin->w, bin->h, a);
        if (sc > best_score){
            best_score = sc;
            best_angle = a;
        }
    }

    free(xs);
    free(ys);
    return best_angle;
}
