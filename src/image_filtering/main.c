#include <stdio.h>
#include <stdlib.h>
#include "images.h"

int main(int argc, char *argv[]){
    if (argc < 2){
        return 1;
    }
    Image *img = image_load(argv[1]);
    if (!img){
        printf("Error : %s\n", IMG_GetError());
        return 1;
    }

    // Denoise and boost contrast (the original is no longer needed afterwards)
    Image *clean = median_filter(img, 1);
    free_image(img);
    if (!clean){
        return 1;
    }
    Image *contrasted = stretch_contrast(clean);
    free_image(clean);
    if (!contrasted){
        return 1;
    }

    // 1. Binarize once, only to measure the angle
    int t0 = otsu_treshold(contrasted);
    Image *bin0 = treshold(contrasted, t0);
    if (!bin0){
        free_image(contrasted);
        return 1;
    }
    double angle = estimate_skew_angle(bin0);
    printf("angle = %.1f\n", angle);
    free_image(bin0);

    // 2. Straighten the grayscale image (white background for the new corners)
    Image *straight = image_rotate(contrasted, angle, 255);
    free_image(contrasted);
    if (!straight){
        return 1;
    }
    image_save(straight, "straight.png");

    // 3. Binarize the straightened image and continue as before
    int t = otsu_treshold(straight);
    Image *bin = treshold(straight, t);
    if (!bin){
        free_image(straight);
        return 1;
    }
    image_save(bin, "binaire.png");

    int status = 0;
    int *cols, *rows, ncols, nrows;
    int found = detect_grid_lines(bin, &cols, &ncols, &rows, &nrows);
    if (found == 0 && !(lines_are_regular(cols, ncols) && lines_are_regular(rows, nrows))){
        free(cols);
        free(rows);
        found = -1;                 // lines look like noise: don't trust them
    }
    if (found != 0){
        found = detect_grid_from_letters(bin, &cols, &ncols, &rows, &nrows);
    }

    // Common to both methods: one single test on the final result
    if (found != 0){
        printf("No grid detected\n");
        status = 1;
    } else {
        printf("%d vertical, %d horizontal\n", ncols, nrows);
        // The cells are cut out of the straightened image
        if (save_cells(straight, cols, ncols, rows, nrows) != 0){
            printf("Error cells cutting\n");
            status = 1;
        }
        int nwords = save_words(straight, bin, cols, ncols, rows, nrows);
        if (nwords < 0){
            printf("Error cutting the word list\n");
            status = 1;
        } else {
            printf("%d words\n", nwords);
        }
        free(cols);
        free(rows);
    }

    free_image(bin);
    free_image(straight);
    return status;
}
