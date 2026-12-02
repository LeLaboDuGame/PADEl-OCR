#include "images.h"
#include <string.h>

static void print_usage(const char *prog){
    fprintf(stderr, "Usage: %s [-r rotation] <image>\n", prog);
}

static int parse_rotation(const char *str, double *angle){
    char *end = NULL;
    double value = strtod(str, &end);
    if (*end != '\0' || !isfinite(value)){
        return 0;
    }
    *angle = value;
    return 1;
}

int main(int argc, char *argv[]){
    const char *path = NULL;
    double rotation = 0.0;

    for (int i = 1; i < argc; i++){
        if (strcmp(argv[i], "-r") == 0){
            if (i + 1 >= argc || !parse_rotation(argv[++i], &rotation)){
                fprintf(stderr, "Invalid rotation: %s\n", argv[i]);
                print_usage(argv[0]);
                return 1;
            }
        } else if (path == NULL){
            path = argv[i];
        } else {
            fprintf(stderr, "Invalid argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (path == NULL){
        print_usage(argv[0]);
        return 1;
    }

    Image *img = image_load(path);
    if (!img){
        printf("Error : %s\n", IMG_GetError());
        return 1;
    }

    int t = otsu_treshold(img);
    printf("seuil = %d\n", t);
    Image *rotated = image_rotate(img, rotation, 255);
    if (!rotated){
        free_image(img);
        return 1;
    }
    free_image(img);
    img = rotated;

    Image *bin = treshold(img, t);
    if (!bin){
        free_image(img);
        return 1;
    }

    int status = 0;
    int *cols, *rows, ncols, nrows;
    if (detect_grid_lines(bin, &cols, &ncols, &rows, &nrows) != 0){
        printf("No grid detection\n");
        status = 1;
    } else {
        printf("%d vertical, %d horizontal\n", ncols, nrows);
        if (save_cells(img, cols, ncols, rows, nrows) != 0){
            printf("Error cells cutting\n");
            status = 1;
        }
        free(cols);
        free(rows);
    }

    free_image(bin);
    free_image(img);
    return status;
}
