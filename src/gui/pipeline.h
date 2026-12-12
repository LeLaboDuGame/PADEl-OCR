#ifndef PIPELINE_H
#define PIPELINE_H

#include "images.h"
#include "solver.h"
#include "nn.h"

// One word to look for in the grid, and where the solver found it.
typedef struct {
    char *word;
    int found;
    int x0, y0;     // start cell (column, row)
    int x1, y1;     // end cell (column, row)
} SolveResult;

// Everything the GUI needs to display the different steps.
typedef struct {
    Image *source;      // straightened grayscale image
    Image *binary;      // thresholded image

    int *cols;
    int *rows;
    int ncols;
    int nrows;

    CellGrid *cells;    // extracted grid letters
    WordList *word_images;  // extracted word-list letters

    Grid grid;          // letters read by the OCR
    int grid_rows;
    int grid_cols;

    char **ocr_words;   // words read from the image
    int ocr_word_count;

    char **targets;     // words to solve (reference or OCR result)
    int target_count;

    SolveResult *results;

    struct neural_network *nn;
    Cache *caches;
    int ocr_ok;

    double skew_angle;
} Pipeline;

// Run the whole pipeline: filter -> OCR -> solver.
// targets may be NULL / target_count 0, in which case the words read by the
// OCR are used as the words to solve.
// Returns NULL on failure.
Pipeline *pipeline_run(const char *image_path, const char *model_path,
                       char **targets, int target_count);

void pipeline_free(Pipeline *p);

#endif
