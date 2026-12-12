#include "images.h"

// for each column x, counts the dark pixels found in that column
//Columns crossed by a vertical grid line get a very high count
int *projection_verticale(const Image *img, int *len){
    int *projection = calloc(img->w, sizeof(int)); //Gotta use calloc to make sure every pixel of the projection is usually set to 0
    if (!projection){
        return NULL;
    }
    for (int y = 0; y < img->h; y++){
        for (int x = 0; x < img->w; x++){
            if (img->data[y * img->w + x] == 0){ //img->data[y * img->w + x] == 0 <==> a dark pixel
                projection[x]++;
            }
        }
    }
    *len = img->w;
    return projection;
}

//for each row y counts the dark pixels in that row but only between columns x_start and x_end 
int *projection_horizontale(const Image *img, int x_start, int x_end, int *len){
    int *projection = calloc(img->h, sizeof(int));
    if (!projection){
        return NULL;
    }
    for (int y = 0; y < img->h; y++){
        for (int x = x_start; x <= x_end; x++){
            if (img->data[y * img->w + x] == 0){
                projection[y]++;
            }
        }
    }
    *len = img->h;
    return projection;
}

//groups consecutive values of a projection that are >= treshold into runs and stores the middle index of each run in positions[]
int group_peaks(const int *projection, int len, int threshold, int *positions){
    int count = 0;
    int start = -1; //if -1, not inside a run; otherwise index where thje current run began

    for (int i = 0; i < len; i++){
        if (projection[i] >= threshold){
            if (start == -1){
                start = i; //new run here
            }
        } else if (start != -1){
            //the run ended at i-1 and we record its middle
            positions[count] = (start + i - 1) / 2;
            count++;
            start = -1;
        }
    }
    // A run that reaches the last index is never closed by the loop so we close it here
    if (start != -1){
        positions[count] = (start + len - 1) / 2;
        count++;
    }
    return count;
}

// returns the largest value in the projection
int max_value(const int *projection, int len){
    int a = 0;
    for (int i = 0; i < len; i++){
        if (projection[i] > a){
            a = projection[i];
        }
    }
    return a;
}

//Finds the grid lines from a projection using a threshold at 7.5/10 of the maximum
//It adapts to the image size: letter columns stay below it, line columns go above it.
int find_lines(const int *projection, int len, int **positions){
    *positions = NULL;
    int *pos = malloc(len * sizeof(int));
    if (!pos){
        return -1;
    }
    int threshold = max_value(projection, len) * 7.5 / 10;
    int n = group_peaks(projection, len, threshold, pos);
    *positions = pos;
    return n;
}

//function that uses all other functions to give the position of each col and each row and their count
int detect_grid_lines(const Image *img, int **cols, int *ncols,int **rows, int *nrows){
    int len;
    //vertical lines, using the whole image width
    int *proj_v = projection_verticale(img, &len);
    if (!proj_v){
        return -1;
    }
    int n = find_lines(proj_v, len, cols);
    free(proj_v);
    if (n < 2){ // fewer than 2 lines = no cell can exist
        free(*cols);
        return -1;
    }
    *ncols = n;
    //horizontal lines only on the grid width
    int *proj_h = projection_horizontale(img, (*cols)[0], (*cols)[n - 1], &len);
    if (!proj_h){
        free(*cols);
        return -1;
    }
    int m = find_lines(proj_h, len, rows);
    free(proj_h);
    if (m < 2){
        free(*cols);
        free(*rows);
        return -1;
    }
    *nrows = m;

    return 0;
}

// Longest run of consecutive centers whose gaps are regular (each gap within
// 25 % of the run's first gap). Returns its length and stores its first index.
static int longest_regular_run(const int *c, int n, int *start_out){
    int best_len = 0;
    int best_start = 0;
    for (int s = 0; s < n; s++){
        int len = 1;
        if (s + 1 < n){
            int pitch = c[s + 1] - c[s];
            len = 2;
            while (s + len < n){
                int gap = c[s + len] - c[s + len - 1];
                if (abs(gap - pitch) * 4 > pitch){
                    break;
                }
                len++;
            }
        }
        if (len > best_len){
            best_len = len;
            best_start = s;
        }
    }
    *start_out = best_start;
    return best_len;
}

// Builds n + 1 virtual lines around n band centers: midpoints between
// neighbors, and half a pitch beyond the first and the last center.
// size is the length of the projection, used to keep the lines inside the image.
static int *bounds_from_centers(const int *c, int n, int size){
    int *b = malloc((n + 1) * sizeof(int));
    if (!b){
        return NULL;
    }
    int pitch = (c[n - 1] - c[0]) / (n - 1);
    b[0] = c[0] - pitch / 2;
    for (int i = 1; i < n; i++){
        b[i] = (c[i - 1] + c[i]) / 2;
    }
    b[n] = c[n - 1] + pitch / 2;
    if (b[0] < 0){
        b[0] = 0;
    }
    if (b[n] > size - 1){
        b[n] = size - 1;
    }
    return b;
}

// Finds the bands of letters in a projection (runs where there is ink).
// Returns the number of bands (= number of cells) and stores their n + 1
// boundaries in *bounds (to be freed by the caller). Returns -1 on failure.
static int letter_bands(const int *proj, int len, int **bounds){
    *bounds = NULL;
    int *centers = malloc(len * sizeof(int));
    if (!centers){
        return -1;
    }
    // About 3 % of the maximum: ignores specks of noise between the letters
    int threshold = max_value(proj, len) / 30;
    if (threshold < 1){
        threshold = 1;
    }
    int n = group_peaks(proj, len, threshold, centers);

    int start;
    int count = longest_regular_run(centers, n, &start);
    if (count < 2){
        free(centers);
        return -1;
    }
    int *b = bounds_from_centers(centers + start, count, len);
    free(centers);
    if (!b){
        return -1;
    }
    *bounds = b;
    return count;
}

/*
 * Same output as detect_grid_lines, but built from the letters instead of
 * the grid lines: use it when the lines are missing or too faint.
 * *cols / *rows are the virtual lines between the letters, and
 * *ncols / *nrows their number (= number of cells + 1).
 * Returns 0 on success, -1 on failure (nothing is left allocated).
 */
int detect_grid_from_letters(const Image *bin, int **cols, int *ncols,
                             int **rows, int *nrows){
    int len;
    int *proj_v = projection_verticale(bin, &len);
    if (!proj_v){
        return -1;
    }
    int nc = letter_bands(proj_v, len, cols);
    free(proj_v);
    if (nc < 2){
        return -1;
    }

    // Rows: only inside the width of the grid, to ignore the word list
    int *proj_h = projection_horizontale(bin, (*cols)[0], (*cols)[nc], &len);
    if (!proj_h){
        free(*cols);
        return -1;
    }
    int nr = letter_bands(proj_h, len, rows);
    free(proj_h);
    if (nr < 2){
        free(*cols);
        return -1;
    }

    *ncols = nc + 1;
    *nrows = nr + 1;
    return 0;
}

// 1 if the lines are evenly spaced (each gap within 25 % of the average gap)
int lines_are_regular(const int *p, int n){
    if (n < 3){
        return 0;
    }
    int pitch = (p[n - 1] - p[0]) / (n - 1);
    for (int i = 1; i < n; i++){
        if (abs((p[i] - p[i - 1]) - pitch) * 4 > pitch){
            return 0;
        }
    }
    return 1;
}
