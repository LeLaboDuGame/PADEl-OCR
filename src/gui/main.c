#include <SDL2/SDL.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <dirent.h>
#include <limits.h>

#include "font.h"
#include "pipeline.h"

#define WINDOW_W 1200
#define WINDOW_H 820
#define HEADER_H 72
#define FOOTER_H 92
#define CONTENT_MARGIN 24

enum {
    STEP_SOURCE = 0,
    STEP_FILTER,
    STEP_OCR,
    STEP_SOLVER,
    STEP_RESULT,
    STEP_COUNT
};

static const char *STEP_TITLES[STEP_COUNT] = {
    "ETAPE 1/5 - IMAGE SOURCE",
    "ETAPE 2/5 - FILTRE / PARSER",
    "ETAPE 3/5 - RECONNAISSANCE OCR",
    "ETAPE 4/5 - SOLVER",
    "ETAPE 5/5 - RESULTAT"
};

typedef struct {
    SDL_Window *window;
    SDL_Renderer *renderer;
    Pipeline *pipeline;
    SDL_Texture *image_texture;
    int step;
    int running;

    char **image_paths;
    int image_count;
    int image_index;

    char **model_paths;
    int model_count;
    int model_index;

    char **reference_words;
    int reference_count;

    SDL_Rect prev_button;
    SDL_Rect next_button;
    SDL_Rect quit_button;
    SDL_Rect grid_box;
    SDL_Rect grid_prev;
    SDL_Rect grid_next;
    SDL_Rect model_box;
    SDL_Rect model_prev;
    SDL_Rect model_next;

    char message[256];
    Uint32 message_until;
} App;

static const SDL_Color COLOR_BG = {245, 246, 248, 255};
static const SDL_Color COLOR_HEADER = {236, 238, 242, 255};
static const SDL_Color COLOR_FOOTER = {236, 238, 242, 255};
static const SDL_Color COLOR_TEXT = {38, 42, 50, 255};
static const SDL_Color COLOR_GRAY = {105, 111, 123, 255};
static const SDL_Color COLOR_GREEN = {22, 115, 62, 255};
static const SDL_Color COLOR_RED = {185, 45, 45, 255};
static const SDL_Color COLOR_BLUE = {28, 88, 165, 255};
static const SDL_Color COLOR_AMBER = {152, 102, 0, 255};
static const SDL_Color COLOR_WHITE = {255, 255, 255, 255};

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

static int file_exists(const char *path){
    FILE *file = fopen(path, "rb");
    if (!file){
        return 0;
    }
    fclose(file);
    return 1;
}

// Accept paths relative to the repository root or to src/gui.
static int resolve_path(const char *path, char *out, size_t out_size){
    if (!path || !out || out_size == 0){
        return 0;
    }
    if (file_exists(path)){
        snprintf(out, out_size, "%s", path);
        return 1;
    }
    char alt[1024];
    snprintf(alt, sizeof(alt), "../../%s", path);
    if (file_exists(alt)){
        snprintf(out, out_size, "%s", alt);
        return 1;
    }
    return 0;
}

static char **load_words_file(const char *path, int *count){
    FILE *file = fopen(path, "r");
    if (!file){
        return NULL;
    }

    char **words = NULL;
    int capacity = 0;
    int size = 0;
    char token[256];

    while (fscanf(file, "%255s", token) == 1){
        if (size == capacity){
            int new_capacity = capacity ? capacity * 2 : 8;
            char **tmp = realloc(words, sizeof(char *) * new_capacity);
            if (!tmp){
                break;
            }
            words = tmp;
            capacity = new_capacity;
        }
        words[size] = dup_string(token);
        if (!words[size]){
            break;
        }
        size++;
    }
    fclose(file);

    *count = size;
    return words;
}

static void free_words(char **words, int count){
    if (!words){
        return;
    }
    for (int i = 0; i < count; i++){
        free(words[i]);
    }
    free(words);
}

static const char *path_basename(const char *path){
    if (!path){
        return "";
    }
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static int ends_with_ci(const char *text, const char *suffix){
    size_t text_len = strlen(text);
    size_t suffix_len = strlen(suffix);
    if (suffix_len > text_len){
        return 0;
    }
    text += text_len - suffix_len;
    for (size_t i = 0; i < suffix_len; i++){
        if (tolower((unsigned char)text[i])
            != tolower((unsigned char)suffix[i])){
            return 0;
        }
    }
    return 1;
}

static int is_image_file(const char *name){
    return ends_with_ci(name, ".png") || ends_with_ci(name, ".jpg")
        || ends_with_ci(name, ".jpeg") || ends_with_ci(name, ".bmp");
}

static int is_model_file(const char *name){
    return ends_with_ci(name, ".prm") || ends_with_ci(name, ".bin")
        || ends_with_ci(name, ".save") || ends_with_ci(name, ".copy");
}

static void canonical_path(const char *path, char *out, size_t out_size){
    char resolved[PATH_MAX];
    if (realpath(path, resolved)){
        snprintf(out, out_size, "%s", resolved);
    } else {
        snprintf(out, out_size, "%s", path);
    }
}

static int path_index(char **paths, int count, const char *path){
    for (int i = 0; i < count; i++){
        if (strcmp(paths[i], path) == 0){
            return i;
        }
    }
    return -1;
}

static int add_unique_path(char ***paths, int *count, const char *path){
    int index = path_index(*paths, *count, path);
    if (index >= 0){
        return index;
    }
    char **tmp = realloc(*paths, sizeof(char *) * (*count + 1));
    if (!tmp){
        return -1;
    }
    *paths = tmp;
    char *copy = dup_string(path);
    if (!copy){
        return -1;
    }
    (*paths)[*count] = copy;
    return (*count)++;
}

static int compare_paths(const void *a, const void *b){
    const char *left = *(const char * const *)a;
    const char *right = *(const char * const *)b;
    return strcmp(left, right);
}

static int find_suffix_index(char **paths, int count, const char *suffix){
    for (int i = 0; i < count; i++){
        if (ends_with_ci(paths[i], suffix)){
            return i;
        }
    }
    return -1;
}

static void scan_dir(const char *directory, int (*accept)(const char *),
                     char ***paths, int *count){
    char base[1024];
    snprintf(base, sizeof(base), "%s", directory);
    DIR *dir = opendir(base);
    if (!dir){
        snprintf(base, sizeof(base), "../../%s", directory);
        dir = opendir(base);
    }
    if (!dir){
        return;
    }

    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL){
        if (entry->d_name[0] == '.'){
            continue;
        }
        if (accept && !accept(entry->d_name)){
            continue;
        }
        char full[2048];
        snprintf(full, sizeof(full), "%s/%s", base, entry->d_name);
        char canonical[PATH_MAX];
        canonical_path(full, canonical, sizeof(canonical));
        add_unique_path(paths, count, canonical);
    }
    closedir(dir);

    if (*count > 1){
        qsort(*paths, *count, sizeof(char *), compare_paths);
    }
}

static char *join_words(char **words, int count, const char *separator){
    if (!words || count <= 0){
        return dup_string("(AUCUN)");
    }
    size_t sep_len = strlen(separator);
    size_t total = 1;
    for (int i = 0; i < count; i++){
        total += strlen(words[i]) + sep_len;
    }
    char *out = malloc(total);
    if (!out){
        return NULL;
    }
    out[0] = '\0';
    for (int i = 0; i < count; i++){
        if (i > 0){
            strcat(out, separator);
        }
        strcat(out, words[i]);
    }
    return out;
}

static SDL_Texture *texture_from_image(SDL_Renderer *renderer, const Image *img){
    SDL_Surface *surface = SDL_CreateRGBSurfaceWithFormat(
        0, img->w, img->h, 32, SDL_PIXELFORMAT_RGBA32);
    if (!surface){
        return NULL;
    }
    Uint8 *pixels = surface->pixels;
    for (int y = 0; y < img->h; y++){
        for (int x = 0; x < img->w; x++){
            Uint8 value = img->data[y * img->w + x];
            Uint8 *pixel = pixels + y * surface->pitch + x * 4;
            pixel[0] = pixel[1] = pixel[2] = value;
            pixel[3] = 255;
        }
    }
    SDL_Texture *texture = SDL_CreateTextureFromSurface(renderer, surface);
    SDL_FreeSurface(surface);
    return texture;
}

static void set_message(App *app, const char *text){
    snprintf(app->message, sizeof(app->message), "%s", text);
    app->message_until = SDL_GetTicks() + 3500;
}

// Re-run the whole pipeline with the currently selected image and model.
// The old pipeline is only replaced once the new one succeeded.
static int reload_pipeline(App *app){
    if (app->image_count <= 0 || app->model_count <= 0){
        return -1;
    }
    const char *image = app->image_paths[app->image_index];
    const char *model = app->model_paths[app->model_index];

    Pipeline *pipeline = pipeline_run(
        image, model,
        app->reference_count > 0 ? app->reference_words : NULL,
        app->reference_count);
    if (!pipeline){
        set_message(app, "ERREUR: impossible de traiter cette image");
        return -1;
    }
    if (!pipeline->ocr_ok){
        pipeline_free(pipeline);
        set_message(app, "ERREUR: modele OCR incompatible");
        return -1;
    }

    SDL_Texture *texture = texture_from_image(app->renderer, pipeline->source);
    if (!texture){
        pipeline_free(pipeline);
        set_message(app, "ERREUR: creation de la texture SDL");
        return -1;
    }

    if (app->pipeline){
        pipeline_free(app->pipeline);
    }
    if (app->image_texture){
        SDL_DestroyTexture(app->image_texture);
    }
    app->pipeline = pipeline;
    app->image_texture = texture;
    app->step = STEP_SOURCE;
    app->message[0] = '\0';
    return 0;
}

static void cycle_image(App *app, int delta){
    if (app->image_count <= 1){
        return;
    }
    int previous = app->image_index;
    app->image_index = (app->image_index + delta + app->image_count)
        % app->image_count;
    if (reload_pipeline(app) != 0){
        app->image_index = previous;
    }
}

static void cycle_model(App *app, int delta){
    if (app->model_count <= 1){
        return;
    }
    int previous = app->model_index;
    app->model_index = (app->model_index + delta + app->model_count)
        % app->model_count;
    if (reload_pipeline(app) != 0){
        app->model_index = previous;
    }
}

static int select_image_path(App *app, const char *path){
    char canonical[PATH_MAX];
    canonical_path(path, canonical, sizeof(canonical));
    if (add_unique_path(&app->image_paths, &app->image_count, canonical) < 0){
        return -1;
    }
    if (app->image_count > 1){
        qsort(app->image_paths, app->image_count, sizeof(char *), compare_paths);
    }
    int index = path_index(app->image_paths, app->image_count, canonical);
    if (index < 0){
        return -1;
    }
    int previous = app->image_index;
    app->image_index = index;
    if (reload_pipeline(app) != 0){
        app->image_index = previous;
        return -1;
    }
    return 0;
}

static SDL_Rect fit_rect(const Image *img, SDL_Rect area){
    SDL_Rect out = {area.x, area.y, area.w, area.h};
    if (img->w <= 0 || img->h <= 0){
        return out;
    }
    float scale_x = (float)area.w / img->w;
    float scale_y = (float)area.h / img->h;
    float scale = scale_x < scale_y ? scale_x : scale_y;
    out.w = (int)(img->w * scale);
    out.h = (int)(img->h * scale);
    out.x = area.x + (area.w - out.w) / 2;
    out.y = area.y + (area.h - out.h) / 2;
    return out;
}

static void draw_thick_line(SDL_Renderer *renderer, int x0, int y0,
                            int x1, int y1, int thickness){
    int dx = abs(x1 - x0);
    int sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0);
    int sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;

    while (1){
        SDL_Rect pixel = {
            x0 - thickness / 2,
            y0 - thickness / 2,
            thickness,
            thickness
        };
        SDL_RenderFillRect(renderer, &pixel);
        if (x0 == x1 && y0 == y1){
            break;
        }
        int e2 = 2 * err;
        if (e2 >= dy){
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx){
            err += dx;
            y0 += sy;
        }
    }
}

static void draw_grid_overlay(App *app, SDL_Rect dest){
    Pipeline *p = app->pipeline;
    Image *img = p->source;
    float sx = (float)dest.w / img->w;
    float sy = (float)dest.h / img->h;

    SDL_SetRenderDrawColor(app->renderer, 0, 140, 60, 215);
    int top = dest.y + (int)(p->rows[0] * sy);
    int bottom = dest.y + (int)(p->rows[p->nrows - 1] * sy);
    int left = dest.x + (int)(p->cols[0] * sx);
    int right = dest.x + (int)(p->cols[p->ncols - 1] * sx);

    for (int i = 0; i < p->ncols; i++){
        int x = dest.x + (int)(p->cols[i] * sx);
        for (int t = -1; t <= 1; t++){
            SDL_RenderDrawLine(app->renderer, x + t, top, x + t, bottom);
        }
    }
    for (int i = 0; i < p->nrows; i++){
        int y = dest.y + (int)(p->rows[i] * sy);
        for (int t = -1; t <= 1; t++){
            SDL_RenderDrawLine(app->renderer, left, y + t, right, y + t);
        }
    }
}

static void draw_solutions_overlay(App *app, SDL_Rect dest){
    Pipeline *p = app->pipeline;
    Image *img = p->source;
    float sx = (float)dest.w / img->w;
    float sy = (float)dest.h / img->h;

    SDL_SetRenderDrawColor(app->renderer, 185, 35, 35, 220);
    for (int i = 0; i < p->target_count; i++){
        SolveResult *res = &p->results[i];
        if (!res->found){
            continue;
        }
        int cx0 = (p->cols[res->x0] + p->cols[res->x0 + 1]) / 2;
        int cy0 = (p->rows[res->y0] + p->rows[res->y0 + 1]) / 2;
        int cx1 = (p->cols[res->x1] + p->cols[res->x1 + 1]) / 2;
        int cy1 = (p->rows[res->y1] + p->rows[res->y1 + 1]) / 2;

        int px0 = dest.x + (int)(cx0 * sx);
        int py0 = dest.y + (int)(cy0 * sy);
        int px1 = dest.x + (int)(cx1 * sx);
        int py1 = dest.y + (int)(cy1 * sy);

        draw_thick_line(app->renderer, px0, py0, px1, py1, 8);
    }
}

static void draw_image_step(App *app, SDL_Rect area, int grid, int solutions){
    SDL_Rect dest = fit_rect(app->pipeline->source, area);
    SDL_SetRenderDrawColor(app->renderer, 190, 195, 205, 255);
    SDL_Rect frame = {dest.x - 1, dest.y - 1, dest.w + 2, dest.h + 2};
    SDL_RenderDrawRect(app->renderer, &frame);
    SDL_RenderCopy(app->renderer, app->image_texture, NULL, &dest);
    if (grid){
        draw_grid_overlay(app, dest);
    }
    if (solutions){
        draw_solutions_overlay(app, dest);
    }
}

static void draw_info_panel(App *app, SDL_Rect area, const char *text){
    int scale = 2;
    int pad = 14;
    int text_w = text_width(text, scale);
    int text_h = text_height(text, scale);
    SDL_Rect box = {
        area.x + 14,
        area.y + 14,
        text_w + 2 * pad,
        text_h + 2 * pad
    };
    SDL_SetRenderDrawBlendMode(app->renderer, SDL_BLENDMODE_BLEND);
    SDL_SetRenderDrawColor(app->renderer, 255, 255, 255, 238);
    SDL_RenderFillRect(app->renderer, &box);
    SDL_SetRenderDrawColor(app->renderer, 170, 176, 188, 255);
    SDL_RenderDrawRect(app->renderer, &box);
    text_draw(app->renderer, box.x + pad, box.y + pad, scale, text, COLOR_TEXT);
}

static int text_draw_wrapped(SDL_Renderer *renderer, int x, int y, int scale,
                             const char *text, SDL_Color color, int max_chars){
    if (!text){
        return 0;
    }
    if (max_chars < 1){
        max_chars = 1;
    }
    int line_height = FONT_H * scale + scale * 2;
    char line[4096];
    int len = 0;
    int lines = 0;
    const char *p = text;

    while (*p){
        if (*p == '\n'){
            line[len] = '\0';
            text_draw(renderer, x, y, scale, line, color);
            y += line_height;
            lines++;
            len = 0;
            p++;
            continue;
        }
        while (*p == ' ' || *p == '\t'){
            p++;
        }
        if (!*p){
            break;
        }
        const char *q = p;
        while (*q && *q != ' ' && *q != '\t' && *q != '\n'){
            q++;
        }
        int word_len = (int)(q - p);

        if (len > 0 && len + 1 + word_len > max_chars){
            line[len] = '\0';
            text_draw(renderer, x, y, scale, line, color);
            y += line_height;
            lines++;
            len = 0;
        }
        if (len > 0 && len < (int)sizeof(line) - 1){
            line[len++] = ' ';
        }
        for (int i = 0; i < word_len; i++){
            if (len >= max_chars){
                line[len] = '\0';
                text_draw(renderer, x, y, scale, line, color);
                y += line_height;
                lines++;
                len = 0;
            }
            line[len++] = p[i];
        }
        p = q;
    }
    if (len > 0){
        line[len] = '\0';
        text_draw(renderer, x, y, scale, line, color);
        lines++;
    }
    return lines * line_height;
}

static void render_source_step(App *app, SDL_Rect area){
    Pipeline *p = app->pipeline;
    SDL_Rect image_area = {area.x, area.y, area.w, (int)(area.h * 0.66f)};
    SDL_Rect text_area = {
        area.x,
        image_area.y + image_area.h + 14,
        area.w,
        area.h - image_area.h - 14
    };

    draw_image_step(app, image_area, 0, 0);

    text_draw(app->renderer, text_area.x, text_area.y, 2,
              "MOTS A TROUVER (REFERENCE):", COLOR_AMBER);

    char *joined = join_words(p->targets, p->target_count, "   ");
    if (joined){
        int max_chars = (text_area.w - 8) / (FONT_W * 2 + 2);
        text_draw_wrapped(app->renderer, text_area.x, text_area.y + 36, 2,
                          joined, COLOR_TEXT, max_chars);
        free(joined);
    }
    if (p->target_count == 0){
        text_draw(app->renderer, text_area.x, text_area.y + 36, 2,
                  "(AUCUN MOT FOURNI)", COLOR_GRAY);
    }
}

static void render_filter_step(App *app, SDL_Rect area){
    Pipeline *p = app->pipeline;
    draw_image_step(app, area, 1, 0);

    char info[512];
    snprintf(info, sizeof(info),
             "GRILLE: %d x %d\nCELLULES: %d\nMOTS EXTRAITS: %d\nANGLE: %.1f DEG",
             p->grid_rows, p->grid_cols, p->grid_rows * p->grid_cols,
             p->word_images ? p->word_images->count : 0,
             p->skew_angle);
    draw_info_panel(app, area, info);
}

static void render_ocr_step(App *app, SDL_Rect area){
    Pipeline *p = app->pipeline;

    int scale_w = (area.w - 32) / (p->grid_cols * (FONT_W + 1));
    int scale_h = (int)((area.h * 0.62f) / (p->grid_rows * (FONT_H + 2)));
    int scale = scale_w < scale_h ? scale_w : scale_h;
    if (scale > 4){
        scale = 4;
    }
    if (scale < 1){
        scale = 1;
    }

    int grid_w = p->grid_cols * (FONT_W + 1) * scale;
    int grid_h = p->grid_rows * (FONT_H + 2) * scale;
    int grid_x = area.x + (area.w - grid_w) / 2;
    int grid_y = area.y + 8;

    char row[512];
    for (int r = 0; r < p->grid_rows; r++){
        for (int c = 0; c < p->grid_cols; c++){
            row[c] = p->grid.grid[r][c];
        }
        row[p->grid_cols] = '\0';
        text_draw(app->renderer, grid_x, grid_y + r * (FONT_H + 2) * scale,
                  scale, row, COLOR_TEXT);
    }

    int y = grid_y + grid_h + 18;
    int max_chars = (area.w - 32) / (FONT_W * 2 + 2);

    text_draw(app->renderer, area.x + 16, y, 2,
              "MOTS RECONNUS (OCR):", COLOR_BLUE);
    y += 32;

    char *ocr_join = join_words(p->ocr_words, p->ocr_word_count, "   ");
    if (ocr_join){
        y += text_draw_wrapped(app->renderer, area.x + 16, y, 2,
                               ocr_join, COLOR_TEXT, max_chars);
        free(ocr_join);
    }
    y += 14;

    text_draw(app->renderer, area.x + 16, y, 2,
              "REFERENCE (MOTS A TROUVER):", COLOR_AMBER);
    y += 32;

    char *target_join = join_words(p->targets, p->target_count, "   ");
    if (target_join){
        text_draw_wrapped(app->renderer, area.x + 16, y, 2,
                          target_join, COLOR_TEXT, max_chars);
        free(target_join);
    }
}

static void render_solver_step(App *app, SDL_Rect area){
    Pipeline *p = app->pipeline;
    int y = area.y + 12;

    char header[256];
    int found = 0;
    for (int i = 0; i < p->target_count; i++){
        if (p->results[i].found){
            found++;
        }
    }
    snprintf(header, sizeof(header), "MOTS TROUVES: %d / %d",
             found, p->target_count);
    text_draw(app->renderer, area.x + 16, y, 2, header, COLOR_TEXT);
    y += 40;

    for (int i = 0; i < p->target_count; i++){
        SolveResult *res = &p->results[i];
        char line[512];
        if (res->found){
            snprintf(line, sizeof(line), "%s: (%d,%d) -> (%d,%d)  TROUVE",
                     res->word, res->x0, res->y0, res->x1, res->y1);
            text_draw(app->renderer, area.x + 16, y, 2, line, COLOR_GREEN);
        } else {
            snprintf(line, sizeof(line), "%s: NON TROUVE", res->word);
            text_draw(app->renderer, area.x + 16, y, 2, line, COLOR_RED);
        }
        y += FONT_H * 2 + 8;
        if (y > area.y + area.h - FONT_H * 2){
            break;
        }
    }
}

static void render_result_step(App *app, SDL_Rect area){
    Pipeline *p = app->pipeline;
    draw_image_step(app, area, 0, 1);

    int found = 0;
    for (int i = 0; i < p->target_count; i++){
        if (p->results[i].found){
            found++;
        }
    }
    char info[256];
    snprintf(info, sizeof(info),
             "MOTS BARRÉS: %d / %d\nLES TRAITS ROUGES\nINDIQUENT LES MOTS",
             found, p->target_count);
    draw_info_panel(app, area, info);
}

static void draw_button(App *app, SDL_Rect rect, const char *label, int enabled){
    SDL_SetRenderDrawColor(app->renderer,
                           enabled ? 219 : 234,
                           enabled ? 224 : 236,
                           enabled ? 232 : 239,
                           255);
    SDL_RenderFillRect(app->renderer, &rect);
    SDL_SetRenderDrawColor(app->renderer, 160, 166, 178, 255);
    SDL_RenderDrawRect(app->renderer, &rect);

    int scale = 2;
    int text_w = text_width(label, scale);
    int text_h = FONT_H * scale;
    int x = rect.x + (rect.w - text_w) / 2;
    int y = rect.y + (rect.h - text_h) / 2;
    text_draw(app->renderer, x, y, scale, label,
              enabled ? COLOR_TEXT : COLOR_GRAY);
}

static void draw_selector(App *app, SDL_Rect box, SDL_Rect prev,
                           SDL_Rect next, const char *label,
                           const char *path, int enabled){
    SDL_SetRenderDrawColor(app->renderer, 255, 255, 255, 255);
    SDL_RenderFillRect(app->renderer, &box);
    SDL_SetRenderDrawColor(app->renderer, 185, 190, 200, 255);
    SDL_RenderDrawRect(app->renderer, &box);

    SDL_Color arrow_color = enabled ? COLOR_TEXT : COLOR_GRAY;
    text_draw(app->renderer, prev.x + (prev.w - text_width("<", 2)) / 2,
              box.y + (box.h - FONT_H * 2) / 2, 2, "<", arrow_color);
    text_draw(app->renderer, next.x + (next.w - text_width(">", 2)) / 2,
              box.y + (box.h - FONT_H * 2) / 2, 2, ">", arrow_color);

    int text_x = prev.x + prev.w + 6;
    int text_w = next.x - text_x - 4;
    int max_chars = text_w / (FONT_W + 1);
    if (max_chars < 4){
        max_chars = 4;
    }

    char name[512];
    const char *base = path_basename(path);
    snprintf(name, sizeof(name), "%s", base);
    size_t len = strlen(name);
    if ((int)len > max_chars){
        if (max_chars > 3){
            snprintf(name + max_chars - 3, sizeof(name) - (max_chars - 3),
                     "...");
        } else {
            name[max_chars] = '\0';
        }
    }

    text_draw(app->renderer, text_x, box.y + 3, 1, label, COLOR_GRAY);
    text_draw(app->renderer, text_x, box.y + 20, 1, name, COLOR_TEXT);
}

static void render(App *app){
    SDL_Rect content = {
        CONTENT_MARGIN,
        HEADER_H + 8,
        WINDOW_W - 2 * CONTENT_MARGIN,
        WINDOW_H - HEADER_H - FOOTER_H - 16
    };

    SDL_SetRenderDrawColor(app->renderer, COLOR_BG.r, COLOR_BG.g,
                           COLOR_BG.b, COLOR_BG.a);
    SDL_RenderClear(app->renderer);

    SDL_Rect header = {0, 0, WINDOW_W, HEADER_H};
    SDL_SetRenderDrawColor(app->renderer, COLOR_HEADER.r, COLOR_HEADER.g,
                           COLOR_HEADER.b, COLOR_HEADER.a);
    SDL_RenderFillRect(app->renderer, &header);

    text_draw(app->renderer, CONTENT_MARGIN, 18, 2,
              STEP_TITLES[app->step], COLOR_TEXT);
    text_draw(app->renderer, WINDOW_W - 220, 22, 2, "PADEL OCR", COLOR_BLUE);

    // Progress bar
    int bar_y = HEADER_H - 10;
    int bar_w = WINDOW_W - 2 * CONTENT_MARGIN;
    SDL_Rect bar_bg = {CONTENT_MARGIN, bar_y, bar_w, 4};
    SDL_SetRenderDrawColor(app->renderer, 213, 217, 224, 255);
    SDL_RenderFillRect(app->renderer, &bar_bg);
    SDL_Rect bar_done = {
        CONTENT_MARGIN,
        bar_y,
        (bar_w * (app->step + 1)) / STEP_COUNT,
        4
    };
    SDL_SetRenderDrawColor(app->renderer, 40, 105, 180, 255);
    SDL_RenderFillRect(app->renderer, &bar_done);

    switch (app->step){
    case STEP_SOURCE:
        render_source_step(app, content);
        break;
    case STEP_FILTER:
        render_filter_step(app, content);
        break;
    case STEP_OCR:
        render_ocr_step(app, content);
        break;
    case STEP_SOLVER:
        render_solver_step(app, content);
        break;
    case STEP_RESULT:
        render_result_step(app, content);
        break;
    default:
        break;
    }

    SDL_Rect footer = {0, WINDOW_H - FOOTER_H, WINDOW_W, FOOTER_H};
    SDL_SetRenderDrawColor(app->renderer, COLOR_FOOTER.r, COLOR_FOOTER.g,
                           COLOR_FOOTER.b, COLOR_FOOTER.a);
    SDL_RenderFillRect(app->renderer, &footer);

    char step_text[64];
    snprintf(step_text, sizeof(step_text), "ETAPE %d / %d   -   G/M: changer   R: relancer",
             app->step + 1, STEP_COUNT);
    text_draw(app->renderer, CONTENT_MARGIN, WINDOW_H - FOOTER_H + 6,
              1, step_text, COLOR_GRAY);

    draw_selector(app, app->grid_box, app->grid_prev, app->grid_next,
                  "GRILLE", app->image_paths[app->image_index],
                  app->image_count > 1);
    draw_selector(app, app->model_box, app->model_prev, app->model_next,
                  "MODELE", app->model_paths[app->model_index],
                  app->model_count > 1);

    draw_button(app, app->prev_button, "PRECEDENT", app->step > 0);
    draw_button(app, app->next_button, "SUIVANT", app->step < STEP_COUNT - 1);
    draw_button(app, app->quit_button, "QUITTER", 1);

    if (app->message[0]){
        if (SDL_TICKS_PASSED(SDL_GetTicks(), app->message_until)){
            app->message[0] = '\0';
        } else {
            int text_w = text_width(app->message, 2);
            SDL_Rect banner = {
                CONTENT_MARGIN + (content.w - text_w - 32) / 2,
                HEADER_H + 12,
                text_w + 32,
                FONT_H * 2 + 20
            };
            SDL_SetRenderDrawColor(app->renderer, 170, 45, 45, 245);
            SDL_RenderFillRect(app->renderer, &banner);
            SDL_SetRenderDrawColor(app->renderer, 130, 30, 30, 255);
            SDL_RenderDrawRect(app->renderer, &banner);
            text_draw(app->renderer, banner.x + 16, banner.y + 10, 2,
                      app->message, COLOR_WHITE);
        }
    }

    SDL_RenderPresent(app->renderer);
}

static int point_inside(SDL_Rect rect, int x, int y){
    return x >= rect.x && x < rect.x + rect.w
        && y >= rect.y && y < rect.y + rect.h;
}

static void layout_buttons(App *app){
    int width = 185;
    int height = 46;
    int gap = 12;
    int y = WINDOW_H - FOOTER_H / 2 - height / 2;
    int quit_x = WINDOW_W - CONTENT_MARGIN - width;
    int next_x = quit_x - gap - width;
    int prev_x = next_x - gap - width;

    app->quit_button = (SDL_Rect){quit_x, y, width, height};
    app->next_button = (SDL_Rect){next_x, y, width, height};
    app->prev_button = (SDL_Rect){prev_x, y, width, height};

    int selector_y = WINDOW_H - FOOTER_H + 42;
    int selector_h = 38;
    int selector_w = 272;
    int arrow_w = 26;

    app->grid_box = (SDL_Rect){CONTENT_MARGIN, selector_y,
                               selector_w, selector_h};
    app->grid_prev = (SDL_Rect){app->grid_box.x, selector_y,
                                arrow_w, selector_h};
    app->grid_next = (SDL_Rect){app->grid_box.x + selector_w - arrow_w,
                                selector_y, arrow_w, selector_h};

    int model_x = CONTENT_MARGIN + selector_w + 14;
    app->model_box = (SDL_Rect){model_x, selector_y, selector_w, selector_h};
    app->model_prev = (SDL_Rect){model_x, selector_y, arrow_w, selector_h};
    app->model_next = (SDL_Rect){model_x + selector_w - arrow_w, selector_y,
                                 arrow_w, selector_h};
}

static void handle_events(App *app){
    SDL_Event event;
    while (SDL_PollEvent(&event)){
        if (event.type == SDL_QUIT){
            app->running = 0;
        } else if (event.type == SDL_DROPFILE){
            if (event.drop.file){
                select_image_path(app, event.drop.file);
                SDL_free(event.drop.file);
            }
        } else if (event.type == SDL_KEYDOWN){
            SDL_Keycode key = event.key.keysym.sym;
            int shift = (event.key.keysym.mod & KMOD_SHIFT) != 0;

            if (key == SDLK_ESCAPE){
                app->running = 0;
            } else if (key == SDLK_RIGHT || key == SDLK_SPACE){
                if (app->step < STEP_COUNT - 1){
                    app->step++;
                }
            } else if (key == SDLK_LEFT){
                if (app->step > 0){
                    app->step--;
                }
            } else if (key == SDLK_g){
                cycle_image(app, shift ? -1 : 1);
            } else if (key == SDLK_m){
                cycle_model(app, shift ? -1 : 1);
            } else if (key == SDLK_r){
                reload_pipeline(app);
            }
        } else if (event.type == SDL_MOUSEBUTTONDOWN
                   && (event.button.button == SDL_BUTTON_LEFT
                       || event.button.button == SDL_BUTTON_RIGHT)){
            int x = event.button.x;
            int y = event.button.y;
            int delta = event.button.button == SDL_BUTTON_RIGHT ? -1 : 1;

            if (point_inside(app->grid_box, x, y)){
                cycle_image(app, delta);
            } else if (point_inside(app->model_box, x, y)){
                cycle_model(app, delta);
            } else if (event.button.button == SDL_BUTTON_LEFT
                       && point_inside(app->next_button, x, y)
                       && app->step < STEP_COUNT - 1){
                app->step++;
            } else if (event.button.button == SDL_BUTTON_LEFT
                       && point_inside(app->prev_button, x, y)
                       && app->step > 0){
                app->step--;
            } else if (event.button.button == SDL_BUTTON_LEFT
                       && point_inside(app->quit_button, x, y)){
                app->running = 0;
            }
        }
    }
}

static void dump_pipeline(Pipeline *p){
    printf("Grid: %d x %d (skew %.1f deg)\n",
           p->grid_rows, p->grid_cols, p->skew_angle);

    printf("Recognized grid:\n");
    for (int r = 0; r < p->grid_rows; r++){
        for (int c = 0; c < p->grid_cols; c++){
            putchar(p->grid.grid[r][c]);
        }
        putchar('\n');
    }

    printf("OCR words:\n");
    for (int i = 0; i < p->ocr_word_count; i++){
        printf("  %s\n", p->ocr_words[i] ? p->ocr_words[i] : "");
    }

    printf("Solutions:\n");
    for (int i = 0; i < p->target_count; i++){
        SolveResult *res = &p->results[i];
        if (res->found){
            printf("  %-12s (%d,%d) -> (%d,%d)  FOUND\n", res->word,
                   res->x0, res->y0, res->x1, res->y1);
        } else {
            printf("  %-12s NOT FOUND\n", res->word);
        }
    }
}

static void print_usage(const char *program){
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  -i, --image <path>   grid image (default: demo image in images/)\n"
        "  -m, --model <path>   OCR model (default: trained model in save/)\n"
        "  -w, --words <path>   optional reference word list\n"
        "      --start-step <n> start on step 1..5\n"
        "      --dump           run the pipeline and print the results\n"
        "      --frames <n>     render n frames then quit (smoke test)\n"
        "  -h, --help           show this help\n"
        "\n"
        "In the window: drag and drop an image, click GRILLE/MODELE to change\n"
        "them (right click goes back), G/M keys also cycle, R re-runs.\n"
        "Without -w the words are read directly from the image.\n",
        program);
}

int main(int argc, char **argv){
    const char *image_arg = NULL;
    const char *model_arg = NULL;
    const char *words_arg = NULL;
    int image_given = 0;
    int model_given = 0;
    int words_given = 0;
    int dump = 0;
    int start_step = 0;
    int frame_limit = 0;

    for (int i = 1; i < argc; i++){
        if ((strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--image") == 0)
            && i + 1 < argc){
            image_arg = argv[++i];
            image_given = 1;
        } else if ((strcmp(argv[i], "-m") == 0
                    || strcmp(argv[i], "--model") == 0) && i + 1 < argc){
            model_arg = argv[++i];
            model_given = 1;
        } else if ((strcmp(argv[i], "-w") == 0
                    || strcmp(argv[i], "--words") == 0) && i + 1 < argc){
            words_arg = argv[++i];
            words_given = 1;
        } else if (strcmp(argv[i], "--start-step") == 0 && i + 1 < argc){
            start_step = atoi(argv[++i]) - 1;
            if (start_step < 0){
                start_step = 0;
            }
            if (start_step >= STEP_COUNT){
                start_step = STEP_COUNT - 1;
            }
        } else if (strcmp(argv[i], "--dump") == 0){
            dump = 1;
        } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc){
            frame_limit = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-h") == 0
                   || strcmp(argv[i], "--help") == 0){
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    // Optional reference list. Without it the pipeline uses the words it
    // reads directly in the image, so the GUI works with only an image.
    char **reference_words = NULL;
    int reference_count = 0;
    if (words_given){
        char words_path[1024];
        if (!resolve_path(words_arg, words_path, sizeof(words_path))){
            fprintf(stderr, "Cannot find word list '%s'\n", words_arg);
            return 1;
        }
        reference_words = load_words_file(words_path, &reference_count);
        if (!reference_words){
            fprintf(stderr, "Cannot read word list '%s'\n", words_arg);
            return 1;
        }
    }

    char **image_paths = NULL;
    int image_count = 0;
    scan_dir("images", is_image_file, &image_paths, &image_count);

    char **model_paths = NULL;
    int model_count = 0;
    scan_dir("save", is_model_file, &model_paths, &model_count);
    scan_dir("dataset_and_ocr_model", is_model_file, &model_paths, &model_count);
    if (model_count > 1){
        qsort(model_paths, model_count, sizeof(char *), compare_paths);
    }

    // Pick the starting image: explicit argument, else the demo image.
    int image_index = -1;
    if (image_given){
        char resolved[1024];
        if (!resolve_path(image_arg, resolved, sizeof(resolved))){
            fprintf(stderr, "Cannot find image '%s'\n", image_arg);
            free_words(reference_words, reference_count);
            return 1;
        }
        char canonical[PATH_MAX];
        canonical_path(resolved, canonical, sizeof(canonical));
        image_index = add_unique_path(&image_paths, &image_count, canonical);
        if (image_index >= 0 && image_count > 1){
            qsort(image_paths, image_count, sizeof(char *), compare_paths);
            image_index = path_index(image_paths, image_count, canonical);
        }
    } else {
        image_index = find_suffix_index(image_paths, image_count,
                                        "level_1_image_3.png");
        if (image_index < 0 && image_count > 0){
            image_index = 0;
        }
    }
    if (image_index < 0){
        fprintf(stderr, "No grid image found (put one in images/)\n");
        free_words(reference_words, reference_count);
        free_words(image_paths, image_count);
        free_words(model_paths, model_count);
        return 1;
    }

    // Pick the starting model: explicit argument, else the trained OCR model.
    int model_index = -1;
    if (model_given){
        char resolved[1024];
        if (!resolve_path(model_arg, resolved, sizeof(resolved))){
            fprintf(stderr, "Cannot find model '%s'\n", model_arg);
            free_words(reference_words, reference_count);
            free_words(image_paths, image_count);
            free_words(model_paths, model_count);
            return 1;
        }
        char canonical[PATH_MAX];
        canonical_path(resolved, canonical, sizeof(canonical));
        model_index = add_unique_path(&model_paths, &model_count, canonical);
        if (model_index >= 0 && model_count > 1){
            qsort(model_paths, model_count, sizeof(char *), compare_paths);
            model_index = path_index(model_paths, model_count, canonical);
        }
    } else {
        model_index = find_suffix_index(
            model_paths, model_count, "model28x28_128_64_26_of_85.prm");
        if (model_index < 0 && model_count > 0){
            model_index = 0;
        }
    }
    if (model_index < 0){
        fprintf(stderr, "No OCR model found (put one in save/)\n");
        free_words(reference_words, reference_count);
        free_words(image_paths, image_count);
        free_words(model_paths, model_count);
        return 1;
    }

    if (dump){
        Pipeline *pipeline = pipeline_run(image_paths[image_index],
                                          model_paths[model_index],
                                          reference_words, reference_count);
        free_words(reference_words, reference_count);
        free_words(image_paths, image_count);
        free_words(model_paths, model_count);
        if (!pipeline){
            fprintf(stderr, "Pipeline failed\n");
            return 1;
        }
        dump_pipeline(pipeline);
        pipeline_free(pipeline);
        return 0;
    }

    if (SDL_Init(SDL_INIT_VIDEO) != 0){
        fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        free_words(reference_words, reference_count);
        free_words(image_paths, image_count);
        free_words(model_paths, model_count);
        return 1;
    }

    App app;
    memset(&app, 0, sizeof(app));
    app.image_paths = image_paths;
    app.image_count = image_count;
    app.image_index = image_index;
    app.model_paths = model_paths;
    app.model_count = model_count;
    app.model_index = model_index;
    app.reference_words = reference_words;
    app.reference_count = reference_count;
    app.step = start_step;
    app.running = 1;

    app.window = SDL_CreateWindow("PADEL OCR - Word Search Solver",
                                  SDL_WINDOWPOS_CENTERED,
                                  SDL_WINDOWPOS_CENTERED,
                                  WINDOW_W, WINDOW_H, SDL_WINDOW_SHOWN);
    if (!app.window){
        fprintf(stderr, "CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        free_words(reference_words, reference_count);
        free_words(image_paths, image_count);
        free_words(model_paths, model_count);
        return 1;
    }

    app.renderer = SDL_CreateRenderer(app.window, -1,
                                      SDL_RENDERER_ACCELERATED
                                      | SDL_RENDERER_PRESENTVSYNC);
    if (!app.renderer){
        app.renderer = SDL_CreateRenderer(app.window, -1,
                                          SDL_RENDERER_SOFTWARE);
    }
    if (!app.renderer){
        fprintf(stderr, "CreateRenderer failed: %s\n", SDL_GetError());
        SDL_DestroyWindow(app.window);
        SDL_Quit();
        free_words(reference_words, reference_count);
        free_words(image_paths, image_count);
        free_words(model_paths, model_count);
        return 1;
    }
    SDL_SetRenderDrawBlendMode(app.renderer, SDL_BLENDMODE_BLEND);
    SDL_EventState(SDL_DROPFILE, SDL_ENABLE);

    layout_buttons(&app);

    if (reload_pipeline(&app) != 0){
        fprintf(stderr, "Cannot process the starting image\n");
        SDL_DestroyRenderer(app.renderer);
        SDL_DestroyWindow(app.window);
        SDL_Quit();
        free_words(reference_words, reference_count);
        free_words(image_paths, image_count);
        free_words(model_paths, model_count);
        return 1;
    }
    app.step = start_step;

    int frames = 0;
    while (app.running){
        handle_events(&app);
        render(&app);
        frames++;
        if (frame_limit > 0 && frames >= frame_limit){
            app.running = 0;
        }
        SDL_Delay(8);
    }

    if (app.image_texture){
        SDL_DestroyTexture(app.image_texture);
    }
    if (app.pipeline){
        pipeline_free(app.pipeline);
    }
    SDL_DestroyRenderer(app.renderer);
    SDL_DestroyWindow(app.window);
    SDL_Quit();
    free_words(reference_words, reference_count);
    free_words(image_paths, image_count);
    free_words(model_paths, model_count);
    return 0;
}
