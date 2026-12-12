#include <SDL2/SDL.h>

#include <ft2build.h>
#include FT_FREETYPE_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "font.h"

#define MAX_SCALE 6
#define GLYPH_FIRST 32
#define GLYPH_LAST 126
#define GLYPH_COUNT (GLYPH_LAST - GLYPH_FIRST + 1)

typedef struct {
    SDL_Texture *texture;
    int width;
    int height;
    int advance;
    int bearing_x;
    int bearing_y;
    int loaded;
} Glyph;

static FT_Library ft_library;
static FT_Face ft_face;
static int ft_state; // 0 = not tried, 1 = ready, -1 = unavailable
static SDL_Renderer *glyph_renderer;
static Glyph glyphs[MAX_SCALE + 1][GLYPH_COUNT];

static const char *FONT_PATHS[] = {
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSans-Regular.ttf",
    NULL
};

static int ensure_font(void){
    if (ft_state != 0){
        return ft_state > 0;
    }

    if (FT_Init_FreeType(&ft_library) != 0){
        ft_state = -1;
        fprintf(stderr, "font: FreeType initialization failed\n");
        return 0;
    }

    const char *env_font = getenv("GUI_FONT");
    if (env_font && *env_font && FT_New_Face(ft_library, env_font, 0,
                                             &ft_face) == 0){
        ft_state = 1;
        return 1;
    }

    for (int i = 0; FONT_PATHS[i]; i++){
        if (FT_New_Face(ft_library, FONT_PATHS[i], 0, &ft_face) == 0){
            ft_state = 1;
            return 1;
        }
    }

    FT_Done_FreeType(ft_library);
    ft_library = NULL;
    ft_state = -1;
    fprintf(stderr,
            "font: no Arial-compatible TTF found "
            "(tried Liberation Sans, Arial, DejaVu Sans)\n");
    return 0;
}

static int clamp_scale(int scale){
    if (scale < 1){
        return 1;
    }
    if (scale > MAX_SCALE){
        return MAX_SCALE;
    }
    return scale;
}

static int font_pixel_size(int scale){
    return 14 * clamp_scale(scale);
}

static int set_font_size(int scale){
    return FT_Set_Pixel_Sizes(ft_face, 0, font_pixel_size(scale)) == 0;
}

static unsigned char normalize_char(unsigned char c){
    if (c == '\n' || (c >= GLYPH_FIRST && c <= GLYPH_LAST)){
        return c;
    }
    return '?';
}

static void clear_glyphs(void){
    for (int s = 1; s <= MAX_SCALE; s++){
        for (int i = 0; i < GLYPH_COUNT; i++){
            if (glyphs[s][i].texture){
                SDL_DestroyTexture(glyphs[s][i].texture);
            }
            memset(&glyphs[s][i], 0, sizeof(Glyph));
        }
    }
}

static Glyph *load_glyph(SDL_Renderer *renderer, int scale, unsigned char c){
    scale = clamp_scale(scale);
    c = normalize_char(c);

    if (glyph_renderer != renderer){
        clear_glyphs();
        glyph_renderer = renderer;
    }

    Glyph *glyph = &glyphs[scale][c - GLYPH_FIRST];
    if (glyph->loaded){
        return glyph;
    }

    glyph->loaded = 1;
    if (!set_font_size(scale)
        || FT_Load_Char(ft_face, c, FT_LOAD_RENDER | FT_LOAD_TARGET_NORMAL)){
        glyph->advance = FONT_W * scale;
        return glyph;
    }

    FT_GlyphSlot slot = ft_face->glyph;
    glyph->width = (int)slot->bitmap.width;
    glyph->height = (int)slot->bitmap.rows;
    glyph->advance = (int)(slot->advance.x >> 6);
    glyph->bearing_x = slot->bitmap_left;
    glyph->bearing_y = slot->bitmap_top;
    if (glyph->advance <= 0){
        glyph->advance = FONT_W * scale;
    }

    if (glyph->width <= 0 || glyph->height <= 0){
        return glyph;
    }

    SDL_Surface *surface = SDL_CreateRGBSurfaceWithFormat(
        0, glyph->width, glyph->height, 32, SDL_PIXELFORMAT_RGBA32);
    if (!surface){
        return glyph;
    }

    Uint8 *pixels = surface->pixels;
    for (int row = 0; row < glyph->height; row++){
        const unsigned char *src = slot->bitmap.buffer
            + row * slot->bitmap.pitch;
        Uint8 *dst = pixels + row * surface->pitch;
        for (int col = 0; col < glyph->width; col++){
            dst[col * 4 + 0] = 255;
            dst[col * 4 + 1] = 255;
            dst[col * 4 + 2] = 255;
            dst[col * 4 + 3] = src[col];
        }
    }

    glyph->texture = SDL_CreateTextureFromSurface(renderer, surface);
    SDL_FreeSurface(surface);
    if (glyph->texture){
        SDL_SetTextureBlendMode(glyph->texture, SDL_BLENDMODE_BLEND);
    }
    return glyph;
}

int text_width(const char *text, int scale){
    if (!text){
        return 0;
    }
    scale = clamp_scale(scale);
    if (!ensure_font() || !set_font_size(scale)){
        int longest = 0;
        int current = 0;
        for (const char *p = text; *p; p++){
            if (*p == '\n'){
                if (current > longest){
                    longest = current;
                }
                current = 0;
            } else {
                current += FONT_W * scale;
            }
        }
        return current > longest ? current : longest;
    }

    int longest = 0;
    int current = 0;
    for (const char *p = text; *p; p++){
        if (*p == '\n'){
            if (current > longest){
                longest = current;
            }
            current = 0;
            continue;
        }
        unsigned char c = normalize_char((unsigned char)*p);
        if (FT_Load_Char(ft_face, c, FT_LOAD_DEFAULT) == 0){
            current += (int)(ft_face->glyph->advance.x >> 6);
        } else {
            current += FONT_W * scale;
        }
    }
    return current > longest ? current : longest;
}

int text_height(const char *text, int scale){
    if (!text){
        return 0;
    }
    scale = clamp_scale(scale);
    int lines = 1;
    for (const char *p = text; *p; p++){
        if (*p == '\n'){
            lines++;
        }
    }
    return lines * FONT_H * scale + (lines - 1) * scale * 2;
}

void text_draw(SDL_Renderer *renderer, int x, int y, int scale,
               const char *text, SDL_Color color){
    if (!text || !ensure_font()){
        return;
    }
    scale = clamp_scale(scale);
    if (!set_font_size(scale)){
        return;
    }

    int ascender = (int)((ft_face->size->metrics.ascender + 63) >> 6);
    int line_height = FONT_H * scale + scale * 2;
    int start_x = x;
    int cursor_x = x;
    int cursor_y = y;

    for (const char *p = text; *p; p++){
        unsigned char c = (unsigned char)*p;
        if (c == '\n'){
            cursor_x = start_x;
            cursor_y += line_height;
            continue;
        }

        Glyph *glyph = load_glyph(renderer, scale, c);
        if (glyph->texture && glyph->width > 0 && glyph->height > 0){
            SDL_SetTextureColorMod(glyph->texture, color.r, color.g, color.b);
            SDL_SetTextureAlphaMod(glyph->texture, color.a);
            SDL_Rect dst = {
                cursor_x + glyph->bearing_x,
                cursor_y + ascender - glyph->bearing_y,
                glyph->width,
                glyph->height
            };
            SDL_RenderCopy(renderer, glyph->texture, NULL, &dst);
        }
        cursor_x += glyph->advance;
    }
}
