#ifndef GUI_FONT_H
#define GUI_FONT_H

#include <SDL2/SDL.h>

// Classic Arial-compatible text (Liberation Sans) rendered through FreeType.
// FONT_W is only an average width used by the layout; text_width() returns
// the real proportional width.
#define FONT_W 8
#define FONT_H 16

int text_width(const char *text, int scale);
int text_height(const char *text, int scale);

void text_draw(SDL_Renderer *renderer, int x, int y, int scale,
               const char *text, SDL_Color color);

#endif
