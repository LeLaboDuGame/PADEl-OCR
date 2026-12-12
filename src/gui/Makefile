CC = gcc
PARAMS = -Wall -Wextra -fsanitize=address -O3 -march=native -ffast-math -g

GUI_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
ROOT_DIR := $(abspath $(GUI_DIR)/../..)
INCLUDE := -I$(ROOT_DIR)/include -I$(GUI_DIR)
SDL_CFLAGS := $(shell pkg-config --cflags sdl2 SDL2_image)
SDL_LIBS := $(shell pkg-config --libs sdl2 SDL2_image)
FT_CFLAGS := $(shell pkg-config --cflags freetype2)
FT_LIBS := $(shell pkg-config --libs freetype2)

SRC := $(GUI_DIR)main.c $(GUI_DIR)font.c $(GUI_DIR)pipeline.c \
       $(ROOT_DIR)/src/image_filtering/images.c \
       $(ROOT_DIR)/src/image_filtering/filters.c \
       $(ROOT_DIR)/src/image_filtering/grid.c \
       $(ROOT_DIR)/src/image_filtering/cells.c \
       $(ROOT_DIR)/src/image_filtering/skew.c \
       $(ROOT_DIR)/src/neural_network/nn.c \
       $(ROOT_DIR)/src/neural_network/utils.c \
       $(ROOT_DIR)/src/solver/solver.c
HEADERS := $(GUI_DIR)font.h $(GUI_DIR)pipeline.h \
           $(ROOT_DIR)/include/images.h $(ROOT_DIR)/include/nn.h \
           $(ROOT_DIR)/include/solver.h $(ROOT_DIR)/include/utils.h
TARGET := gui

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CC) $(PARAMS) $(SDL_CFLAGS) $(FT_CFLAGS) $(INCLUDE) -DSOLVER_NO_MAIN $(SRC) \
		-o $(TARGET) $(SDL_LIBS) $(FT_LIBS) -lm

clean:
	rm -f $(TARGET) $(GUI_DIR)*.o

.PHONY: all clean
