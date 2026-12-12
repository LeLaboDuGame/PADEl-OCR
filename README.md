# OCR Word Search Solver

C project that reads a word search grid from an image and solves it.

The project is still in progress. At the moment the repository contains:

- image loading, grayscale conversion, Otsu threshold and manual rotation
- grid line detection and cell extraction
- a command line word search solver
- a small neural network used to learn the XOR function

## Build

You need gcc, make, SDL2, SDL2_image, FreeType and pkg-config. The GUI uses
an Arial-compatible TTF (Liberation Sans is picked automatically).

From the root of the repository:

    make

This builds:

- `src/image_filtering/filter`
- `src/solver/solver`
- `src/neural_network/xor`
- `src/neural_network/ocr`
- `src/gui/gui`

To remove the generated files:

    make clean

## Usage

### Image filtering

    cd src/image_filtering
    mkdir -p cells
    ./filter path/to/image.png
    ./filter -r 12.5 path/to/image.png

The program loads the image, converts it to grayscale, binarizes it, finds the
grid lines and saves the extracted cells in `cells/`. The optional `-r` option
rotates the image by the given angle in degrees before the cell extraction.

### Solver

    cd src/solver
    ./solver grid horizontal

The first argument is the grid file, the second one is the word to find.
The program prints the coordinates of the first and last letter of the word,
or `Not Found` if the word is not in the grid.

### Step-by-step GUI

    cd src/gui
    ./gui

The SDL2 window shows the pipeline one step at a time: source image, filtered
image with the detected grid, letters read by the OCR, solver result and the
image with the found words crossed out. Use `SUIVANT` / `PRECEDENT` (or the
arrow keys) to move between the steps, `QUITTER` or `Escape` to exit.

The GUI is self-contained: give it a grid image and it reads the printed word
list itself, runs the OCR and solves the grid. You can drag and drop an image
on the window, use the `GRILLE` / `MODELE` selectors at the bottom, or press
`G` / `M` to cycle (hold `Shift` to go back) and `R` to run again.

Options:

    -i, --image <path>     grid image (default: demo image in images/)
    -m, --model <path>     OCR model (default: trained model in save/)
    -w, --words <path>     optional reference word list (one word per line)
        --start-step <n>   start on step 1..5
        --dump             print the OCR grid and the solutions, no window
        --frames <n>       render n frames then quit (used for smoke tests)

The GUI is expected to be run from the repository root or from `src/gui`
(both paths are accepted). The `images/` and `save/` folders are scanned to
fill the selectors, and `dataset_and_ocr_model/` is scanned for models too.

### Dataset generation

The `dataset_pretreatment` folder builds the binary datasets from the
letter_recognition parquet files. A Makefile wraps the script:

    cd dataset_pretreatment
    make                  # dataset.bin with 10 random samples per letter
    make PER_LABEL=20     # 20 random samples per letter
    make SEED=42          # reproducible random draw
    make train-test       # ocr_train_dataset.bin + ocr_test_dataset.bin

`PER_LABEL` is the number of examples per letter (26 letters), so the default
`make` writes `10*26 = 260` examples to `dataset.bin`. `make train-test` builds
a training and a test dataset with the names expected by the OCR program.

### Neural network

    cd src/neural_network
    ./xor
    ./ocr

The programs accept a few options:

    -m  <model>            model file to load and save
    -dtrain <train_dataset>    training dataset
    -dtest <test_dataset>   test dataset
    -n  <epochs>           number of training epochs
    -lr <learning_rate>    learning rate

If an option is missing, the default file names are used. The model is loaded
when the file exists, otherwise a new network is created. The default number of
epochs is 5000 for `xor` and 10 for `ocr`. The default learning rate is 0.1 for
`xor` and 0.005 for `ocr`. Using `-n 0` skips the training and just loads and
evaluates the model.

The XOR program trains the network on the four possible inputs and prints the
results. The trained model is saved in `xor_model.bin` by default.

The OCR program follows the same idea but needs the image datasets
`ocr_train_dataset.bin` and `ocr_test_dataset.bin` first.
