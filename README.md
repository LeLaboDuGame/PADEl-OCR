# OCR Word Search Solver

C project that reads a word search grid from an image and solves it.

The project is still in progress. At the moment the repository contains:

- image loading, grayscale conversion, Otsu threshold and manual rotation
- grid line detection and cell extraction
- a command line word search solver
- a small neural network used to learn the XOR function

## Build

You need gcc, make, SDL2, SDL2_image and pkg-config.

From the root of the repository:

    make

This builds:

- `src/image_filtering/filter`
- `src/solver/solver`
- `src/neural_network/xor`
- `src/neural_network/ocr`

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
