PYTHON ?= $(CURDIR)/venv/bin/python
SCRIPT := parquet_to_bin.py

# Nombre d'echantillons aleatoires par lettre (26 lettres).
PER_LABEL ?= 10
# Graine optionnelle (ex: make SEED=42).
SEED ?=
# Fichier de sortie du dataset par defaut.
OUTPUT ?= dataset.bin

SEED_ARG = $(if $(SEED),--seed $(SEED),)

all: dataset.bin

# Dataset simple : PER_LABEL echantillons par lettre (donc PER_LABEL*26).
dataset.bin:
	$(PYTHON) $(SCRIPT) --output $(OUTPUT) --per-label $(PER_LABEL) $(SEED_ARG)

# Datasets train + test compatibles avec src/neural_network/ocr.
train-test:
	$(PYTHON) $(SCRIPT) --split train --output ocr_train_dataset.bin \
		--per-label $(PER_LABEL) $(SEED_ARG)
	$(PYTHON) $(SCRIPT) --split test --output ocr_test_dataset.bin \
		--per-label $(or $(TEST_PER_LABEL),$(PER_LABEL)) $(SEED_ARG)

clean:
	rm -f dataset.bin ocr_train_dataset.bin ocr_test_dataset.bin

.PHONY: all dataset.bin train-test clean
