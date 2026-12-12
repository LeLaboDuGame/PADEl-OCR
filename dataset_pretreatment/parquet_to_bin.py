from datasets import load_dataset
import numpy as np
import random
import struct
import time
import argparse
from pathlib import Path
from PIL import ImageOps


# ---------------- CONFIG ----------------
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "letter_recognition" / "data"

# Valeurs par defaut (surchargeables via les options de la ligne de commande).
DEFAULT_OUTPUT = "dataset.bin"
DEFAULT_PER_LABEL = 10
DEFAULT_SPLIT = "train"

# Labels : 0=A, 1=B, ..., 25=Z
ALL_LABELS = list(range(26))
# ----------------------------------------


def find_parquet(split):
    """Retourne le fichier parquet correspondant au split demande."""
    matches = sorted(DATA_DIR.glob(f"{split}-*.parquet"))
    if not matches:
        raise FileNotFoundError(
            f"Aucun parquet '{split}-*.parquet' trouve dans {DATA_DIR}"
        )
    return matches[0]


def preprocess(image):
    """Noir et blanc (binaire 0/1) + inversion, -> vecteur 784 (converti en float a l'ecriture)."""
    # 'L' = niveaux de gris 0-255, resize au cas ou
    img = image.convert("L").resize((28, 28))
    # inversion des couleurs : 255 - pixel
    img = ImageOps.invert(img)
    arr = np.array(img, dtype=np.uint8)
    # binarisation : seuil a 128 -> 0 (noir) / 1 (blanc)
    binary = (arr > 128).astype(np.int32)
    return binary.flatten().tolist()  # 784 int, ordre ligne-major


def parse_labels(value):
    """Parse '--labels 0,1,2' en liste d'entiers."""
    labels = []
    for part in value.split(","):
        part = part.strip()
        if part == "":
            continue
        label = int(part)
        if label not in ALL_LABELS:
            raise argparse.ArgumentTypeError(
                f"label invalide {label} (attendu entre 0 et 25)"
            )
        labels.append(label)
    if not labels:
        raise argparse.ArgumentTypeError("aucun label fourni")
    return labels


def main():
    parser = argparse.ArgumentParser(
        description="Genere un dataset .bin (one-hot 26 + image 28x28) "
                    "depuis le dataset letter_recognition."
    )
    parser.add_argument(
        "-o", "--output", default=DEFAULT_OUTPUT,
        help=f"fichier de sortie (defaut : {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "-n", "--per-label", type=int, default=DEFAULT_PER_LABEL,
        help=f"nombre d'echantillons aleatoires par lettre (defaut : {DEFAULT_PER_LABEL})",
    )
    parser.add_argument(
        "-s", "--split", choices=["train", "test"], default=DEFAULT_SPLIT,
        help=f"split parquet a utiliser (defaut : {DEFAULT_SPLIT})",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="graine du tirage aleatoire (defaut : aleatoire)",
    )
    parser.add_argument(
        "--labels", type=parse_labels, default=None,
        help="labels a garder, separes par des virgules (ex : 0,1,2). "
             "Par defaut : toutes les lettres.",
    )
    args = parser.parse_args()

    if args.per_label < 0:
        parser.error("--per-label doit etre >= 0")

    labels = args.labels if args.labels is not None else ALL_LABELS
    label_counts = {label: args.per_label for label in labels}

    parquet_file = find_parquet(args.split)
    dataset = load_dataset("parquet", data_files=str(parquet_file))["train"]

    total = sum(label_counts.values())
    print(f"Parquet        : {parquet_file}")
    print(f"Labels demandes: {label_counts}")
    print(f"Total          : {total} echantillons -> {args.output}")

    # 1ere passe : on collecte TOUS les indices par label
    by_label_idx = {label: [] for label in label_counts}
    for idx, row in enumerate(dataset):
        lbl = int(row["label"])
        if lbl in by_label_idx:
            by_label_idx[lbl].append(idx)

    # tirage aleatoire : N indices random par label
    seed = args.seed if args.seed is not None else int(time.time())
    rng = random.Random(seed)
    by_label_sampled = {}
    for label in label_counts:
        dispo = by_label_idx[label]
        n = label_counts[label]
        if len(dispo) < n:
            print(f"WARNING: label {label} : demande {n}, "
                  f"trouve seulement {len(dispo)} dans le parquet.")
            by_label_sampled[label] = dispo
        else:
            by_label_sampled[label] = rng.sample(dispo, n)

    # 2eme passe : on melange TOUT (pas N A puis N B cote a cote)
    all_picks = []
    for label in label_counts.keys():
        for idx in by_label_sampled[label]:
            all_picks.append((label, idx))
    rng.shuffle(all_picks)

    # On ecrit reellement le nombre d'echantillons retenus (utile si un label
    # demandait plus que disponible).
    written_total = len(all_picks)

    with open(args.output, "wb") as f:
        # header : {nombre de data en unsigned long int} = uint64 little-endian (8 octets)
        f.write(struct.pack("<Q", written_total))

        written = 0
        for label, idx in all_picks:
            img = dataset[idx]["image"]
            flat = preprocess(img)  # liste de 784 int (0/1)
            # one-hot 26 cases : 1 a la case de la lettre, 0 ailleurs
            one_hot = [0.0] * 26
            one_hot[int(label)] = 1.0
            f.write(struct.pack("<26f", *one_hot))  # 26 x float32
            # {flatten image 28x28} = 784 x float32 little-endian (0.0/1.0)
            f.write(struct.pack("<784f", *[float(x) for x in flat]))
            written += 1

    print(f"Ecrit {written}/{total} echantillons dans {args.output} (seed={seed})")

    # rappel du format binaire pour lecture en C :
    #   unsigned long nb;  fread(&nb, 8, 1, f);   // '<Q'
    #   loop nb fois :
    #     float label[26]; fread(label, 4, 26, f);  // one-hot float, label[i]==1.0 => lettre i
    #     float px[784];   fread(px, 4, 784, f);    // 784 x '<f', valeurs 0.0/1.0


if __name__ == "__main__":
    main()
