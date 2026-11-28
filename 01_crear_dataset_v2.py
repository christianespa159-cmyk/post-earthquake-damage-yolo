from __future__ import annotations

import csv
import hashlib
import random
import shutil
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(r"C:\Proyectos\YOLO_PostSismo")
OLD_DATASET = PROJECT_ROOT / "dataset_post_sismo"
NEW_SOURCE = Path(r"D:\Fotografias_Nuevas_YOLO_V2")
OUTPUT = PROJECT_ROOT / "dataset_post_sismo_v2"

SEED = 42
SPLIT_PER_CLASS = {"train": 50, "val": 10, "test": 10}
CLASS_PREFIXES = ("crack", "spalling", "exposed_rebar", "concrete_crushing")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_empty_output() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            f"La carpeta ya existe y no está vacía: {OUTPUT}\n"
            "No se sobrescribió nada. Renómbrala o elimínala manualmente si "
            "quieres volver a generar V2."
        )
    for split in ("train", "val", "test"):
        (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)


def find_label(labels_dir: Path, stem: str) -> Path:
    label = labels_dir / f"{stem}.txt"
    if not label.exists():
        raise FileNotFoundError(f"Falta la etiqueta YOLO de {stem}: {label}")
    return label


def copy_pair(image: Path, label: Path, split: str, new_stem: str) -> tuple[Path, Path]:
    destination_image = OUTPUT / "images" / split / f"{new_stem}{image.suffix.lower()}"
    destination_label = OUTPUT / "labels" / split / f"{new_stem}.txt"
    if destination_image.exists() or destination_label.exists():
        raise FileExistsError(f"Nombre duplicado en V2: {new_stem}")
    shutil.copy2(image, destination_image)
    shutil.copy2(label, destination_label)
    return destination_image, destination_label


def validate_yolo_label(label_path: Path) -> None:
    lines = label_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Etiqueta vacía: {label_path}")
    for line_number, line in enumerate(lines, start=1):
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"Formato inválido en {label_path}, línea {line_number}")
        class_id = int(values[0])
        coordinates = [float(value) for value in values[1:]]
        if class_id not in range(4):
            raise ValueError(f"Clase fuera de 0-3 en {label_path}: {class_id}")
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(f"Coordenada fuera de 0-1 en {label_path}")


def copy_original_dataset(rows: list[dict], hashes: set[str]) -> Counter:
    counts = Counter()
    for split in ("train", "val", "test"):
        images_dir = OLD_DATASET / "images" / split
        labels_dir = OLD_DATASET / "labels" / split
        if not images_dir.exists() or not labels_dir.exists():
            raise FileNotFoundError(
                f"No se encontró la estructura original images/{split} y labels/{split}"
            )
        images = sorted(
            path for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for image in images:
            label = find_label(labels_dir, image.stem)
            validate_yolo_label(label)
            image_hash = sha256(image)
            if image_hash in hashes:
                raise RuntimeError(f"Imagen duplicada dentro del dataset V1: {image}")
            hashes.add(image_hash)
            copied_image, copied_label = copy_pair(
                image, label, split, f"v1_{image.stem}"
            )
            rows.append(
                {
                    "source": "dataset_v1",
                    "split": split,
                    "original_image": str(image),
                    "new_image": str(copied_image),
                    "new_label": str(copied_label),
                }
            )
            counts[split] += 1
    return counts


def primary_class(stem: str) -> str:
    for prefix in sorted(CLASS_PREFIXES, key=len, reverse=True):
        if stem.startswith(f"{prefix}_"):
            return prefix
    raise ValueError(f"No se reconoce la clase primaria del archivo: {stem}")


def split_new_images() -> dict[str, list[Path]]:
    images_dir = NEW_SOURCE / "images"
    labels_dir = NEW_SOURCE / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            "D:\\Fotografias_Nuevas_YOLO_V2 debe contener las carpetas images y labels"
        )

    grouped = {class_name: [] for class_name in CLASS_PREFIXES}
    for image in sorted(images_dir.iterdir()):
        if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
            grouped[primary_class(image.stem)].append(image)

    rng = random.Random(SEED)
    split_map = {"train": [], "val": [], "test": []}
    expected = sum(SPLIT_PER_CLASS.values())
    for class_name, images in grouped.items():
        if len(images) != expected:
            raise RuntimeError(
                f"Se esperaban {expected} imágenes {class_name} y se encontraron {len(images)}"
            )
        rng.shuffle(images)
        start = 0
        for split, amount in SPLIT_PER_CLASS.items():
            split_map[split].extend(images[start:start + amount])
            start += amount
    return split_map


def copy_new_dataset(rows: list[dict], hashes: set[str]) -> tuple[Counter, list[str]]:
    labels_dir = NEW_SOURCE / "labels"
    split_map = split_new_images()
    counts = Counter()
    skipped_duplicates = []

    for split, images in split_map.items():
        for image in images:
            label = find_label(labels_dir, image.stem)
            validate_yolo_label(label)
            image_hash = sha256(image)
            if image_hash in hashes:
                skipped_duplicates.append(str(image))
                continue
            hashes.add(image_hash)
            copied_image, copied_label = copy_pair(
                image, label, split, f"v2_{image.stem}"
            )
            rows.append(
                {
                    "source": "dataset_adicional_2119",
                    "split": split,
                    "original_image": str(image),
                    "new_image": str(copied_image),
                    "new_label": str(copied_label),
                }
            )
            counts[split] += 1
    return counts, skipped_duplicates


def write_metadata(rows: list[dict], old_counts: Counter, new_counts: Counter, duplicates: list[str]) -> None:
    with (OUTPUT / "manifest_v2.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    yaml_path = str(OUTPUT).replace("\\", "/")
    (OUTPUT / "data.yaml").write_text(
        f"path: {yaml_path}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: crack\n"
        "  1: spalling\n"
        "  2: exposed_rebar\n"
        "  3: concrete_crushing\n",
        encoding="utf-8",
    )

    lines = ["RESUMEN DATASET POST-SISMO V2", ""]
    for split in ("train", "val", "test"):
        total = old_counts[split] + new_counts[split]
        lines.append(
            f"{split}: V1={old_counts[split]}, nuevas={new_counts[split]}, total={total}"
        )
    lines.extend(
        [
            "",
            f"Duplicados exactos omitidos: {len(duplicates)}",
            "Semilla de división: 42",
            "Distribución nueva por clase primaria: 50 train, 10 val, 10 test",
            "El dataset V1 original no fue modificado.",
        ]
    )
    if duplicates:
        lines.extend(["", "Archivos duplicados omitidos:", *duplicates])
    (OUTPUT / "RESUMEN_V2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Creando dataset_post_sismo_v2...")
    ensure_empty_output()
    rows: list[dict] = []
    hashes: set[str] = set()
    old_counts = copy_original_dataset(rows, hashes)
    new_counts, duplicates = copy_new_dataset(rows, hashes)
    write_metadata(rows, old_counts, new_counts, duplicates)
    print((OUTPUT / "RESUMEN_V2.txt").read_text(encoding="utf-8"))
    print(f"Dataset creado correctamente en: {OUTPUT}")


if __name__ == "__main__":
    main()
