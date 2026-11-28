from __future__ import annotations

import csv
import hashlib
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image


PROJECT = Path(__file__).resolve().parent
V2 = PROJECT / "dataset_post_sismo_v2"
NEW = PROJECT / "dataset_post_sismo_v3"
OUT = PROJECT / "dataset_post_sismo_v3_listo"

CLASS_NAMES = ["crack", "spalling", "exposed_rebar", "concrete_crushing"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VAL_FRACTION_NEW = 0.15
SEED = 20261118


def images_in(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def label_for(image: Path, labels_folder: Path) -> Path:
    return labels_folder / f"{image.stem}.txt"


def validate_pair(image: Path, label: Path) -> set[int]:
    if not label.exists():
        raise FileNotFoundError(f"Falta etiqueta para {image.name}: {label}")
    classes: set[int] = set()
    for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Etiqueta inválida {label}, línea {number}: {line}")
        cls = int(parts[0])
        values = [float(x) for x in parts[1:]]
        if cls not in range(4) or not all(0 <= x <= 1 for x in values):
            raise ValueError(f"Valores fuera de rango en {label}, línea {number}")
        if values[2] <= 0 or values[3] <= 0:
            raise ValueError(f"Caja sin área en {label}, línea {number}")
        classes.add(cls)
    if not classes:
        raise ValueError(f"Etiqueta vacía: {label}")
    return classes


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dhash(path: Path) -> int:
    with Image.open(path) as source:
        image = source.convert("L").resize((9, 8))
    pixels = list(image.getdata())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return value


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def group_similar(items: list[dict]) -> list[list[dict]]:
    """Agrupa imágenes nuevas visualmente muy similares para no separarlas."""
    groups: list[list[dict]] = []
    group_hashes: list[list[int]] = []
    for item in items:
        assigned = False
        for idx, hashes in enumerate(group_hashes):
            if any(hamming(item["dhash"], other) <= 4 for other in hashes):
                groups[idx].append(item)
                hashes.append(item["dhash"])
                assigned = True
                break
        if not assigned:
            groups.append([item])
            group_hashes.append([item["dhash"]])
    return groups


def split_new(items: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    groups = group_similar(items)
    rng.shuffle(groups)
    target_total = round(len(items) * VAL_FRACTION_NEW)
    total_per_class = Counter(cls for item in items for cls in item["classes"])
    targets = {cls: round(total_per_class[cls] * VAL_FRACTION_NEW) for cls in range(4)}

    val_groups: list[list[dict]] = []
    val_count = 0
    val_classes = Counter()
    remaining = list(groups)
    while remaining and val_count < target_total:
        def score(group: list[dict]) -> tuple[float, float, int]:
            contribution = Counter(cls for item in group for cls in item["classes"])
            gain = sum(max(0, targets[c] - val_classes[c]) * contribution[c] for c in range(4))
            overshoot = max(0, val_count + len(group) - target_total)
            return gain - overshoot * 3, -abs(target_total - val_count - len(group)), -len(group)

        best = max(remaining, key=score)
        remaining.remove(best)
        val_groups.append(best)
        val_count += len(best)
        val_classes.update(cls for item in best for cls in item["classes"])

    val = [item for group in val_groups for item in group]
    train = [item for group in remaining for item in group]
    return train, val


def copy_pair(image: Path, label: Path, split: str, source: str, manifest: list[dict]) -> None:
    image_destination = OUT / "images" / split / image.name
    label_destination = OUT / "labels" / split / label.name
    if image_destination.exists() or label_destination.exists():
        raise FileExistsError(f"Nombre repetido al integrar: {image.name}")
    shutil.copy2(image, image_destination)
    shutil.copy2(label, label_destination)
    manifest.append({
        "split": split,
        "source": source,
        "image": image.name,
        "label": label.name,
        "sha256": sha256(image),
    })


def main() -> None:
    required = [
        V2 / "images" / "train", V2 / "labels" / "train",
        V2 / "images" / "val", V2 / "labels" / "val",
        V2 / "images" / "test", V2 / "labels" / "test",
        NEW / "images", NEW / "labels",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("ERROR: faltan estas carpetas:")
        print("\n".join(f"- {path}" for path in missing))
        raise SystemExit(1)

    if OUT.exists():
        raise SystemExit(
            f"Por seguridad no se sobrescribirá {OUT}.\n"
            "Si es una ejecución fallida, renómbrela o elimínela manualmente y vuelva a ejecutar."
        )

    new_images = images_in(NEW / "images")
    if len(new_images) != 600:
        raise SystemExit(f"Se esperaban 600 imágenes nuevas y se encontraron {len(new_images)}")

    old_hashes = set()
    for split in ("train", "val", "test"):
        for image in images_in(V2 / "images" / split):
            validate_pair(image, label_for(image, V2 / "labels" / split))
            old_hashes.add(sha256(image))

    new_items = []
    exact_duplicates = []
    for image in new_images:
        label = label_for(image, NEW / "labels")
        classes = validate_pair(image, label)
        digest = sha256(image)
        if digest in old_hashes:
            exact_duplicates.append(image.name)
            continue
        new_items.append({
            "image": image,
            "label": label,
            "classes": classes,
            "sha256": digest,
            "dhash": dhash(image),
        })

    new_train, new_val = split_new(new_items)

    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    for split in ("train", "val", "test"):
        for image in images_in(V2 / "images" / split):
            copy_pair(image, label_for(image, V2 / "labels" / split), split, "V2", manifest)
    for item in new_train:
        copy_pair(item["image"], item["label"], "train", "nuevo_600", manifest)
    for item in new_val:
        copy_pair(item["image"], item["label"], "val", "nuevo_600", manifest)

    yaml_path = (OUT / "data.yaml")
    yaml_path.write_text(
        f"path: {OUT.as_posix()}\n"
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

    with (OUT / "manifest_split.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "source", "image", "label", "sha256"])
        writer.writeheader()
        writer.writerows(manifest)

    summary_rows = []
    for split in ("train", "val", "test"):
        class_images = Counter()
        class_boxes = Counter()
        split_images = images_in(OUT / "images" / split)
        for image in split_images:
            label = label_for(image, OUT / "labels" / split)
            present = set()
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    cls = int(line.split()[0])
                    class_boxes[cls] += 1
                    present.add(cls)
            class_images.update(present)
        summary_rows.append({
            "split": split,
            "images": len(split_images),
            **{f"images_{CLASS_NAMES[c]}": class_images[c] for c in range(4)},
            **{f"boxes_{CLASS_NAMES[c]}": class_boxes[c] for c in range(4)},
        })

    with (OUT / "dataset_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    (OUT / "duplicados_exactos_omitidos.txt").write_text(
        "\n".join(exact_duplicates) + ("\n" if exact_duplicates else "Ninguno\n"),
        encoding="utf-8",
    )

    print("\nDATASET V3 PREPARADO CORRECTAMENTE")
    print(f"Ubicación: {OUT}")
    print(f"Nuevas -> train: {len(new_train)}")
    print(f"Nuevas -> val:   {len(new_val)}")
    print(f"Duplicados exactos con V2 omitidos: {len(exact_duplicates)}")
    for row in summary_rows:
        print(f"{row['split']:>5}: {row['images']} imágenes")
    print("\nEl test proviene íntegramente de V2 y no recibió imágenes nuevas.")
    print(f"Use en el entrenamiento: {yaml_path}")


if __name__ == "__main__":
    main()
