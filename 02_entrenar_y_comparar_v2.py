from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(r"C:\Proyectos\YOLO_PostSismo")
DATA_YAML = ROOT / "dataset_post_sismo_v2" / "data.yaml"
RESULTS = ROOT / "resultados_post_sismo"
V1_WEIGHTS = RESULTS / "yolo26n_post_sismo" / "weights" / "best.pt"
V2_RUN_NAME = "yolo26n_post_sismo_v2"


def metrics_to_dict(metrics) -> dict:
    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "per_class": {
            name: {
                "precision": float(metrics.box.p[index]),
                "recall": float(metrics.box.r[index]),
                "mAP50": float(metrics.box.ap50[index]),
                "mAP50_95": float(metrics.box.maps[index]),
            }
            for index, name in metrics.names.items()
        },
    }


def evaluate(weights: Path, run_name: str) -> dict:
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=512,
        batch=1,
        device=0,
        workers=0,
        seed=42,
        plots=True,
        project=str(RESULTS),
        name=run_name,
        exist_ok=True,
    )
    return metrics_to_dict(metrics)


def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"No existe {DATA_YAML}. Ejecuta primero 01_crear_dataset_v2.py"
        )
    if not V1_WEIGHTS.exists():
        raise FileNotFoundError(f"No se encontró el modelo V1: {V1_WEIGHTS}")

    print("1/3 Evaluando V1 sobre el test común de V2...")
    v1_metrics = evaluate(V1_WEIGHTS, "evaluacion_v1_test_comun")

    print("2/3 Entrenando V2 desde los mejores pesos de V1...")
    model = YOLO(str(V1_WEIGHTS))
    model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=512,
        batch=1,
        patience=20,
        device=0,
        workers=0,
        seed=42,
        deterministic=True,
        cache=False,
        amp=True,
        plots=True,
        project=str(RESULTS),
        name=V2_RUN_NAME,
        exist_ok=False,
    )

    v2_weights = RESULTS / V2_RUN_NAME / "weights" / "best.pt"
    if not v2_weights.exists():
        raise FileNotFoundError(f"No se generó el mejor modelo V2: {v2_weights}")

    print("3/3 Evaluando V2 sobre el mismo test usado para V1...")
    v2_metrics = evaluate(v2_weights, "evaluacion_v2_test_comun")

    comparison = {
        "test_dataset": str(DATA_YAML),
        "v1_weights": str(V1_WEIGHTS),
        "v2_weights": str(v2_weights),
        "v1": v1_metrics,
        "v2": v2_metrics,
        "delta_v2_minus_v1": {
            key: v2_metrics[key] - v1_metrics[key]
            for key in ("precision", "recall", "mAP50", "mAP50_95")
        },
    }
    output = RESULTS / "comparacion_v1_v2.json"
    output.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nCOMPARACIÓN FINAL")
    for key in ("precision", "recall", "mAP50", "mAP50_95"):
        print(
            f"{key:10s}: V1={v1_metrics[key]:.4f} | "
            f"V2={v2_metrics[key]:.4f} | "
            f"Δ={comparison['delta_v2_minus_v1'][key]:+.4f}"
        )
    print(f"\nResultados guardados en: {output}")


if __name__ == "__main__":
    main()
