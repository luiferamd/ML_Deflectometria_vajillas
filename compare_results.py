"""compare_models.py — tabla comparativa completa: baseline, NGASP, NGASP+BN."""
from ultralytics import YOLO
import pandas as pd

modelos = {
    "YOLO11-baseline":  r"Resultados\yolo11base_results\weights\best.pt",
    "NGASP-YOLO":       r"Resultados\1st_ngasp-train_results\weights\best.pt",
    "NGASP_PARCIAL-YOLO":    r"Resultados\ngasp_parcial_results\weights\best.pt",   
}

DATA_YAML = "porcelana_sanitaria_dataset.yaml"

def main():
    filas_agregadas = []
    filas_por_clase = []
    for nombre, ruta in modelos.items():
        model = YOLO(ruta)
        metrics = model.val(data=DATA_YAML, split="val") 

        filas_agregadas.append({
            "Modelo": nombre,
            "Precision": metrics.box.mp,
            "Recall": metrics.box.mr,
            "mAP50": metrics.box.map50,
            "mAP50-95": metrics.box.map,
        })

        for i, clase in model.names.items():
            filas_por_clase.append({
                "Modelo": nombre,
                "Clase": clase,
                "Precision": metrics.box.p[i],
                "Recall": metrics.box.r[i],
                "mAP50": metrics.box.ap50[i],
                "mAP50-95": metrics.box.ap[i],
            })

    df_agregado = pd.DataFrame(filas_agregadas)
    df_por_clase = pd.DataFrame(filas_por_clase)

    print("=== Comparación agregada ===")
    print(df_agregado.to_string(index=False))

    print("\n=== Comparación por clase ===")
    print(df_por_clase.pivot(index="Clase", columns="Modelo", values="mAP50-95").to_string())

    df_agregado.to_csv("comparacion_agregada.csv", index=False)
    df_por_clase.to_csv("comparacion_por_clase.csv", index=False)

if __name__ == "__main__":
    main()