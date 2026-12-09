"""distribucion_tamanos_defectos.py — calcula el tamaño relativo (bbox/pieza) por clase."""
from pathlib import Path
import numpy as np

LABELS_DIR = Path("C:/Users/UNALMED/Desktop/datasets/YOLO26_tiled3/Data_Set_For_Training_YOLO_tiled_1024/labels/train")
CLASES = ['pinhole', 'hendido', 'grano', 'rayon', 'grano_esmaltado']

# YOLO labels ya vienen normalizados 0-1 respecto al frame completo -- pero
# necesitamos el tamaño relativo respecto a LA PIEZA, no al frame completo.
# Si tus tiles están recortados de forma que la pieza ocupa aprox. todo el
# frame, w/h normalizados del bbox ya son una buena aproximación directa.

datos_por_clase = {c: [] for c in CLASES}

for txt_path in LABELS_DIR.glob("*.txt"):
    with open(txt_path) as f:
        for linea in f:
            partes = linea.strip().split()
            if not partes:
                continue
            class_id = int(partes[0])
            w_norm, h_norm = float(partes[3]), float(partes[4])
            area_relativa = w_norm * h_norm  # proxy simple del tamaño relativo
            datos_por_clase[CLASES[class_id]].append(area_relativa)

for clase, valores in datos_por_clase.items():
    if valores:
        arr = np.array(valores)
        print(f"{clase}: n={len(arr)}  media={arr.mean():.5f}  "
              f"mediana={np.median(arr):.5f}  p90={np.percentile(arr, 90):.5f}  max={arr.max():.5f}")