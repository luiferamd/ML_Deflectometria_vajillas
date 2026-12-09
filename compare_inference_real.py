"""compare_inference_real.py — inferencia comparativa de 3 modelos sobre imágenes reales."""

from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np

modelos = {
    "YOLO11-baseline":  "Resultados/yolo11base_results/weights/best.pt",
    "NGASP-YOLO":       "Resultados/1st_ngasp-train_results/weights/best.pt",
    "NGASP_PARCIAL-YOLO":    "Resultados/ngasp_parcial_results/weights/best.pt",
}

IMAGES_DIR= Path("C:/Users/UNALMED/Desktop/datasets/Test_training")
OUTPUT_DIR= Path("Resultados/real_inference")

CONF = 0.25
IMGSZ_BASE = 1024
IMGSZ_LIMIT = 2848

"""Ya que las imágenes en IMAGES_DIR tienen diferentes tamaños, el rendimiento se verá muy afectado si imágenes >1024 
son escaladas a 1024 (conservando relacion de aspecto), pues la escala de los defectos será muy distinta a la del entrenamiento.
Como primera aproximación tendremos un imgsz dinámico para inferencia
"""
def imgsz_variable (w , h , base_imgsz= IMGSZ_BASE, limite_imgsz= IMGSZ_LIMIT):

    lado_mayor = max(w,h)
    if lado_mayor<= base_imgsz:
        return base_imgsz
    #redondear al multiplo de 32 más cercano
    prop= min(lado_mayor , limite_imgsz)
    return int(round(prop/32)*32)

def main():
    modelos_cargados = {nombre : YOLO(ruta) for nombre, ruta in modelos.items()}
    rutas_images = sorted(IMAGES_DIR.glob("*.png"))

    for image_path in rutas_images:
        ##leemos la imagen es escala de grises
        img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        h , w = img_gray.shape
        imgsz_dinamico = imgsz_variable(w, h)
        if img_gray is None:
            print(f"No se pudo leer imagen en ruta{image_path}")
            continue
        #dónde se guardarán las inferencias de los tres modelos
        paneles=[]
        for nombre, model in modelos_cargados.items():
            results= model.predict(
                source=img_gray,
                imgsz = imgsz_dinamico,
                conf= CONF,
                verbose = False,
            )
            r= results[0]
            anotado = r.plot()  # devuelve BGR (H, W, 3), con boxes ya dibujados

            cv2.putText(
                anotado, nombre, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA,
            )
            paneles.append(anotado)
        panel_combinado = np.hstack(paneles)
        output = OUTPUT_DIR / f"{image_path.stem}_comparacion.png"
        cv2.imwrite(str(output),panel_combinado)
    print(f"Comparaciones guardadas en: {OUTPUT_DIR}  ({len(rutas_images)} imágenes procesadas)")

if __name__ == "__main__":
    main()
