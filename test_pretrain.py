"""
check_environment.py
Verificaciones previas al entrenamiento: GPU, dataset, coherencia de clases,
y una mini-corrida de 1 batch para confirmar que todo el pipeline funciona.
"""
import torch
from pathlib import Path
import yaml

"""
def check_gpu():
    print("=== GPU ===")
    assert torch.cuda.is_available(), "CUDA no disponible"
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Capability: {torch.cuda.get_device_capability(0)}")  # debe ser (12, 0) para RTX 5080
    print(f"VRAM total: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"PyTorch: {torch.__version__}  |  CUDA: {torch.version.cuda}")


def check_dataset(data_yaml_path):
    print("\n=== Dataset ===")
    with open(data_yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    base = Path(cfg["path"])
    for split in ["train", "val", "test"]:
        if split not in cfg:
            continue
        img_dir = base / cfg[split]
        lbl_dir = Path(str(img_dir).replace("images", "labels"))

        imgs = list(img_dir.glob("*.*"))
        lbls = list(lbl_dir.glob("*.txt"))
        print(f"{split}: {len(imgs)} imágenes, {len(lbls)} labels  "
              f"({'OK' if abs(len(imgs) - len(lbls)) < len(imgs)*0.05 else 'REVISAR diferencia grande'})")

    print(f"\nClases ({len(cfg['names'])}): {cfg['names']}")


def check_dry_run(model_yaml, data_yaml_path):
    print("\n=== Dry run (1 batch) ===")
    from ultralytics.models import YOLO
    model = YOLO(model_yaml)
    # epochs=1 con muy pocas iteraciones solo para confirmar que el pipeline corre sin error
    model.train(data=data_yaml_path, epochs=1, imgsz=1024, batch=2, workers=0, plots=False, verbose=False)
    print("Dry run completado sin errores.")


if __name__ == "__main__":
    check_gpu()
    check_dataset("porcelana_sanitaria_dataset.yaml")
    check_dry_run("yolo11-ngasp.yaml", "porcelana_sanitaria_dataset.yaml")
    """

"""check_batch.py — descubre el batch físico óptimo por arquitectura, sin entrenar."""
from ultralytics.models import YOLO
from ultralytics.utils.autobatch import check_train_batch_size

configs = {
    "baseline": "yolo11.yaml",
    "ngasp": "yolo11-ngasp.yaml",
}


model = YOLO( "yolo11.yaml")
model.model.to("cuda")
batch_optimo = check_train_batch_size(model.model, imgsz=1024, amp=True)
print(f" batch físico óptimo sugerido = {batch_optimo}")