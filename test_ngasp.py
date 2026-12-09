from ultralytics.nn.tasks import DetectionModel
import torch

model = DetectionModel(cfg='yolo11-ngasp.yaml', ch=1, nc=5)
model.eval()

out = model(torch.randn(1, 1, 640, 640))

print("Tipo de salida:", type(out))

if isinstance(out, dict):
    for k, v in out.items():
        shape = v.shape if hasattr(v, "shape") else type(v)
        print(f"  {k}: {shape}")
elif isinstance(out, (list, tuple)):
    for i, o in enumerate(out):
        shape = o.shape if hasattr(o, "shape") else type(o)
        print(f"  [{i}]: {shape}")
else:
    print("shape:", out.shape)