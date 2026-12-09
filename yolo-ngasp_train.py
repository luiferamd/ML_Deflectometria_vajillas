from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.conv import NGASPConv
from ultralytics import YOLO
from torch.utils.tensorboard import SummaryWriter

_writer = None
_step = {"batch": 0}


def log_gradient_norms(trainer):
    """
    Callback ejecutado tras el backward pass de cada batch.
    Calcula: (1) norma L2 global de TODOS los parámetros del modelo,
             (2) norma L2 agregada solo de las capas NGASPConv,
    y las registra en TensorBoard, en la misma carpeta del run actual
    (trainer.save_dir), para que aparezcan junto a las curvas de pérdida.
    """
    global _writer
    if _writer is None:
        _writer = SummaryWriter(log_dir=str(trainer.save_dir / "gradients"))

    total_sq = 0.0
    ngasp_sq = 0.0

    # Recorremos módulo por módulo para poder aislar NGASPConv específicamente
    for module in trainer.model.modules():
        is_ngasp = isinstance(module, NGASPConv)
        for p in module.parameters(recurse=False):  # solo params directos de este módulo
            if p.grad is not None:
                norm_sq = p.grad.data.norm(2).item() ** 2
                total_sq += norm_sq
                if is_ngasp:
                    ngasp_sq += norm_sq

    total_norm = total_sq ** 0.5
    ngasp_norm = ngasp_sq ** 0.5

    _writer.add_scalar("gradients/total_norm", total_norm, _step["batch"])
    _writer.add_scalar("gradients/ngasp_conv_norm", ngasp_norm, _step["batch"])
    _step["batch"] += 1

#Parámetros de entrenamiento 


def main():

    # Usa el archivo .yaml que se definió en ultralytics con los bloques NGASP
    model = YOLO('yolo11-ngasp-parcial.yaml') 
    #Activar callback para hacer seguimiento de la evolución del gradiente
    model.add_callback("on_train_batch_end", log_gradient_norms)

# 2. Entrenar
    model.train(
        data='porcelana_sanitaria_dataset.yaml', #Dataset de Julian: ~53000 train / ~9500 val
        device=0,          #
        epochs=100,
        patience = 100,  #cancelamos patience para el segundo train de ngasp
        imgsz=1024,
        batch=12,         # autobatch recomienda 11 
        workers=8,
        optimizer='SGD',
        lr0=0.01,
        momentum=0.937,
        weight_decay=5e-4,   # ID de GPU
        seed=0,                     # reproducibilidad, importante para comparar arquitecturas de forma justa
    )

def resume():
    # Carga el archivo last.pt
    model = YOLO(r'runs\detect\train\weights\last.pt')

    # Lanza el entrenamiento en modo resume=True
    # YOLO detectará automáticamente que debe seguir desde la época final a la que llegó antes del early stopping
    model.train(resume=True)

if __name__ ==  "__main__":
    #main()
    main()