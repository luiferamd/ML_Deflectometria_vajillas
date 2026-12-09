import pandas as pd
import matplotlib.pyplot as plt

modelos = {
    "YOLO11-baseline":  "Resultados/yolo11base_results/results.csv",
    "NGASP-YOLO":       "Resultados/1st_ngasp-train_results/results.csv",
    "NGASP_PARCIAL-YOLO":    "Resultados/ngasp_parcial_results/results.csv",
}
#Guardar en un dataframe los resultados de los .csv
dfs = { nombre : pd.read_csv(ruta) for nombre,ruta in modelos.items()}

# Mismos 10 paneles que results.png, pero con las 3 corridas superpuestas en cada uno
metricas = [
    "train/box_loss", "train/cls_loss", "train/dfl_loss",
    "metrics/precision(B)", "metrics/recall(B)",
    "val/box_loss", "val/cls_loss", "val/dfl_loss",
    "metrics/mAP50(B)", "metrics/mAP50-95(B)",
]

fig, axes = plt.subplots(2 , 5 , figsize = (22,8))
#se aplana la matriz axes para correr en ciclo for
axes = axes.flatten()

for ax, metrica in zip(axes,metricas):
    for nombre,df in dfs.items():
        if metrica in df.columns:
            ax.plot(df["epoch"], df[metrica], label=nombre, alpha= 0.8)
    ax.set_title(metrica)
    ax.set_xlabel("epoch")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05))

plt.tight_layout()
plt.savefig("comparacion_curvas.png", bbox_inches="tight", dpi=150)
print("Guardado: comparacion_curvas.png")