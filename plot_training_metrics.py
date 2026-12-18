#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_training_metrics.py
========================
Genera gráficas de entrenamiento de YOLO11 + NGASP:
  1. Métricas y pérdidas por Época (a partir de results.csv).
  2. Evolución de la norma de gradientes en escala logarítmica (a partir de gradients.csv).

Uso:
  python plot_training_metrics.py
  python plot_training_metrics.py --run-dir /ruta/a/runs/detect/train-6
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Modo sin interfaz gráfica (headless) para servidores Ubuntu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_yolo_results(results_csv: Path, out_path: Path) -> bool:
    """
    Lee results.csv y genera un panel con pérdidas y métricas de detección por época.
    """
    if not results_csv.exists() or results_csv.stat().st_size == 0:
        print(f"[!] No se encontró o está vacío: {results_csv}")
        return False

    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()  # Limpiar espacios en cabeceras de Ultralytics

    if "epoch" not in df.columns or len(df) == 0:
        print("[!] results.csv no contiene datos válidos aún.")
        return False

    epochs = df["epoch"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=200)
    fig.suptitle("Evolución del Entrenamiento YOLO11 por Época", fontsize=15, fontweight="bold")

    # ── Subplot 1: Pérdidas de Entrenamiento ──
    ax = axes[0, 0]
    for col, label, color in [
        ("train/box_loss", "Box Loss", "#1f77b4"),
        ("train/cls_loss", "Class Loss", "#ff7f0e"),
        ("train/dfl_loss", "DFL Loss", "#2ca02c"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], label=label, color=color, lw=1.8)
    ax.set_title("Pérdidas de Entrenamiento (Train)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida (Loss)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    # ── Subplot 2: Pérdidas de Validación ──
    ax = axes[0, 1]
    for col, label, color in [
        ("val/box_loss", "Val Box Loss", "#1f77b4"),
        ("val/cls_loss", "Val Class Loss", "#ff7f0e"),
        ("val/dfl_loss", "Val DFL Loss", "#2ca02c"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], label=label, color=color, lw=1.8, linestyle="--")
    ax.set_title("Pérdidas de Validación (Val)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida (Loss)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    # ── Subplot 3: Métricas mAP ──
    ax = axes[1, 0]
    if "metrics/mAP50(B)" in df.columns:
        ax.plot(epochs, df["metrics/mAP50(B)"], label="mAP@50", color="#d62728", lw=2.2)
    if "metrics/mAP50-95(B)" in df.columns:
        ax.plot(epochs, df["metrics/mAP50-95(B)"], label="mAP@50-95", color="#9467bd", lw=2.2)
    ax.set_title("Métricas de Precisión Media (mAP)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Época")
    ax.set_ylabel("Score [0 - 1]")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")

    # ── Subplot 4: Precisión vs. Recall ──
    ax = axes[1, 1]
    if "metrics/precision(B)" in df.columns:
        ax.plot(epochs, df["metrics/precision(B)"], label="Precision", color="#17becf", lw=1.8)
    if "metrics/recall(B)" in df.columns:
        ax.plot(epochs, df["metrics/recall(B)"], label="Recall", color="#bcbd22", lw=1.8)
    ax.set_title("Precisión y Recall", fontsize=11, fontweight="bold")
    ax.set_xlabel("Época")
    ax.set_ylabel("Score [0 - 1]")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Gráfica de métricas guardada en: {out_path}")
    return True


def plot_gradients(gradients_csv: Path, out_path: Path, smooth_window: int = 50) -> bool:
    """
    Lee gradients.csv y grafica la evolución de la norma L2 en escala logarítmica.
    Incluye traza cruda semi-transparente + media móvil suave.
    """
    if not gradients_csv.exists() or gradients_csv.stat().st_size == 0:
        print(f"[!] No se encontró o está vacío: {gradients_csv}")
        return False

    df = pd.read_csv(gradients_csv)
    df.columns = df.columns.str.strip()

    required_cols = {"step", "total_norm", "ngasp_conv_norm"}
    if not required_cols.issubset(df.columns) or len(df) == 0:
        print("[!] gradients.csv no contiene las columnas requeridas.")
        return False

    # Filtrar valores no positivos para evitar problemas en escala logarítmica
    df["total_norm"] = pd.to_numeric(df["total_norm"], errors="coerce")
    df["ngasp_conv_norm"] = pd.to_numeric(df["ngasp_conv_norm"], errors="coerce")
    df = df.dropna(subset=["total_norm", "ngasp_conv_norm"])
    df = df[(df["total_norm"] > 0) & (df["ngasp_conv_norm"] > 0)]

    if len(df) == 0:
        print("[!] No hay gradientes positivos para graficar en escala logarítmica.")
        return False

    steps = df["step"]
    tot_norm = df["total_norm"]
    ng_norm = df["ngasp_conv_norm"]

    # Media móvil para suavizar el ruido entre batches individuales
    window = min(smooth_window, max(len(df) // 10, 3))
    tot_smooth = tot_norm.rolling(window=window, min_periods=1).mean()
    ng_smooth = ng_norm.rolling(window=window, min_periods=1).mean()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), dpi=200, sharex=True)
    fig.suptitle("Evolución de la Norma L2 del Gradiente (Escala Logarítmica)", fontsize=15, fontweight="bold")

    # ── Panel 1: Normas L2 en escala Log ──
    # Datos crudos semi-transparentes
    ax1.plot(steps, tot_norm, color="#1f77b4", alpha=0.18, lw=0.8)
    ax1.plot(steps, ng_norm, color="#ff7f0e", alpha=0.18, lw=0.8)
    # Media móvil destacada
    ax1.plot(steps, tot_smooth, label=f"Norma Total (Media móvil w={window})", color="#1f77b4", lw=2.0)
    ax1.plot(steps, ng_smooth, label=f"Norma Capas NGASPConv (Media móvil w={window})", color="#ff7f0e", lw=2.0)

    ax1.set_yscale("log")
    ax1.set_ylabel("Norma L2 (Escala Log)", fontsize=11)
    ax1.set_title("Magnitud del Gradiente (Estabilidad de Aprendizaje)", fontsize=11)
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", framealpha=0.9)

    # Eje secundario superior para mostrar la equivalencia en Épocas
    if "epoch" in df.columns:
        ax_top = ax1.twiny()
        ax_top.set_xlim(ax1.get_xlim())
        # Tomar 6 marcas representativas a lo largo del entrenamiento
        step_sample = np.linspace(steps.iloc[0], steps.iloc[-1], 6).astype(int)
        epoch_labels = [f"Época {int(df.loc[df['step'] >= s, 'epoch'].iloc[0])}" for s in step_sample]
        ax_top.set_xticks(step_sample)
        ax_top.set_xticklabels(epoch_labels, fontsize=9, color="#555555")

    # ── Panel 2: Ratio de Contribución de NGASPConv respecto al Total ──
    ratio = (ng_norm / tot_norm) * 100.0
    ratio_smooth = ratio.rolling(window=window, min_periods=1).mean()

    ax2.plot(steps, ratio, color="#2ca02c", alpha=0.20, lw=0.8)
    ax2.plot(steps, ratio_smooth, label=f"% Gradiente en bloques NGASP (w={window})", color="#2ca02c", lw=2.0)
    ax2.set_ylabel("% Contribución", fontsize=11)
    ax2.set_xlabel("Paso de Optimización (Step / Batch)", fontsize=11)
    ax2.set_title("Participación Relativa de NGASPConv en la Retropropagación", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Gráfica de gradientes guardada en: {out_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/home/odp/ProyectosODP/deflectometry_detection/ultralytics/runs/detect/train-6"),
        help="Ruta de la carpeta del entrenamiento activo (ej. .../train-6)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=50,
        help="Ventana de media móvil para suavizar la traza de gradientes (default: 50 pasos)",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise SystemExit(f"[X] No existe la carpeta: {run_dir}")

    results_csv = run_dir / "results.csv"
    gradients_csv = run_dir / "gradients.csv"

    out_metrics = run_dir / "grafica_yolo_metricas.png"
    out_grads = run_dir / "grafica_gradientes_log.png"

    print("=" * 60)
    print(f"Generando gráficas desde: {run_dir.name}")
    print("=" * 60)

    plot_yolo_results(results_csv, out_metrics)
    plot_gradients(gradients_csv, out_grads, smooth_window=args.window)

    print("=" * 60)
    print("Completado. Puedes abrir los PNGs generados en la carpeta del run.")


if __name__ == "__main__":
    main()