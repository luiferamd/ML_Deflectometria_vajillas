#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_gradient_tfevents.py
==========================
Lee los datos de norma de gradientes directamente desde el archivo
binario de TensorBoard (events.out.tfevents...) y genera la gráfica
en escala logarítmica con diagnóstico de valores.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def extract_scalar(ea: EventAccumulator, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """Extrae (steps, values) para un tag escalar dado."""
    events = ea.Scalars(tag)
    steps = np.array([e.step for e in events], dtype=np.int64)
    vals = np.array([e.value for e in events], dtype=np.float32)
    return steps, vals


def main():
    grad_dir = Path("/home/odp/ProyectosODP/deflectometry_detection/ultralytics/runs/detect/train-6/gradients")
    out_path = grad_dir.parent / "grafica_gradientes_log.png"

    tfevent_files = sorted(grad_dir.glob("events.out.tfevents*"))
    if not tfevent_files:
        raise SystemExit(f"[X] No se encontraron archivos tfevents en: {grad_dir}")

    event_file = tfevent_files[-1]
    print(f"Leyendo binario de TensorBoard: {event_file.name}")

    ea = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    ea.Reload()

    tags = ea.Tags().get("scalars", [])
    print(f"Tags encontrados: {tags}")

    tag_total = next((t for t in tags if "total_norm" in t), None)
    tag_ngasp = next((t for t in tags if "ngasp" in t), None)

    if not tag_total:
        raise SystemExit(f"[X] No se encontró el tag de norma total. Tags disponibles: {tags}")

    steps_tot, vals_tot = extract_scalar(ea, tag_total)
    has_ngasp = False
    vals_ng = None

    if tag_ngasp:
        steps_ng, vals_ng = extract_scalar(ea, tag_ngasp)
        has_ngasp = np.any(vals_ng > 0)

    # Diagnóstico en consola
    print(f"-> Total Norm: {len(vals_tot)} pasos | min={vals_tot.min():.4e}, max={vals_tot.max():.4e}, positivos={(vals_tot > 0).sum()}")
    if vals_ng is not None:
        print(f"-> NGASP Norm: {len(vals_ng)} pasos | min={vals_ng.min():.4e}, max={vals_ng.max():.4e}, positivos={(vals_ng > 0).sum()}")

    # Filtrar solo pasos con norma total positiva (> 0)
    valid_mask = vals_tot > 0
    steps = steps_tot[valid_mask]
    vals_tot = vals_tot[valid_mask]

    if len(steps) == 0:
        raise SystemExit("[X] La norma total de gradientes es 0 en todos los pasos registrados.")

    # Media móvil para suavizar oscilaciones entre batches
    window = min(80, max(len(steps) // 15, 5))
    s_tot = pd.Series(vals_tot).rolling(window=window, min_periods=1).mean()

    # ── Configurar figura ──
    if has_ngasp:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), dpi=200, sharex=True)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(14, 6), dpi=200)

    fig.suptitle("Evolución de la Norma L2 del Gradiente (Escala Logarítmica)", fontsize=15, fontweight="bold")

    # Panel 1: Norma Total
    ax1.plot(steps, vals_tot, color="#1f77b4", alpha=0.18, lw=0.7)
    ax1.plot(steps, s_tot, label=f"Norma Total del Modelo (Media móvil w={window})", color="#1f77b4", lw=2.0)

    if has_ngasp and vals_ng is not None:
        vals_ng = vals_ng[valid_mask]
        s_ng = pd.Series(vals_ng).rolling(window=window, min_periods=1).mean()
        ax1.plot(steps, vals_ng, color="#ff7f0e", alpha=0.18, lw=0.7)
        ax1.plot(steps, s_ng, label=f"Norma Capas NGASPConv (Media móvil w={window})", color="#ff7f0e", lw=2.0)

    ax1.set_yscale("log")
    ax1.set_ylabel("Norma L2 (Escala Log)", fontsize=11)
    ax1.set_xlabel("Paso de Optimización (Step / Batch)", fontsize=11)
    ax1.set_title("Magnitud del Gradiente (Estabilidad del Entrenamiento)", fontsize=11)
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", framealpha=0.9)

    # Panel 2: Ratio solo si NGASP registró datos > 0
    if has_ngasp and vals_ng is not None:
        ratio = (vals_ng / vals_tot) * 100.0
        s_ratio = pd.Series(ratio).rolling(window=window, min_periods=1).mean()
        ax2.plot(steps, ratio, color="#2ca02c", alpha=0.18, lw=0.7)
        ax2.plot(steps, s_ratio, label=f"% Gradiente en capas NGASP (w={window})", color="#2ca02c", lw=2.0)
        ax2.set_ylabel("% Contribución", fontsize=11)
        ax2.set_xlabel("Paso de Optimización (Step / Batch)", fontsize=11)
        ax2.set_title("Participación Relativa de NGASPConv en la Retropropagación", fontsize=11)
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"\n[OK] Gráfica de gradientes generada exitosamente en:\n{out_path}")


if __name__ == "__main__":
    main()