# -*- coding: utf-8 -*-
"""
Métricas de Avaliação
Cálculo de métricas de desempenho para classificação.
"""

import numpy as np
from typing import Dict

def calc_acuracia(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula acurácia."""
    # Lidar com one-hot
    if y_true.ndim > 1:
        y_true = np.argmax(y_true, axis=1)
    if y_pred.ndim > 1:
        y_pred = np.argmax(y_pred, axis=1)
        
    return float(np.mean(y_true == y_pred))

def calc_precisao(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula precisão (macro average)."""
    if y_true.ndim > 1: y_true = np.argmax(y_true, axis=1)
    if y_pred.ndim > 1: y_pred = np.argmax(y_pred, axis=1)
    
    classes = np.unique(np.concatenate([y_true, y_pred]))
    precisoes = []
    
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        if tp + fp > 0:
            precisoes.append(tp / (tp + fp))
        else:
            precisoes.append(0.0)
            
    return float(np.mean(precisoes)) if precisoes else 0.0

def calc_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula recall (macro average)."""
    if y_true.ndim > 1: y_true = np.argmax(y_true, axis=1)
    if y_pred.ndim > 1: y_pred = np.argmax(y_pred, axis=1)
    
    classes = np.unique(np.concatenate([y_true, y_pred]))
    recalls = []
    
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fn > 0:
            recalls.append(tp / (tp + fn))
        else:
            recalls.append(0.0)
            
    return float(np.mean(recalls)) if recalls else 0.0

def calc_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula F1-Score."""
    p = calc_precisao(y_true, y_pred)
    r = calc_recall(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)

def calcular_todas_metricas(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calcula dicionário com todas métricas."""
    return {
        "acuracia": calc_acuracia(y_true, y_pred),
        "precisao": calc_precisao(y_true, y_pred),
        "recall": calc_recall(y_true, y_pred),
        "f1": calc_f1(y_true, y_pred)
    }
