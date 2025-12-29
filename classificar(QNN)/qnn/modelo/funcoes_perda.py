# -*- coding: utf-8 -*-
"""
Funções de Perda
Funções de custo para treinar o QNN.
"""

import numpy as np
from typing import Tuple, Callable

def cross_entropy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Categorical Cross Entropy Loss.
    
    Args:
        y_pred: Predições (probabilidades).
        y_true: Labels verdadeiros (one-hot).
    """
    # Evitar log(0)
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    
    perda = -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
    return perda

def d_cross_entropy(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """
    Gradiente da Cross Entropy para Softmax output.
    Assumindo que a camada anterior é softmax, o gradiente combinado é y_pred - y_true.
    """
    return y_pred - y_true

def mse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Mean Squared Error."""
    return np.mean((y_pred - y_true) ** 2)

def d_mse(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Derivada do MSE."""
    return 2 * (y_pred - y_true) / y_true.shape[0]

def hinge_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Hinge Loss para SVM (assumindo labels -1, 1).
    """
    # Converter para -1/1 se for 0/1
    if np.min(y_true) == 0 and np.max(y_true) == 1:
        y_true_svm = 2 * y_true - 1
    else:
        y_true_svm = y_true
        
    perda = np.mean(np.maximum(0, 1 - y_true_svm * y_pred))
    return perda

def obter_funcao_perda(nome: str) -> Tuple[Callable, Callable]:
    """
    Retorna função de perda e sua derivada.
    
    Returns:
        (funcao_perda, derivada_perda)
    """
    nome = nome.lower()
    if nome == "cross_entropy":
        return cross_entropy, d_cross_entropy
    elif nome == "mse":
        return mse, d_mse
    elif nome == "hinge":
        # Derivada do Hinge não implementada generosamente aqui para simplificação
        return hinge_loss, lambda yp, yt: np.zeros_like(yp) 
    else:
        raise ValueError(f"Função de perda desconhecida: {nome}")
