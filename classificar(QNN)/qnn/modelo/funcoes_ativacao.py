# -*- coding: utf-8 -*-
"""
Funções de Ativação
Funções de ativação para redes neurais híbridas.
"""

import numpy as np
from typing import Callable, Union

def sigmoid(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Função Sigmoid: 1 / (1 + exp(-x))."""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def relu(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Função ReLU: max(0, x)."""
    return np.maximum(0, x)

def tanh(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Função Tangente Hiperbólica."""
    return np.tanh(x)

def softmax(x: np.ndarray) -> np.ndarray:
    """
    Função Softmax.
    
    Args:
        x: Array de entrada (amostras, classes).
    """
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def identidade(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Função Identidade (linear)."""
    return x

# Derivadas para backpropagation

def d_sigmoid(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Derivada da Sigmoid."""
    s = sigmoid(x)
    return s * (1 - s)

def d_relu(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Derivada da ReLU."""
    return np.where(x > 0, 1.0, 0.0)

def d_tanh(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Derivada da Tangente Hiperbólica."""
    t = tanh(x)
    return 1 - t**2

def obter_funcao_ativacao(nome: str) -> Callable:
    """Fábrica de funções de ativação."""
    nome = nome.lower()
    if nome == "sigmoid":
        return sigmoid
    elif nome == "relu":
        return relu
    elif nome == "tanh":
        return tanh
    elif nome == "softmax":
        return softmax
    elif nome == "linear" or nome == "identidade":
        return identidade
    else:
        raise ValueError(f"Função de ativação desconhecida: {nome}")
