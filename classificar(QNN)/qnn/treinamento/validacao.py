# -*- coding: utf-8 -*-
"""
Validação
Funções para validação cruzada e validação de treinamento.
"""

import numpy as np
from typing import List, Tuple, Dict, Any

from .metricas import calcular_todas_metricas
from nucleo.utilitarios import dividir_dados

def validacao_kfold(
    modelo_classe,
    params_modelo: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    epocas: int = 10
) -> Dict[str, List[float]]:
    """
    Executa K-Fold Cross Validation.
    
    Args:
        modelo_classe: Classe do modelo (ex: ClassificadorQNN).
        params_modelo: Dicionário de parâmetros para instanciar o modelo.
        X: Dados.
        y: Labels.
        k: Número de folds.
        epocas: Épocas de treino por fold.
        
    Returns:
        Dicionário com histórico de métricas.
    """
    n_amostras = len(X)
    fold_size = n_amostras // k
    indices = np.random.permutation(n_amostras)
    
    resultados = {
        "acuracia": [],
        "perda": []
    }
    
    print(f"Iniciando Validação Cruzada {k}-Fold...")
    
    for i in range(k):
        # Separar índices
        idx_val = indices[i*fold_size : (i+1)*fold_size]
        idx_treino = np.concatenate([indices[:i*fold_size], indices[(i+1)*fold_size:]])
        
        X_treino, y_treino = X[idx_treino], y[idx_treino]
        X_val, y_val = X[idx_val], y[idx_val]
        
        # Instanciar novo modelo
        modelo = modelo_classe(**params_modelo)
        
        # Treinar
        hist_perda = modelo.treinar(X_treino, y_treino, epocas=epocas, verbose=False)
        
        # Avaliar
        preds = modelo.prever(X_val)
        metricas = calcular_todas_metricas(y_val, preds)
        
        resultados["acuracia"].append(metricas["acuracia"])
        resultados["perda"].append(hist_perda[-1])
        
        print(f"Fold {i+1}/{k} - Acurácia: {metricas['acuracia']:.4f}")
        
    return resultados
