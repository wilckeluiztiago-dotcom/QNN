# -*- coding: utf-8 -*-
"""
Gráficos
Geração de gráficos de treinamento e avaliação.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Optional

def plotar_historico_treinamento(
    historico: Dict[str, List[float]], 
    salvar_em: Optional[str] = None
) -> None:
    """
    Plota curvas de perda e acurácia.
    
    Args:
        historico: Dicionário com listas (perda_treino, perda_val, acuracia_val).
        salvar_em: Caminho para salvar imagem.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Perda
    if 'perda_treino' in historico:
        ax1.plot(historico['perda_treino'], label='Treino')
    if 'perda_val' in historico:
        ax1.plot(historico['perda_val'], label='Validação')
    
    ax1.set_title("Curva de Perda")
    ax1.set_xlabel("Épocas")
    ax1.set_ylabel("Perda")
    ax1.legend()
    ax1.grid(True)
    
    # Acurácia
    if 'acuracia_val' in historico:
        ax2.plot(historico['acuracia_val'], label='Validação', color='green')
        ax2.set_title("Acurácia de Validação")
        ax2.set_xlabel("Épocas")
        ax2.set_ylabel("Acurácia")
        ax2.legend()
        ax2.grid(True)
    
    plt.tight_layout()
    
    if salvar_em:
        plt.savefig(salvar_em)
        print(f"Gráfico salvo em {salvar_em}")
    else:
        plt.show()

def plotar_fronteira_decisao(
    modelo, 
    X: np.ndarray, 
    y: np.ndarray, 
    resolucao: float = 0.1,
    salvar_em: Optional[str] = None
) -> None:
    """
    Plota fronteira de decisão para dados 2D.
    
    Args:
        modelo: Modelo treinado (com método prever).
        X: Dados (devem ser 2D ou projetados em 2D).
        y: Labels.
        resolucao: Resolução do grid.
    """
    if X.shape[1] != 2:
        print("Aviso: Plotagem de fronteira apenas para dados 2D.")
        return
        
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, resolucao),
        np.arange(y_min, y_max, resolucao)
    )
    
    # Prever para cada ponto do grid
    grid = np.c_[xx.ravel(), yy.ravel()]
    
    # Pode ser lento se forward quântico for demorado
    Z = modelo.prever(grid)
    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.4)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=20, edgecolor='k')
    plt.title("Fronteira de Decisão QNN")
    
    if salvar_em:
        plt.savefig(salvar_em)
    else:
        plt.show()
