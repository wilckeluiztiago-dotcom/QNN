# -*- coding: utf-8 -*-
"""
Treinador
Classe facilitadora para gerenciar sessões de treinamento.
"""

import numpy as np
import pickle
from typing import Dict, Any, Optional

from .metricas import calcular_todas_metricas
from nucleo.configuracao import obter_configuracao
from nucleo.utilitarios import dividir_dados

class TreinadorQNN:
    """Gerenciador de treinamento avançado (com early stopping, checkpointing)."""
    
    def __init__(self, modelo):
        self.modelo = modelo
        self.config = obter_configuracao()
        self.melhor_perda = float('inf')
        self.paciencia_atual = 0
        
    def treinar_com_validacao(
        self,
        X: np.ndarray,
        y: np.ndarray,
        proporcao_val: float = 0.2,
        epocas: int = 50,
        paciencia: int = 5,
        caminho_checkpoint: str = "melhor_modelo.pkl"
    ):
        """Treina com conjunto de validação e early stopping."""
        
        # Dividir dados
        X_treino, X_val, y_treino, y_val = dividir_dados(
            X, y, proporcao_teste=proporcao_val
        )
        
        historico = {
            "perda_treino": [],
            "perda_val": [],
            "acuracia_val": []
        }
        
        print(f"Treinando em {len(X_treino)} amostras, validando em {len(X_val)}...")
        
        for epoca in range(epocas):
            # 1. Treinar uma época (adaptar método treinar do modelo para 1 época se possível,
            # ou treinar incrementalmente. O modelo atual treina N épocas de uma vez.
            # Vamos modificar o loop aqui para chamar treinar com epocas=1 e manter estado)
            
            perda_treino = self.modelo.treinar(X_treino, y_treino, epocas=1, verbose=False)[0]
            historico["perda_treino"].append(perda_treino)
            
            # 2. Validar
            preds_val = self.modelo.prever(X_val)
            metricas = calcular_todas_metricas(y_val, preds_val)
            
            # Calcular Loss de validação (aproximada ou exata se implementada)
            # Como prever retorna classes, não temos a loss exata aqui facilmente sem a prob
            # Usaremos acurácia como proxy ou perda inversa
            
            acc = metricas["acuracia"]
            historico["acuracia_val"].append(acc)
            perda_val = 1.0 - acc # Proxy simplificado para loss
            historico["perda_val"].append(perda_val)
            
            print(f"Época {epoca+1} - Treino Loss: {perda_treino:.4f} - Val Acc: {acc:.4f}")
            
            # 3. Checkpoint & Early Stopping
            if perda_val < self.melhor_perda:
                self.melhor_perda = perda_val
                self.paciencia_atual = 0
                self.modelo.salvar(caminho_checkpoint)
            else:
                self.paciencia_atual += 1
                
            if self.paciencia_atual >= paciencia:
                print("Parada antecipada (Early Stopping)!")
                break
                
        # Carregar melhor modelo
        self.modelo.carregar(caminho_checkpoint)
        return historico
