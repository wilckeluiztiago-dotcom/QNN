# -*- coding: utf-8 -*-
"""
Otimizadores
Algoritmos de otimização para atualizar os parâmetros do QNN.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Optional

class OtimizadorBase(ABC):
    """Classe base para otimizadores."""
    
    def __init__(self, taxa_aprendizado: float = 0.01):
        self.lr = taxa_aprendizado
        self.iteracao = 0
        
    @abstractmethod
    def atualizar(self, parametros: np.ndarray, gradientes: np.ndarray) -> np.ndarray:
        """
        Atualiza os parâmetros com base nos gradientes.
        
        Args:
            parametros: Parâmetros atuais.
            gradientes: Gradientes calculados.
            
        Returns:
            Novos parâmetros.
        """
        pass
    
    def zerar_gradientes(self):
        """Limpa estados se necessário (opcional)."""
        pass


class SGD(OtimizadorBase):
    """Stochastic Gradient Descent básico."""
    
    def __init__(self, taxa_aprendizado: float = 0.01, momento: float = 0.0):
        super().__init__(taxa_aprendizado)
        self.momento = momento
        self.velocidade = None
        
    def atualizar(self, parametros: np.ndarray, gradientes: np.ndarray) -> np.ndarray:
        if self.velocidade is None:
            self.velocidade = np.zeros_like(parametros)
            
        self.velocidade = self.momento * self.velocidade - self.lr * gradientes
        novos_parametros = parametros + self.velocidade
        
        self.iteracao += 1
        return novos_parametros


class Adam(OtimizadorBase):
    """
    Otimizador Adam (Adaptive Moment Estimation).
    """
    
    def __init__(
        self, 
        taxa_aprendizado: float = 0.01, 
        beta1: float = 0.9, 
        beta2: float = 0.999, 
        epsilon: float = 1e-8
    ):
        super().__init__(taxa_aprendizado)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None  # Primeiro momento
        self.v = None  # Segundo momento
        
    def atualizar(self, parametros: np.ndarray, gradientes: np.ndarray) -> np.ndarray:
        if self.m is None:
            self.m = np.zeros_like(parametros)
            self.v = np.zeros_like(parametros)
        
        self.iteracao += 1
        
        # Atualizar momentos
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradientes
        self.v = self.beta2 * self.v + (1 - self.beta2) * (gradientes ** 2)
        
        # Correção de bias
        m_hat = self.m / (1 - self.beta1 ** self.iteracao)
        v_hat = self.v / (1 - self.beta2 ** self.iteracao)
        
        # Atualização dos parâmetros
        novos_parametros = parametros - self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
        
        return novos_parametros


class SPSA(OtimizadorBase):
    """
    Simultaneous Perturbation Stochastic Approximation.
    Otimo para hardware quântico ruidoso, pois estima gradiente com apenas 2 medições (+/-).
    
    Nota: A implementação padrão aqui espera receber o gradiente JÁ CALCULADO.
    Para SPSA real, a lógica de estimativa de gradiente deve estar no loop de treino.
    Aqui implementamos a lógica de *atualização* baseada em um 'gradiente' (que seria o g_k do SPSA).
    """
    
    def __init__(
        self, 
        taxa_aprendizado: float = 0.01, # a
        c: float = 0.1, 
        alpha: float = 0.602, 
        gamma: float = 0.101,
        A: float = 0.0
    ):
        """
        Args:
            taxa_aprendizado: Parâmetro 'a' do SPSA.
        """
        super().__init__(taxa_aprendizado)
        self.a = taxa_aprendizado
        self.c = c
        self.alpha = alpha
        self.gamma = gamma
        self.A = A
        
    def atualizar(self, parametros: np.ndarray, gradientes: np.ndarray) -> np.ndarray:
        # SPSA tem decaimento de learning rate específico
        ak = self.a / ((self.iteracao + 1 + self.A) ** self.alpha)
        
        novos_parametros = parametros - ak * gradientes
        self.iteracao += 1
        
        return novos_parametros


def criar_otimizador(nome: str, **kwargs) -> OtimizadorBase:
    """Fábrica de otimizadores."""
    nome = nome.lower()
    if nome == "sgd":
        return SGD(**kwargs)
    elif nome == "adam":
        return Adam(**kwargs)
    elif nome == "spsa":
        return SPSA(**kwargs)
    else:
        # Default para Adam se não reconhecer
        return Adam(**kwargs)
