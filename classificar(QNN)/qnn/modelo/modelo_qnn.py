# -*- coding: utf-8 -*-
"""
Modelo QNN
Classe principal do Classificador Quântico de Redes Neurais.
"""

import numpy as np
import pickle
from typing import List, Union, Tuple, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantico.circuito_quantico import CircuitoQNN
from .camadas import Camada, CamadaQuantica, CamadaDensa
from .otimizador import criar_otimizador
from .funcoes_perda import obter_funcao_perda
from .funcoes_ativacao import obter_funcao_ativacao

from nucleo.excecoes import ErroModeloNaoTreinado, ErroDimensaoDados
from nucleo.configuracao import obter_configuracao
from nucleo.utilitarios import one_hot_encoding

class ClassificadorQNN:
    """Classificador híbrido Quântico-Clássico."""
    
    def __init__(
        self,
        numero_qubits: int,
        numero_camadas: int = 3,
        camadas_classicas: List[int] = [],  # [neuronios_oculta1, neuronios_oculta2]
        taxa_aprendizado: float = 0.01,
        otimizador: str = "adam",
        funcao_perda: str = "cross_entropy",
        funcao_ativacao_saida: str = "softmax"
    ):
        """
        Args:
            numero_qubits: Qubits de entrada.
            numero_camadas: Camadas variacionais quânticas.
            camadas_classicas: Lista com tamanho das camadas densas pós-quânticas.
                               A última deve ser o número de classes.
            taxa_aprendizado: Learning rate.
        """
        self.config = obter_configuracao()
        self.numero_qubits = numero_qubits
        
        # 1. Construir Componente Quântico
        self.circuito_qnn = CircuitoQNN(
            numero_qubits=numero_qubits, 
            numero_camadas=numero_camadas
        )
        
        # 2. Construir Arquitetura de Camadas
        self.camadas: List[Camada] = []
        
        # Camada Quântica
        # Entrada: n_qubits features, Saída: n_qubits medições
        self.camada_quantica = CamadaQuantica(numero_qubits, self.circuito_qnn)
        self.camadas.append(self.camada_quantica)
        
        # Camadas Clássicas Pós-processamento
        input_dim = numero_qubits
        if camadas_classicas:
            for i, output_dim in enumerate(camadas_classicas):
                ativacao = None
                d_ativacao = None
                
                # Ativação da última camada
                if i == len(camadas_classicas) - 1:
                    ativ_nome = funcao_ativacao_saida
                else:
                    ativ_nome = "relu" # Padrão para ocultas
                
                # Obter funções
                if ativ_nome == "softmax":
                    ativacao = obter_funcao_ativacao("softmax")
                    # Derivada softmax geralmente tratada na loss (cross entropy)
                    d_ativacao = None 
                else:
                    ativacao = obter_funcao_ativacao(ativ_nome)
                    # Hack: obter derivada pelo nome (simplificação)
                    from .funcoes_ativacao import d_relu, d_sigmoid, d_tanh
                    if ativ_nome == "relu": d_ativacao = d_relu
                    elif ativ_nome == "sigmoid": d_ativacao = d_sigmoid
                    elif ativ_nome == "tanh": d_ativacao = d_tanh
                
                camada = CamadaDensa(input_dim, output_dim, ativacao, d_ativacao)
                self.camadas.append(camada)
                input_dim = output_dim
        
        # 3. Configurar Treinamento
        self.otimizador_nome = otimizador
        # Criar uma instância de otimizador para CADA camada (necessário pois mantêm estado)
        self.otimizadores = []
        for _ in self.camadas:
            opt = criar_otimizador(otimizador, taxa_aprendizado=taxa_aprendizado)
            self.otimizadores.append(opt)
            
        self.funcao_perda, self.derivada_perda = obter_funcao_perda(funcao_perda)
        
        self.historico_perda = []
        self.treinado = False
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Passagem direta."""
        saida = x
        for camada in self.camadas:
            saida = camada.forward(saida)
        return saida
    
    def treinar(
        self, 
        X_treino: np.ndarray, 
        y_treino: np.ndarray, 
        epocas: int = 10,
        tamanho_lote: int = 32,
        verbose: bool = True
    ) -> List[float]:
        """Loop de treinamento."""
        
        n_amostras = X_treino.shape[0]
        
        # Verificar One-Hot
        if len(y_treino.shape) == 1 or y_treino.shape[1] == 1:
            # Assumindo classificação, converter para one-hot se necessário
            # Se a última camada tiver 1 neurônio, é regressão ou binário
            if self.camadas[-1].saida_dim > 1:
                 y_treino = one_hot_encoding(y_treino, self.camadas[-1].saida_dim)
        
        for epoca in range(epocas):
            perda_epoca = 0
            lotes = 0
            
            # Embaralhar
            indices = np.random.permutation(n_amostras)
            X_shuffled = X_treino[indices]
            y_shuffled = y_treino[indices]
            
            for i in range(0, n_amostras, tamanho_lote):
                X_lote = X_shuffled[i:i+tamanho_lote]
                y_lote = y_shuffled[i:i+tamanho_lote]
                
                # 1. Forward
                y_pred = self.forward(X_lote)
                
                # 2. Loss
                perda = self.funcao_perda(y_pred, y_lote)
                perda_epoca += perda
                lotes += 1
                
                # 3. Backward
                grad = self.derivada_perda(y_pred, y_lote)
                
                # Propagar erro de volta
                for idx_camada in reversed(range(len(self.camadas))):
                    camada = self.camadas[idx_camada]
                    grad = camada.backward(grad)
                    
                    # 4. Update
                    # Otimizador específico desta camada
                    camada.atualizar_parametros(self.otimizadores[idx_camada])
            
            media_perda = perda_epoca / lotes
            self.historico_perda.append(media_perda)
            
            if verbose:
                print(f"Época {epoca+1}/{epocas} - Perda: {media_perda:.4f}")
                
        self.treinado = True
        return self.historico_perda
    
    def prever(self, X: np.ndarray) -> np.ndarray:
        """Fazer predições."""
        if not self.treinado:
            print("Aviso: Modelo não treinado (pesos aleatórios).")
            
        predicoes = self.forward(X)
        
        # Se saída for probabilidade (softmax), retornar classe
        if self.camadas[-1].saida_dim > 1:
            return np.argmax(predicoes, axis=1)
        else:
            return np.round(predicoes).flatten()
    
    def salvar(self, caminho: str) -> None:
        """Salva o modelo em arquivo."""
        # Salvar pesos das camadas (circuitos não pickláveis facilmente se tiver lambda)
        # Simplificação: Salvar estado dos parâmetros apenas
        estado = {
            'qubits': self.numero_qubits,
            'camadas_estruturas': [type(c).__name__ for c in self.camadas],
            'parametros': [c.parametros for c in self.camadas],
            'pesos_densos': [c.pesos if isinstance(c, CamadaDensa) else None for c in self.camadas],
            'bias_densos': [c.bias if isinstance(c, CamadaDensa) else None for c in self.camadas]
        }
        with open(caminho, 'wb') as f:
            pickle.dump(estado, f)
            
    def carregar(self, caminho: str) -> None:
        """Carrega modelo."""
        with open(caminho, 'rb') as f:
            estado = pickle.load(f)
            
        # Carregar parâmetros (assumindo mesma estrutura instanciada)
        for i, camada in enumerate(self.camadas):
            camada.parametros = estado['parametros'][i]
            if isinstance(camada, CamadaDensa):
                camada.pesos = estado['pesos_densos'][i]
                camada.bias = estado['bias_densos'][i]
        
        self.treinado = True
