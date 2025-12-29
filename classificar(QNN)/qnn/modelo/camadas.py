# -*- coding: utf-8 -*-
"""
Camadas da Rede Neural
Abstrações para camadas híbridas (Clássicas e Quânticas).
"""

import numpy as np
import cirq
import sympy
from typing import Optional, List, Tuple
from abc import ABC, abstractmethod

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantico.circuito_quantico import CircuitoQNN
from quantico.medicao import pos_processamento_media_z
from nucleo.configuracao import obter_configuracao
from nucleo.excecoes import ErroConfiguracao


class Camada(ABC):
    """Classe base para camadas."""
    
    def __init__(self, entrada_dim: int, saida_dim: int):
        self.entrada_dim = entrada_dim
        self.saida_dim = saida_dim
        self.parametros = np.array([])
        self.gradientes = np.array([])
        
    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Propagação direta."""
        pass
    
    @abstractmethod
    def backward(self, grad_saida: np.ndarray, taxa_aprendizado: float) -> np.ndarray:
        """Retropropagação."""
        pass
    
    def atualizar_parametros(self, otimizador) -> None:
        """Atualiza parâmetros usando o otimizador."""
        if len(self.parametros) > 0:
            self.parametros = otimizador.atualizar(self.parametros, self.gradientes)


class CamadaDensa(Camada):
    """Camada Densa Clássica."""
    
    def __init__(self, entrada_dim: int, saida_dim: int, ativacao=None, d_ativacao=None):
        super().__init__(entrada_dim, saida_dim)
        # Inicialização He
        self.pesos = np.random.randn(entrada_dim, saida_dim) * np.sqrt(2. / entrada_dim)
        self.bias = np.zeros(saida_dim)
        self.ativacao = ativacao
        self.d_ativacao = d_ativacao
        
        # Cache para backward
        self.entrada = None
        self.z = None
        
        # Achatar parâmetros para interface com otimizador (se necessário)
        # Por simplicidade, mantemos separados e atualizamos manualmente
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.entrada = x
        self.z = np.dot(x, self.pesos) + self.bias
        
        if self.ativacao:
            return self.ativacao(self.z)
        return self.z
    
    def backward(self, grad_saida: np.ndarray, taxa_aprendizado: float = 0.0) -> np.ndarray:
        """
        Calcula gradientes e retorna erro para camada anterior.
        Nota: A atualização de pesos é feita separadamente ou aqui se for SGD simples.
        Para otimizadores complexos, apenas calculamos gradientes.
        """
        if self.d_ativacao:
            grad_saida = grad_saida * self.d_ativacao(self.z)
            
        grad_pesos = np.dot(self.entrada.T, grad_saida)
        grad_bias = np.sum(grad_saida, axis=0)
        grad_entrada = np.dot(grad_saida, self.pesos.T)
        
        # Armazenar gradientes para o otimizador
        self.grad_pesos = grad_pesos
        self.grad_bias = grad_bias
        
        return grad_entrada
    
    def atualizar_parametrosusando_otimizador(self, otimizador) -> None:
        # Hack para usar o otimizador 1D em pesos 2D
        shape_pesos = self.pesos.shape
        pesos_flat = self.pesos.flatten()
        grad_pesos_flat = self.grad_pesos.flatten()
        
        novos_pesos_flat = otimizador.atualizar(pesos_flat, grad_pesos_flat)
        self.pesos = novos_pesos_flat.reshape(shape_pesos)
        
        # Precisaríamos de outro otimizador para o bias ou concatenar
        # Simplificação: SGD simples para bias
        self.bias -= otimizador.lr * self.grad_bias


class CamadaQuantica(Camada):
    """
    Camada Quântica (Quantum Layer).
    Integra o circuito Cirq na rede neural.
    """
    
    def __init__(
        self, 
        numero_qubits: int, 
        circuito_qnn: CircuitoQNN,
        shift: float = np.pi/2
    ):
        """
        Args:
            numero_qubits: Número de qubits (entrada e saída).
            circuito_qnn: Objeto CircuitoQNN configurado.
            shift: Shift para regra parameter-shift.
        """
        super().__init__(numero_qubits, numero_qubits) # Supondo dimensão igual a qubits
        self.circuito_qnn = circuito_qnn
        self.simulador = cirq.Simulator()
        self.shift = shift
        
        # Inicializar parâmetros (pesos do circuito variacional)
        self.n_params = circuito_qnn.numero_pesos()
        # Inicialização aleatória uniforme em [0, 2pi]
        self.parametros = np.random.uniform(0, 2*np.pi, self.n_params)
        self.gradientes = np.zeros(self.n_params)
        
        # Cache
        self.entrada = None
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Executa o circuito quântico para um lote de dados.
        Retorna as expectativas <Z>.
        """
        self.entrada = x
        n_amostras = x.shape[0]
        saidas = []
        
        for i in range(n_amostras):
            # Resolver parâmetros (dados + pesos)
            resolver = self.circuito_qnn.criar_resolver(x[i], self.parametros)
            
            # Simular
            resultado = self.simulador.simulate(
                self.circuito_qnn.obter_circuito(),
                param_resolver=resolver
            )
            
            # Calcular expectativas (simplificado: Z em cada qubit ou paridade)
            # Aqui vamos retornar expectation value para cada qubit para manter dimensão
            # Isso requer lógica customizada de medição que não está no simulate direto,
            # mas podemos calcular a partir do vetor de estado final.
            
            valores_z = self._calcular_expectativas_z(resultado)
            saidas.append(valores_z)
            
        return np.array(saidas)
    
    def _calcular_expectativas_z(self, resultado_simulacao) -> np.ndarray:
        """Calcula <Z> para cada qubit a partir do estado."""
        # Se for DensityMatrixSimulator, seria density_matrix_of()
        # Para simulador padrão (wavefunction):
        if hasattr(resultado_simulacao, 'final_state_vector'):
            estado = resultado_simulacao.final_state_vector
            n_qubits = self.entrada_dim
            expectativas = []
            
            # Matriz Z
            Z = np.array([[1, 0], [0, -1]], dtype=complex)
            
            for i in range(n_qubits):
                # Calcular <psi|Z_i|psi>
                # Maneira eficiente requer operações matriciais esparsas ou truques
                # Abordagem ingênua para poucos qubits:
                
                # Construir operador Z_i expandido
                # I x I x Z x I ...
                # Muito custoso para > 10 qubits
                
                # Usar método auxiliar do Cirq se disponível ou calcular probabilidades
                # Probabilidade de |0> no qubit i
                # P(0)_i = soma |c_j|^2 para estados onde qubit i é 0
                
                prob_0 = 0.0
                n_estados = len(estado)
                for idx in range(n_estados):
                    # Verificar se o bit i é 0
                    # Convenção big-endian ou little-endian do Cirq?
                    # Cirq usa big-endian para representação binária do índice
                    if not ((idx >> (n_qubits - 1 - i)) & 1):
                        prob_0 += np.abs(estado[idx])**2
                
                # <Z> = P(0) - P(1) = P(0) - (1 - P(0)) = 2*P(0) - 1
                expectativa = 2 * prob_0 - 1
                expectativas.append(expectativa)
                
            return np.array(expectativas)
            
        return np.zeros(self.entrada_dim)
    
    def backward(self, grad_saida: np.ndarray, taxa_aprendizado: float = 0.0) -> np.ndarray:
        """
        Calcula gradientes dos parâmetros quânticos usando Parameter Shift Rule.
        O gradiente da entrada (grad_entrada) é ignorado aqui por simplicidade
        (seria necessário para QNN no meio de uma rede profunda).
        """
        # Calcular gradiente dos parâmetros
        n_amostras = self.entrada.shape[0]
        self.gradientes = np.zeros(self.n_params)
        
        # Para cada parâmetro
        for p in range(self.n_params):
            grad_p_acumulado = 0.0
            
            # Parameter Shift Rule
            # dE/dtheta = (E(theta + s) - E(theta - s)) / (2sin(s))
            # Se s = pi/2, denominador = 2
            
            # Shift positivo
            params_pos = self.parametros.copy()
            params_pos[p] += self.shift
            
            # Shift negativo
            params_neg = self.parametros.copy()
            params_neg[p] -= self.shift
            
            # Calcular expectativas para batch (simplificado para média do batch)
            # Para backprop exato, teríamos que fazer por amostra
            
            # OTIMIZAÇAO: Calcular gradiente apenas para amostras do batch
            for i in range(n_amostras):
                # Forward +
                res_pos = self.simulador.simulate(
                    self.circuito_qnn.obter_circuito(),
                    param_resolver=self.circuito_qnn.criar_resolver(self.entrada[i], params_pos)
                )
                exp_pos = self._calcular_expectativas_z(res_pos)
                
                # Forward -
                res_neg = self.simulador.simulate(
                    self.circuito_qnn.obter_circuito(),
                    param_resolver=self.circuito_qnn.criar_resolver(self.entrada[i], params_neg)
                )
                exp_neg = self._calcular_expectativas_z(res_neg)
                
                # Gradiente local dSaida/dParam
                grad_local = (exp_pos - exp_neg) / (2 * np.sin(self.shift))
                
                # Regra da cadeia: dLoss/dParam = dLoss/dSaida * dSaida/dParam
                # grad_saida[i] é dLoss/dSaida para a amostra i
                # Produto escalar se dSaida e grad_saida forem vetores
                grad_p_amostra = np.dot(grad_saida[i], grad_local)
                grad_p_acumulado += grad_p_amostra
            
            self.gradientes[p] = grad_p_acumulado / n_amostras
            
        # Não retornamos gradiente da entrada para camadas anteriores (não implementado)
        return np.zeros_like(self.entrada)
