# -*- coding: utf-8 -*-
"""
Circuito Quântico
Construção e manipulação de circuitos usando Cirq.
"""

import cirq
import sympy
import numpy as np
from typing import List, Dict, Optional, Tuple, Union

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nucleo.excecoes import ErroCircuito, ErroNumeroQubits, ErroCamadaInvalida
from nucleo.configuracao import obter_configuracao
from nucleo.constantes import PI


class ConstrutorCircuito:
    """
    Construtor de circuitos quânticos usando Cirq.
    
    Permite construção modular de circuitos variacionais
    para redes neurais quânticas.
    """
    
    def __init__(self, numero_qubits: int):
        """
        Inicializa o construtor de circuitos.
        
        Args:
            numero_qubits: Número de qubits no circuito.
        """
        if numero_qubits < 1 or numero_qubits > 30:
            raise ErroNumeroQubits(numero_qubits)
        
        self.numero_qubits = numero_qubits
        self.qubits = cirq.LineQubit.range(numero_qubits)
        self.circuito = cirq.Circuit()
        self.parametros: Dict[str, sympy.Symbol] = {}
        self.contador_parametros = 0
        
    def _criar_parametro(self, prefixo: str = "theta") -> sympy.Symbol:
        """Cria um novo parâmetro simbólico."""
        nome = f"{prefixo}_{self.contador_parametros}"
        self.contador_parametros += 1
        parametro = sympy.Symbol(nome)
        self.parametros[nome] = parametro
        return parametro
    
    def adicionar_hadamard_todos(self) -> 'ConstrutorCircuito':
        """Adiciona porta Hadamard em todos os qubits."""
        self.circuito.append([cirq.H(q) for q in self.qubits])
        return self
    
    def adicionar_hadamard(self, indices: List[int]) -> 'ConstrutorCircuito':
        """Adiciona porta Hadamard em qubits específicos."""
        for i in indices:
            if 0 <= i < self.numero_qubits:
                self.circuito.append(cirq.H(self.qubits[i]))
        return self
    
    def adicionar_rotacao_x(
        self, 
        indice: int, 
        angulo: Union[float, sympy.Symbol] = None,
        parametrico: bool = True
    ) -> 'ConstrutorCircuito':
        """Adiciona rotação RX."""
        if angulo is None and parametrico:
            angulo = self._criar_parametro("rx")
        elif angulo is None:
            angulo = 0.0
            
        self.circuito.append(cirq.rx(angulo)(self.qubits[indice]))
        return self
    
    def adicionar_rotacao_y(
        self, 
        indice: int, 
        angulo: Union[float, sympy.Symbol] = None,
        parametrico: bool = True
    ) -> 'ConstrutorCircuito':
        """Adiciona rotação RY."""
        if angulo is None and parametrico:
            angulo = self._criar_parametro("ry")
        elif angulo is None:
            angulo = 0.0
            
        self.circuito.append(cirq.ry(angulo)(self.qubits[indice]))
        return self
    
    def adicionar_rotacao_z(
        self, 
        indice: int, 
        angulo: Union[float, sympy.Symbol] = None,
        parametrico: bool = True
    ) -> 'ConstrutorCircuito':
        """Adiciona rotação RZ."""
        if angulo is None and parametrico:
            angulo = self._criar_parametro("rz")
        elif angulo is None:
            angulo = 0.0
            
        self.circuito.append(cirq.rz(angulo)(self.qubits[indice]))
        return self
    
    def adicionar_rotacoes_completas(
        self, 
        indice: int,
        parametrico: bool = True
    ) -> 'ConstrutorCircuito':
        """Adiciona RX, RY, RZ em um qubit (rotação completa)."""
        self.adicionar_rotacao_x(indice, parametrico=parametrico)
        self.adicionar_rotacao_y(indice, parametrico=parametrico)
        self.adicionar_rotacao_z(indice, parametrico=parametrico)
        return self
    
    def adicionar_cnot(self, controle: int, alvo: int) -> 'ConstrutorCircuito':
        """Adiciona porta CNOT."""
        self.circuito.append(
            cirq.CNOT(self.qubits[controle], self.qubits[alvo])
        )
        return self
    
    def adicionar_cz(self, controle: int, alvo: int) -> 'ConstrutorCircuito':
        """Adiciona porta CZ."""
        self.circuito.append(
            cirq.CZ(self.qubits[controle], self.qubits[alvo])
        )
        return self
    
    def adicionar_entanglement_linear(self) -> 'ConstrutorCircuito':
        """Adiciona entanglement linear (cadeia de CNOTs)."""
        for i in range(self.numero_qubits - 1):
            self.adicionar_cnot(i, i + 1)
        return self
    
    def adicionar_entanglement_circular(self) -> 'ConstrutorCircuito':
        """Adiciona entanglement circular."""
        for i in range(self.numero_qubits - 1):
            self.adicionar_cnot(i, i + 1)
        if self.numero_qubits > 2:
            self.adicionar_cnot(self.numero_qubits - 1, 0)
        return self
    
    def adicionar_entanglement_total(self) -> 'ConstrutorCircuito':
        """Adiciona entanglement total (todos conectados)."""
        for i in range(self.numero_qubits):
            for j in range(i + 1, self.numero_qubits):
                self.adicionar_cz(i, j)
        return self
    
    def adicionar_camada_rotacao(self, parametrico: bool = True) -> 'ConstrutorCircuito':
        """Adiciona camada de rotações em todos os qubits."""
        for i in range(self.numero_qubits):
            self.adicionar_rotacoes_completas(i, parametrico=parametrico)
        return self
    
    def adicionar_camada_variacional(
        self, 
        tipo_entanglement: str = "circular"
    ) -> 'ConstrutorCircuito':
        """
        Adiciona uma camada variacional completa.
        
        Args:
            tipo_entanglement: Tipo de entanglement (linear, circular, total).
        """
        # Rotações
        self.adicionar_camada_rotacao()
        
        # Entanglement
        if tipo_entanglement == "linear":
            self.adicionar_entanglement_linear()
        elif tipo_entanglement == "circular":
            self.adicionar_entanglement_circular()
        elif tipo_entanglement == "total":
            self.adicionar_entanglement_total()
        else:
            raise ErroCamadaInvalida(tipo_entanglement, "Tipo de entanglement desconhecido")
        
        return self
    
    def adicionar_medicao(self, indices: List[int] = None) -> 'ConstrutorCircuito':
        """Adiciona medição nos qubits especificados."""
        if indices is None:
            indices = list(range(self.numero_qubits))
        
        qubits_medir = [self.qubits[i] for i in indices]
        self.circuito.append(cirq.measure(*qubits_medir, key='resultado'))
        return self
    
    def obter_circuito(self) -> cirq.Circuit:
        """Retorna o circuito construído."""
        return self.circuito
    
    def obter_qubits(self) -> List[cirq.LineQubit]:
        """Retorna os qubits."""
        return self.qubits
    
    def obter_parametros(self) -> Dict[str, sympy.Symbol]:
        """Retorna os parâmetros simbólicos."""
        return self.parametros
    
    def obter_nomes_parametros(self) -> List[str]:
        """Retorna lista de nomes dos parâmetros."""
        return list(self.parametros.keys())
    
    def numero_parametros(self) -> int:
        """Retorna o número total de parâmetros."""
        return len(self.parametros)
    
    def resolver(self, valores: Dict[str, float]) -> cirq.Circuit:
        """
        Resolve o circuito com valores numéricos.
        
        Args:
            valores: Dicionário de parâmetro -> valor.
            
        Returns:
            Circuito resolvido.
        """
        resolver = cirq.ParamResolver(valores)
        return cirq.resolve_parameters(self.circuito, resolver)
    
    def copiar(self) -> 'ConstrutorCircuito':
        """Cria uma cópia do construtor."""
        novo = ConstrutorCircuito(self.numero_qubits)
        novo.circuito = self.circuito.copy()
        novo.parametros = self.parametros.copy()
        novo.contador_parametros = self.contador_parametros
        return novo
    
    def __str__(self) -> str:
        """Representação em string do circuito."""
        return str(self.circuito)
    
    def __repr__(self) -> str:
        return f"ConstrutorCircuito(qubits={self.numero_qubits}, params={self.numero_parametros()})"


class CircuitoQNN:
    """
    Circuito completo para QNN.
    
    Combina codificação de dados, camadas variacionais e medição.
    """
    
    def __init__(
        self,
        numero_qubits: int,
        numero_camadas: int = 3,
        tipo_entanglement: str = "circular"
    ):
        """
        Inicializa o circuito QNN.
        
        Args:
            numero_qubits: Número de qubits.
            numero_camadas: Número de camadas variacionais.
            tipo_entanglement: Tipo de entanglement.
        """
        self.numero_qubits = numero_qubits
        self.numero_camadas = numero_camadas
        self.tipo_entanglement = tipo_entanglement
        
        self.construtor = ConstrutorCircuito(numero_qubits)
        self.simbolos_dados: List[sympy.Symbol] = []
        self.simbolos_pesos: List[sympy.Symbol] = []
        
        self._construir_circuito()
    
    def _construir_circuito(self) -> None:
        """Constrói o circuito completo."""
        # Criar símbolos para dados de entrada
        for i in range(self.numero_qubits):
            simbolo = sympy.Symbol(f"x_{i}")
            self.simbolos_dados.append(simbolo)
            self.construtor.circuito.append(
                cirq.ry(simbolo)(self.construtor.qubits[i])
            )
        
        # Adicionar camadas variacionais
        for _ in range(self.numero_camadas):
            self.construtor.adicionar_camada_variacional(self.tipo_entanglement)
        
        # Guardar símbolos de pesos
        self.simbolos_pesos = list(self.construtor.parametros.values())
    
    def obter_circuito(self) -> cirq.Circuit:
        """Retorna o circuito."""
        return self.construtor.circuito
    
    def obter_qubits(self) -> List[cirq.LineQubit]:
        """Retorna os qubits."""
        return self.construtor.qubits
    
    def obter_simbolos_dados(self) -> List[sympy.Symbol]:
        """Retorna símbolos para dados de entrada."""
        return self.simbolos_dados
    
    def obter_simbolos_pesos(self) -> List[sympy.Symbol]:
        """Retorna símbolos para pesos treináveis."""
        return self.simbolos_pesos
    
    def numero_pesos(self) -> int:
        """Retorna número de pesos treináveis."""
        return len(self.simbolos_pesos)
    
    def criar_resolver(
        self, 
        dados: np.ndarray, 
        pesos: np.ndarray
    ) -> cirq.ParamResolver:
        """
        Cria resolver com dados e pesos.
        
        Args:
            dados: Array de dados de entrada.
            pesos: Array de pesos do modelo.
            
        Returns:
            ParamResolver configurado.
        """
        valores = {}
        
        # Adicionar dados
        for i, simbolo in enumerate(self.simbolos_dados):
            if i < len(dados):
                valores[str(simbolo)] = float(dados[i])
            else:
                valores[str(simbolo)] = 0.0
        
        # Adicionar pesos
        for i, simbolo in enumerate(self.simbolos_pesos):
            if i < len(pesos):
                valores[str(simbolo)] = float(pesos[i])
            else:
                valores[str(simbolo)] = 0.0
        
        return cirq.ParamResolver(valores)
    
    def __str__(self) -> str:
        return str(self.construtor.circuito)
