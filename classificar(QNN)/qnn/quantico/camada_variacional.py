# -*- coding: utf-8 -*-
"""
Camada Variacional
Camadas parametrizadas para o circuito quântico variacional (VQC).
"""

import cirq
import sympy
from typing import List, Dict, Optional, Tuple, Union

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .circuito_quantico import ConstrutorCircuito
from nucleo.excecoes import ErroConfiguracao


class CamadaBase:
    """Classe base para camadas variacionais."""
    
    def __init__(self, numero_qubits: int):
        self.numero_qubits = numero_qubits
        self.parametros: List[sympy.Symbol] = []
        
    def construir(self, construtor: ConstrutorCircuito) -> None:
        """Constrói a camada no circuito."""
        raise NotImplementedError
    
    def numero_parametros(self) -> int:
        return len(self.parametros)


class CamadaFortementeEmaranhada(CamadaBase):
    """
    Camada Fortemente Emaranhada (Strongly Entangling Layer).
    
    Consiste em rotações em todos os qubits seguidas de CNOTs em cadeia.
    """
    
    def __init__(self, numero_qubits: int, profundidade: int = 1):
        super().__init__(numero_qubits)
        self.profundidade = profundidade
        
    def construir(self, construtor: ConstrutorCircuito) -> None:
        for _ in range(self.profundidade):
            # Rotações em cada qubit (3 parâmetros por qubit: U3 ou RX, RY, RZ)
            # Aqui usamos uma abordagem simplificada com RX, RY, RZ sequenciais
            for i in range(self.numero_qubits):
                construtor.adicionar_rotacao_z(i)
                construtor.adicionar_rotacao_y(i)
                construtor.adicionar_rotacao_x(i)
            
            # Entanglement Circular
            if self.numero_qubits > 1:
                construtor.adicionar_entanglement_circular()


class CamadaBasicaEmaranhada(CamadaBase):
    """
    Camada Básica com Rotações RY e CNOTs.
    
    Simples e eficiente para muitas tarefas.
    """
    
    def __init__(
        self, 
        numero_qubits: int, 
        rotacao: str = "ry", 
        entanglement: str = "cnot"
    ):
        super().__init__(numero_qubits)
        self.rotacao = rotacao.lower()
        self.entanglement = entanglement.lower()
        
    def construir(self, construtor: ConstrutorCircuito) -> None:
        # Camada de rotações
        for i in range(self.numero_qubits):
            if self.rotacao == "rx":
                construtor.adicionar_rotacao_x(i)
            elif self.rotacao == "rz":
                construtor.adicionar_rotacao_z(i)
            else: # Padrão RY
                construtor.adicionar_rotacao_y(i)
        
        # Camada de entanglement (apenas vizinhos vizinhos lineares para simplicidade desta camada 'básica')
        if self.numero_qubits > 1:
            if self.entanglement == "cz":
                for i in range(self.numero_qubits - 1):
                    construtor.adicionar_cz(i, i + 1)
            else: # Padrão CNOT
                for i in range(self.numero_qubits - 1):
                    construtor.adicionar_cnot(i, i + 1)


class CamadaTwoLocal(CamadaBase):
    """
    Camada TwoLocal (inspirada no Qiskit TwoLocal).
    
    Rotações locais seguidas de entanglement.
    """
    
    def __init__(
        self,
        numero_qubits: int,
        rotacoes: List[str] = ["ry", "rz"],
        entanglement: str = "circular",
        repeticoes: int = 1
    ):
        super().__init__(numero_qubits)
        self.rotacoes = rotacoes
        self.entanglement_tipo = entanglement
        self.repeticoes = repeticoes
        
    def construir(self, construtor: ConstrutorCircuito) -> None:
        for _ in range(self.repeticoes):
            # Rotações
            for i in range(self.numero_qubits):
                for rot in self.rotacoes:
                    if rot == "rx":
                        construtor.adicionar_rotacao_x(i)
                    elif rot == "ry":
                        construtor.adicionar_rotacao_y(i)
                    elif rot == "rz":
                        construtor.adicionar_rotacao_z(i)
            
            # Entanglement
            if self.entanglement_tipo == "circular":
                construtor.adicionar_entanglement_circular()
            elif self.entanglement_tipo == "linear":
                construtor.adicionar_entanglement_linear()
            elif self.entanglement_tipo == "total":
                construtor.adicionar_entanglement_total()
        
        # Rotação final (opcional em alguns papers, mas comum em TwoLocal)
        for i in range(self.numero_qubits):
             for rot in self.rotacoes:
                    if rot == "rx":
                        construtor.adicionar_rotacao_x(i)
                    elif rot == "ry":
                        construtor.adicionar_rotacao_y(i)
                    elif rot == "rz":
                        construtor.adicionar_rotacao_z(i)


def criar_camada(tipo: str, numero_qubits: int, **kwargs) -> CamadaBase:
    """
    Fábrica de camadas variacionais.
    
    Args:
        tipo: 'fortemente_emaranhada', 'basica', 'two_local'.
        numero_qubits: Número de qubits.
        **kwargs: Argumentos específicos da camada.
    """
    if tipo == "fortemente_emaranhada":
        return CamadaFortementeEmaranhada(numero_qubits, **kwargs)
    elif tipo == "basica":
        return CamadaBasicaEmaranhada(numero_qubits, **kwargs)
    elif tipo == "two_local":
        return CamadaTwoLocal(numero_qubits, **kwargs)
    else:
        raise ErroConfiguracao(f"Tipo de camada desconhecido: {tipo}")
