# -*- coding: utf-8 -*-
"""
Portas Quânticas Customizadas
Definição de portas quânticas especializadas para QNN.
"""

import cirq
import numpy as np
import sympy
from typing import List, Tuple, Union, Optional


class PortaRotacaoParametrica(cirq.Gate):
    """
    Porta de rotação parametrizada customizada.
    
    Aplica uma rotação geral U3(theta, phi, lambda).
    """
    
    def __init__(self, theta: float, phi: float, lambda_: float):
        """
        Inicializa a porta de rotação.
        
        Args:
            theta: Ângulo de rotação theta.
            phi: Ângulo de rotação phi.
            lambda_: Ângulo de rotação lambda.
        """
        super().__init__()
        self.theta = theta
        self.phi = phi
        self.lambda_ = lambda_
    
    def _num_qubits_(self) -> int:
        return 1
    
    def _unitary_(self) -> np.ndarray:
        """Retorna a matriz unitária da porta."""
        c = np.cos(self.theta / 2)
        s = np.sin(self.theta / 2)
        
        return np.array([
            [c, -np.exp(1j * self.lambda_) * s],
            [np.exp(1j * self.phi) * s, np.exp(1j * (self.phi + self.lambda_)) * c]
        ], dtype=np.complex128)
    
    def _circuit_diagram_info_(self, args) -> str:
        return f"U3({self.theta:.2f},{self.phi:.2f},{self.lambda_:.2f})"


class PortaEntanglement(cirq.Gate):
    """
    Porta de entanglement customizada.
    
    Combina CNOT com rotações parametrizadas.
    """
    
    def __init__(self, angulo: float = np.pi / 2):
        """
        Inicializa a porta de entanglement.
        
        Args:
            angulo: Ângulo de rotação.
        """
        super().__init__()
        self.angulo = angulo
    
    def _num_qubits_(self) -> int:
        return 2
    
    def _unitary_(self) -> np.ndarray:
        """Retorna a matriz unitária da porta."""
        c = np.cos(self.angulo)
        s = np.sin(self.angulo)
        
        return np.array([
            [1, 0, 0, 0],
            [0, c, 0, 1j * s],
            [0, 0, 1, 0],
            [0, 1j * s, 0, c]
        ], dtype=np.complex128)
    
    def _circuit_diagram_info_(self, args) -> List[str]:
        return ["ENT", "ENT"]


class PortaXX(cirq.Gate):
    """
    Porta XX (Ising XX).
    
    exp(-i * theta * X ⊗ X)
    """
    
    def __init__(self, theta: float):
        super().__init__()
        self.theta = theta
    
    def _num_qubits_(self) -> int:
        return 2
    
    def _unitary_(self) -> np.ndarray:
        c = np.cos(self.theta)
        s = np.sin(self.theta)
        
        return np.array([
            [c, 0, 0, -1j * s],
            [0, c, -1j * s, 0],
            [0, -1j * s, c, 0],
            [-1j * s, 0, 0, c]
        ], dtype=np.complex128)
    
    def _circuit_diagram_info_(self, args) -> List[str]:
        return ["XX", "XX"]


class PortaYY(cirq.Gate):
    """
    Porta YY (Ising YY).
    
    exp(-i * theta * Y ⊗ Y)
    """
    
    def __init__(self, theta: float):
        super().__init__()
        self.theta = theta
    
    def _num_qubits_(self) -> int:
        return 2
    
    def _unitary_(self) -> np.ndarray:
        c = np.cos(self.theta)
        s = np.sin(self.theta)
        
        return np.array([
            [c, 0, 0, 1j * s],
            [0, c, -1j * s, 0],
            [0, -1j * s, c, 0],
            [1j * s, 0, 0, c]
        ], dtype=np.complex128)
    
    def _circuit_diagram_info_(self, args) -> List[str]:
        return ["YY", "YY"]


class PortaZZ(cirq.Gate):
    """
    Porta ZZ (Ising ZZ).
    
    exp(-i * theta * Z ⊗ Z)
    """
    
    def __init__(self, theta: float):
        super().__init__()
        self.theta = theta
    
    def _num_qubits_(self) -> int:
        return 2
    
    def _unitary_(self) -> np.ndarray:
        e_pos = np.exp(1j * self.theta)
        e_neg = np.exp(-1j * self.theta)
        
        return np.array([
            [e_neg, 0, 0, 0],
            [0, e_pos, 0, 0],
            [0, 0, e_pos, 0],
            [0, 0, 0, e_neg]
        ], dtype=np.complex128)
    
    def _circuit_diagram_info_(self, args) -> List[str]:
        return ["ZZ", "ZZ"]


class PortaSWAP(cirq.Gate):
    """
    Porta SWAP parcial (sqrt-SWAP ou fração).
    """
    
    def __init__(self, fracao: float = 0.5):
        super().__init__()
        self.fracao = fracao
    
    def _num_qubits_(self) -> int:
        return 2
    
    def _unitary_(self) -> np.ndarray:
        theta = np.pi * self.fracao
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        
        return np.array([
            [1, 0, 0, 0],
            [0, c, 1j * s, 0],
            [0, 1j * s, c, 0],
            [0, 0, 0, 1]
        ], dtype=np.complex128)
    
    def _circuit_diagram_info_(self, args) -> List[str]:
        return [f"SW^{self.fracao:.2f}", f"SW^{self.fracao:.2f}"]


# =============================================================================
# Fábricas de Portas
# =============================================================================

def criar_porta_rotacao_geral(theta: float, phi: float, lambda_: float) -> PortaRotacaoParametrica:
    """Cria uma porta de rotação geral U3."""
    return PortaRotacaoParametrica(theta, phi, lambda_)


def criar_porta_rx_parametrica(simbolo: sympy.Symbol) -> cirq.Gate:
    """Cria porta RX parametrizada."""
    return cirq.rx(simbolo)


def criar_porta_ry_parametrica(simbolo: sympy.Symbol) -> cirq.Gate:
    """Cria porta RY parametrizada."""
    return cirq.ry(simbolo)


def criar_porta_rz_parametrica(simbolo: sympy.Symbol) -> cirq.Gate:
    """Cria porta RZ parametrizada."""
    return cirq.rz(simbolo)


def criar_porta_xx(theta: float) -> PortaXX:
    """Cria porta XX (Ising)."""
    return PortaXX(theta)


def criar_porta_yy(theta: float) -> PortaYY:
    """Cria porta YY (Ising)."""
    return PortaYY(theta)


def criar_porta_zz(theta: float) -> PortaZZ:
    """Cria porta ZZ (Ising)."""
    return PortaZZ(theta)


def criar_porta_swap_parcial(fracao: float = 0.5) -> PortaSWAP:
    """Cria porta SWAP parcial."""
    return PortaSWAP(fracao)


# =============================================================================
# Funções Utilitárias
# =============================================================================

def aplicar_camada_rotacao_geral(
    circuito: cirq.Circuit,
    qubits: List[cirq.Qid],
    angulos: List[Tuple[float, float, float]]
) -> None:
    """
    Aplica camada de rotações gerais U3.
    
    Args:
        circuito: Circuito a modificar.
        qubits: Lista de qubits.
        angulos: Lista de tuplas (theta, phi, lambda) para cada qubit.
    """
    for qubit, (theta, phi, lambda_) in zip(qubits, angulos):
        porta = criar_porta_rotacao_geral(theta, phi, lambda_)
        circuito.append(porta.on(qubit))


def aplicar_camada_ising(
    circuito: cirq.Circuit,
    qubits: List[cirq.Qid],
    tipo: str = "zz",
    angulo: float = np.pi / 4
) -> None:
    """
    Aplica camada de portas Ising.
    
    Args:
        circuito: Circuito a modificar.
        qubits: Lista de qubits.
        tipo: Tipo de porta ("xx", "yy", "zz").
        angulo: Ângulo de rotação.
    """
    fabricas = {
        "xx": criar_porta_xx,
        "yy": criar_porta_yy,
        "zz": criar_porta_zz
    }
    
    if tipo not in fabricas:
        raise ValueError(f"Tipo de porta Ising desconhecido: {tipo}")
    
    fabrica = fabricas[tipo]
    
    for i in range(len(qubits) - 1):
        porta = fabrica(angulo)
        circuito.append(porta.on(qubits[i], qubits[i + 1]))


def criar_bloco_variacional(
    qubits: List[cirq.Qid],
    simbolos: List[sympy.Symbol],
    tipo_entanglement: str = "linear"
) -> cirq.Circuit:
    """
    Cria um bloco variacional completo.
    
    Args:
        qubits: Lista de qubits.
        simbolos: Lista de símbolos para rotações.
        tipo_entanglement: Tipo de entanglement.
        
    Returns:
        Circuito do bloco variacional.
    """
    circuito = cirq.Circuit()
    n_qubits = len(qubits)
    
    # Rotações RY e RZ para cada qubit
    idx_simbolo = 0
    for i, qubit in enumerate(qubits):
        if idx_simbolo < len(simbolos):
            circuito.append(cirq.ry(simbolos[idx_simbolo]).on(qubit))
            idx_simbolo += 1
        if idx_simbolo < len(simbolos):
            circuito.append(cirq.rz(simbolos[idx_simbolo]).on(qubit))
            idx_simbolo += 1
    
    # Entanglement
    if tipo_entanglement == "linear":
        for i in range(n_qubits - 1):
            circuito.append(cirq.CNOT(qubits[i], qubits[i + 1]))
    elif tipo_entanglement == "circular":
        for i in range(n_qubits - 1):
            circuito.append(cirq.CNOT(qubits[i], qubits[i + 1]))
        if n_qubits > 2:
            circuito.append(cirq.CNOT(qubits[-1], qubits[0]))
    elif tipo_entanglement == "total":
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                circuito.append(cirq.CZ(qubits[i], qubits[j]))
    
    return circuito
