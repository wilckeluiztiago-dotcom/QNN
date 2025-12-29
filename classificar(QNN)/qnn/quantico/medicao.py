# -*- coding: utf-8 -*-
"""
Medição Quântica
Processamento de medições e cálculo de valores esperados.
"""

import cirq
import numpy as np
from typing import List, Dict, Union, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nucleo.configuracao import obter_configuracao


def medir_todos(circuito: cirq.Circuit, qubits: List[cirq.Qid], chave: str = 'm') -> None:
    """Adiciona medição em todos os qubits."""
    circuito.append(cirq.measure(*qubits, key=chave))


def calcular_valor_esperado(
    resultados: Dict[str, np.ndarray],
    chave: str = 'm',
    mapa_paridade: bool = True
) -> np.ndarray:
    """
    Calcula valor esperado Z a partir de medições de bitstrings.
    
    Mapeia 0 -> 1 e 1 -> -1.
    
    Args:
        resultados: Dicionário de resultados do Cirq.
        chave: Chave da medição.
        mapa_paridade: Se True, calcula a paridade de todos os qubits (Z_all).
                       Se False, calcula a média de Z de cada qubit individualmente.
                       
    Returns:
        Valor esperado (escalar ou array).
    """
    medicoes = resultados[chave] # shape (repeticoes, n_qubits)
    
    # Converter 0/1 para 1/-1
    valores_z = 1 - 2 * medicoes
    
    if mapa_paridade:
        # Produto de todos os Zs (Z \otimes Z \otimes ...)
        paridade = np.prod(valores_z, axis=1)
        return np.mean(paridade)
    else:
        # Média de cada Z_i
        return np.mean(valores_z, axis=0)


def interpretar_amostras(
    resultados: Dict[str, np.ndarray],
    chave: str = 'm'
) -> np.ndarray:
    """
    Interpreta amostras para classificação probabilística.
    
    Conta frequências de cada bitstring.
    """
    medicoes = resultados[chave]
    # Implementação básica de probabilidade
    # Retorna a média das medições como probabilidade bruta de ser 1
    return np.mean(medicoes, axis=0)


def pos_processamento_media_z(
    resultado_simulacao: cirq.Result,
    chave: str = 'm'
) -> float:
    """
    Calcula o valor esperado <Z> no primeiro qubit ou média de todos,
    usado frequentemente como saída do classificador.
    """
    if chave not in resultado_simulacao.measurements:
        return 0.0
        
    medicoes = resultado_simulacao.measurements[chave]
    # Vamos assumir paridade total como saída padrão para classificadores binários simples
    valores = 1 - 2 * medicoes
    prod_z = np.prod(valores, axis=1)
    return float(np.mean(prod_z))


def obter_distribuicao_probabilidade(
    resultado_simulacao: cirq.Result,
    chave: str = 'm'
) -> np.ndarray:
    """Retorna distribuição de probabilidades dos estados base."""
    # Nota: Isso requer histograma das bitstrings.
    # Simplesmente retornando contagem histogramica das bitstrings observadas
    return resultado_simulacao.histogram(key=chave)

