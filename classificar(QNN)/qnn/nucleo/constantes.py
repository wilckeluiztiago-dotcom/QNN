# -*- coding: utf-8 -*-
"""
Constantes do Sistema QNN
Valores constantes usados em todo o sistema.
"""

import numpy as np

# =============================================================================
# Constantes Matemáticas
# =============================================================================

PI = np.pi
PI_MEIO = np.pi / 2
PI_QUARTO = np.pi / 4
DOIS_PI = 2 * np.pi
RAIZ_DOIS = np.sqrt(2)
RAIZ_DOIS_INV = 1 / np.sqrt(2)

# Número de Euler
EULER = np.e

# Tolerância numérica
TOLERANCIA = 1e-10
TOLERANCIA_GRADIENTE = 1e-7

# =============================================================================
# Constantes Quânticas
# =============================================================================

# Estados base computacionais
ESTADO_ZERO = np.array([1, 0], dtype=np.complex128)
ESTADO_UM = np.array([0, 1], dtype=np.complex128)

# Estados de superposição
ESTADO_MAIS = np.array([1, 1], dtype=np.complex128) / RAIZ_DOIS
ESTADO_MENOS = np.array([1, -1], dtype=np.complex128) / RAIZ_DOIS

# Estados de fase
ESTADO_I_MAIS = np.array([1, 1j], dtype=np.complex128) / RAIZ_DOIS
ESTADO_I_MENOS = np.array([1, -1j], dtype=np.complex128) / RAIZ_DOIS

# Matrizes de Pauli
PAULI_I = np.array([[1, 0], [0, 1]], dtype=np.complex128)
PAULI_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

# Portas comuns
PORTA_HADAMARD = np.array([[1, 1], [1, -1]], dtype=np.complex128) / RAIZ_DOIS
PORTA_S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
PORTA_T = np.array([[1, 0], [0, np.exp(1j * PI_QUARTO)]], dtype=np.complex128)
PORTA_CNOT = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0]
], dtype=np.complex128)

# =============================================================================
# Constantes de Treinamento
# =============================================================================

# Limites de parâmetros
PARAMETRO_MIN = -2 * PI
PARAMETRO_MAX = 2 * PI

# Taxas de aprendizado
TAXA_APRENDIZADO_MIN = 1e-6
TAXA_APRENDIZADO_MAX = 1.0
TAXA_APRENDIZADO_PADRAO = 0.01

# Configurações de lote
TAMANHO_LOTE_MIN = 1
TAMANHO_LOTE_MAX = 1024
TAMANHO_LOTE_PADRAO = 32

# Épocas
EPOCAS_MIN = 1
EPOCAS_MAX = 10000
EPOCAS_PADRAO = 100

# =============================================================================
# Constantes do Sistema
# =============================================================================

# Versão do sistema
VERSAO = "1.0.0"
NOME_SISTEMA = "QNN-Classificador"

# Níveis de log
NIVEL_DEBUG = 10
NIVEL_INFO = 20
NIVEL_AVISO = 30
NIVEL_ERRO = 40
NIVEL_CRITICO = 50

# Tipos de codificação suportados
TIPOS_CODIFICACAO = ["amplitude", "angular", "iqp", "zz"]

# Tipos de entanglement suportados
TIPOS_ENTANGLEMENT = ["linear", "circular", "total", "mapa_customizado"]

# Otimizadores suportados
OTIMIZADORES = ["adam", "sgd", "rmsprop", "spsa", "cobyla"]

# Funções de perda suportadas
FUNCOES_PERDA = ["cross_entropy", "mse", "hinge", "huber"]

# Métricas suportadas
METRICAS = ["acuracia", "precisao", "recall", "f1", "auc", "perda"]
