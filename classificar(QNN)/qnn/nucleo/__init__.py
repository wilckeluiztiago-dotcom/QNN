# -*- coding: utf-8 -*-
"""
Módulo Núcleo do QNN
Configurações, constantes, exceções e utilitários.
"""

from .configuracao import (
    ConfiguracaoGlobal,
    ConfiguracaoQuantica,
    ConfiguracaoTreinamento,
    ConfiguracaoModelo,
    ConfiguracaoVisualizacao,
    configuracao_padrao,
    obter_configuracao,
    definir_semente
)

from .constantes import (
    PI, PI_MEIO, PI_QUARTO, DOIS_PI,
    RAIZ_DOIS, RAIZ_DOIS_INV,
    TOLERANCIA, TOLERANCIA_GRADIENTE,
    ESTADO_ZERO, ESTADO_UM,
    ESTADO_MAIS, ESTADO_MENOS,
    PAULI_I, PAULI_X, PAULI_Y, PAULI_Z,
    PORTA_HADAMARD, PORTA_S, PORTA_T, PORTA_CNOT,
    TIPOS_CODIFICACAO, TIPOS_ENTANGLEMENT,
    OTIMIZADORES, FUNCOES_PERDA, METRICAS,
    VERSAO, NOME_SISTEMA
)

from .excecoes import (
    ErroQNN,
    ErroConfiguracao, ErroParametroInvalido, ErroTipoInvalido,
    ErroCircuito, ErroNumeroQubits, ErroCamadaInvalida, ErroPortaQuantica,
    ErroDados, ErroDimensaoDados, ErroCodificacao, ErroNormalizacao,
    ErroTreinamento, ErroConvergencia, ErroGradiente, ErroOtimizador,
    ErroModelo, ErroModeloNaoTreinado, ErroCarregamentoModelo, ErroSalvamentoModelo,
    ErroVisualizacao, ErroGrafico
)

from .utilitarios import (
    configurar_logger,
    cronometrar, validar_array,
    normalizar_minmax, normalizar_zscore, normalizar_l2, normalizar_para_angulo,
    validar_dimensao, validar_tipo, validar_intervalo,
    produto_tensorial, fidelidade, entropia_von_neumann,
    softmax, sigmoid, relu,
    dividir_dados, one_hot_encoding, criar_lotes
)


__all__ = [
    # Configuração
    'ConfiguracaoGlobal', 'ConfiguracaoQuantica', 'ConfiguracaoTreinamento',
    'ConfiguracaoModelo', 'ConfiguracaoVisualizacao',
    'configuracao_padrao', 'obter_configuracao', 'definir_semente',
    
    # Constantes
    'PI', 'PI_MEIO', 'PI_QUARTO', 'DOIS_PI',
    'RAIZ_DOIS', 'RAIZ_DOIS_INV',
    'TOLERANCIA', 'TOLERANCIA_GRADIENTE',
    'ESTADO_ZERO', 'ESTADO_UM', 'ESTADO_MAIS', 'ESTADO_MENOS',
    'PAULI_I', 'PAULI_X', 'PAULI_Y', 'PAULI_Z',
    'PORTA_HADAMARD', 'PORTA_S', 'PORTA_T', 'PORTA_CNOT',
    'TIPOS_CODIFICACAO', 'TIPOS_ENTANGLEMENT',
    'OTIMIZADORES', 'FUNCOES_PERDA', 'METRICAS',
    'VERSAO', 'NOME_SISTEMA',
    
    # Exceções
    'ErroQNN',
    'ErroConfiguracao', 'ErroParametroInvalido', 'ErroTipoInvalido',
    'ErroCircuito', 'ErroNumeroQubits', 'ErroCamadaInvalida', 'ErroPortaQuantica',
    'ErroDados', 'ErroDimensaoDados', 'ErroCodificacao', 'ErroNormalizacao',
    'ErroTreinamento', 'ErroConvergencia', 'ErroGradiente', 'ErroOtimizador',
    'ErroModelo', 'ErroModeloNaoTreinado', 'ErroCarregamentoModelo', 'ErroSalvamentoModelo',
    'ErroVisualizacao', 'ErroGrafico',
    
    # Utilitários
    'configurar_logger',
    'cronometrar', 'validar_array',
    'normalizar_minmax', 'normalizar_zscore', 'normalizar_l2', 'normalizar_para_angulo',
    'validar_dimensao', 'validar_tipo', 'validar_intervalo',
    'produto_tensorial', 'fidelidade', 'entropia_von_neumann',
    'softmax', 'sigmoid', 'relu',
    'dividir_dados', 'one_hot_encoding', 'criar_lotes'
]
