# -*- coding: utf-8 -*-
"""
Módulo Quântico do QNN
Circuitos, portas, codificação, camadas e medição.
"""

from .circuito_quantico import ConstrutorCircuito, CircuitoQNN
from .portas_quanticas import (
    PortaRotacaoParametrica, PortaEntanglement,
    PortaXX, PortaYY, PortaZZ, PortaSWAP,
    criar_porta_rotacao_geral, criar_porta_xx, criar_porta_yy, criar_porta_zz,
    criar_bloco_variacional
)
from .codificacao_dados import (
    CodificadorBase, CodificadorAngular, CodificadorAmplitude, 
    CodificadorIQP, CodificadorDenso,
    criar_codificador, normalizar_para_codificacao
)
from .camada_variacional import (
    CamadaBase, CamadaFortementeEmaranhada, CamadaBasicaEmaranhada, 
    CamadaTwoLocal, criar_camada
)
from .medicao import (
    medir_todos, calcular_valor_esperado, 
    interpretar_amostras, pos_processamento_media_z
)

__all__ = [
    'ConstrutorCircuito', 'CircuitoQNN',
    
    'PortaRotacaoParametrica', 'PortaEntanglement',
    'PortaXX', 'PortaYY', 'PortaZZ', 'PortaSWAP',
    'criar_porta_rotacao_geral', 'criar_porta_xx', 'criar_porta_yy', 'criar_porta_zz',
    'criar_bloco_variacional',
    
    'CodificadorBase', 'CodificadorAngular', 'CodificadorAmplitude', 
    'CodificadorIQP', 'CodificadorDenso',
    'criar_codificador', 'normalizar_para_codificacao',
    
    'CamadaBase', 'CamadaFortementeEmaranhada', 'CamadaBasicaEmaranhada', 
    'CamadaTwoLocal', 'criar_camada',
    
    'medir_todos', 'calcular_valor_esperado', 
    'interpretar_amostras', 'pos_processamento_media_z'
]
