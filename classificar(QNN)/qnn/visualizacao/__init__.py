# -*- coding: utf-8 -*-
"""
Módulo Visualização do QNN
Gráficos e relatórios.
"""

from .visualizador_circuito import desenhar_circuito, gerar_diagrama_svg
from .graficos import plotar_historico_treinamento, plotar_fronteira_decisao
from .relatorio import gerar_relatorio_txt

__all__ = [
    'desenhar_circuito', 'gerar_diagrama_svg',
    'plotar_historico_treinamento', 'plotar_fronteira_decisao',
    'gerar_relatorio_txt'
]
