# -*- coding: utf-8 -*-
"""
Módulo Modelo do QNN
Camadas, otimizadores e modelo principal.
"""

from .modelo_qnn import ClassificadorQNN
from .camadas import Camada, CamadaDensa, CamadaQuantica
from .otimizador import OtimizadorBase, SGD, Adam, SPSA, criar_otimizador
from .funcoes_perda import obter_funcao_perda, cross_entropy, mse, hinge_loss
from .funcoes_ativacao import obter_funcao_ativacao, sigmoid, relu, tanh, softmax

__all__ = [
    'ClassificadorQNN',
    'Camada', 'CamadaDensa', 'CamadaQuantica',
    'OtimizadorBase', 'SGD', 'Adam', 'SPSA', 'criar_otimizador',
    'obter_funcao_perda', 'cross_entropy', 'mse', 'hinge_loss',
    'obter_funcao_ativacao', 'sigmoid', 'relu', 'tanh', 'softmax'
]
