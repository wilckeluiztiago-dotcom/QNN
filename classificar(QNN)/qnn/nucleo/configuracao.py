# -*- coding: utf-8 -*-
"""
Configuração Global do Sistema QNN
Configurações centralizadas para o classificador quântico.
"""

from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np


@dataclass
class ConfiguracaoQuantica:
    """Configurações do circuito quântico."""
    numero_qubits: int = 4
    numero_camadas: int = 3
    tipo_codificacao: str = "amplitude"  # amplitude, angular, iqp
    tipo_entanglement: str = "circular"  # linear, circular, total
    repeticoes_medicao: int = 1000
    
    
@dataclass
class ConfiguracaoTreinamento:
    """Configurações do processo de treinamento."""
    taxa_aprendizado: float = 0.01
    epocas: int = 100
    tamanho_lote: int = 32
    otimizador: str = "adam"  # adam, sgd, spsa
    paciencia: int = 10
    fator_reducao_lr: float = 0.5
    
    
@dataclass
class ConfiguracaoModelo:
    """Configurações do modelo QNN."""
    funcao_perda: str = "cross_entropy"  # cross_entropy, mse, hinge
    metricas: List[str] = field(default_factory=lambda: ["acuracia", "f1"])
    regularizacao_l2: float = 0.0001
    dropout_quantico: float = 0.0
    

@dataclass
class ConfiguracaoVisualizacao:
    """Configurações de visualização."""
    mostrar_circuito: bool = True
    salvar_graficos: bool = True
    diretorio_saida: str = "./resultados"
    formato_imagem: str = "png"
    dpi: int = 150
    

@dataclass
class ConfiguracaoGlobal:
    """Configuração global do sistema."""
    semente_aleatoria: int = 42
    dispositivo: str = "simulador"  # simulador, hardware
    modo_debug: bool = False
    nivel_log: str = "INFO"
    
    # Sub-configurações
    quantica: ConfiguracaoQuantica = field(default_factory=ConfiguracaoQuantica)
    treinamento: ConfiguracaoTreinamento = field(default_factory=ConfiguracaoTreinamento)
    modelo: ConfiguracaoModelo = field(default_factory=ConfiguracaoModelo)
    visualizacao: ConfiguracaoVisualizacao = field(default_factory=ConfiguracaoVisualizacao)
    
    def __post_init__(self):
        """Inicializa a semente aleatória."""
        np.random.seed(self.semente_aleatoria)
        
    def atualizar(self, **kwargs) -> None:
        """Atualiza configurações dinamicamente."""
        for chave, valor in kwargs.items():
            if hasattr(self, chave):
                setattr(self, chave, valor)
            elif hasattr(self.quantica, chave):
                setattr(self.quantica, chave, valor)
            elif hasattr(self.treinamento, chave):
                setattr(self.treinamento, chave, valor)
            elif hasattr(self.modelo, chave):
                setattr(self.modelo, chave, valor)
            elif hasattr(self.visualizacao, chave):
                setattr(self.visualizacao, chave, valor)


# Instância global de configuração
configuracao_padrao = ConfiguracaoGlobal()


def obter_configuracao() -> ConfiguracaoGlobal:
    """Retorna a configuração global."""
    return configuracao_padrao


def definir_semente(semente: int) -> None:
    """Define a semente aleatória global."""
    configuracao_padrao.semente_aleatoria = semente
    np.random.seed(semente)
