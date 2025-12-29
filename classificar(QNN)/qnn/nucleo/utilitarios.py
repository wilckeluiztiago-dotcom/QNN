# -*- coding: utf-8 -*-
"""
Utilitários do Sistema QNN
Funções auxiliares para processamento de dados e operações comuns.
"""

import numpy as np
import logging
from typing import Tuple, List, Optional, Union, Callable
from functools import wraps
import time

from .excecoes import (
    ErroDimensaoDados, 
    ErroNormalizacao, 
    ErroTipoInvalido,
    ErroParametroInvalido
)
from .constantes import PI, TOLERANCIA


# =============================================================================
# Configuração de Logging
# =============================================================================

def configurar_logger(nome: str, nivel: int = logging.INFO) -> logging.Logger:
    """
    Configura e retorna um logger.
    
    Args:
        nome: Nome do logger.
        nivel: Nível de logging.
        
    Returns:
        Logger configurado.
    """
    logger = logging.getLogger(nome)
    logger.setLevel(nivel)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(nivel)
        formato = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formato)
        logger.addHandler(handler)
    
    return logger


# Logger padrão do módulo
logger = configurar_logger("QNN")


# =============================================================================
# Decoradores
# =============================================================================

def cronometrar(funcao: Callable) -> Callable:
    """Decorador para medir tempo de execução."""
    @wraps(funcao)
    def wrapper(*args, **kwargs):
        inicio = time.time()
        resultado = funcao(*args, **kwargs)
        fim = time.time()
        logger.debug(f"{funcao.__name__} executou em {fim - inicio:.4f}s")
        return resultado
    return wrapper


def validar_array(funcao: Callable) -> Callable:
    """Decorador para validar arrays numpy."""
    @wraps(funcao)
    def wrapper(dados, *args, **kwargs):
        if not isinstance(dados, np.ndarray):
            dados = np.array(dados)
        if np.any(np.isnan(dados)):
            raise ErroNormalizacao("Dados contêm valores NaN")
        if np.any(np.isinf(dados)):
            raise ErroNormalizacao("Dados contêm valores infinitos")
        return funcao(dados, *args, **kwargs)
    return wrapper


# =============================================================================
# Funções de Normalização
# =============================================================================

@validar_array
def normalizar_minmax(dados: np.ndarray, minimo: float = 0.0, maximo: float = 1.0) -> Tuple[np.ndarray, dict]:
    """
    Normalização Min-Max.
    
    Args:
        dados: Array de dados.
        minimo: Valor mínimo desejado.
        maximo: Valor máximo desejado.
        
    Returns:
        Dados normalizados e parâmetros de normalização.
    """
    dados_min = np.min(dados, axis=0)
    dados_max = np.max(dados, axis=0)
    
    intervalo = dados_max - dados_min
    intervalo[intervalo == 0] = 1  # Evita divisão por zero
    
    dados_norm = (dados - dados_min) / intervalo
    dados_norm = dados_norm * (maximo - minimo) + minimo
    
    parametros = {
        "tipo": "minmax",
        "min_original": dados_min,
        "max_original": dados_max,
        "min_alvo": minimo,
        "max_alvo": maximo
    }
    
    return dados_norm, parametros


@validar_array
def normalizar_zscore(dados: np.ndarray) -> Tuple[np.ndarray, dict]:
    """
    Normalização Z-Score (padronização).
    
    Args:
        dados: Array de dados.
        
    Returns:
        Dados normalizados e parâmetros.
    """
    media = np.mean(dados, axis=0)
    desvio = np.std(dados, axis=0)
    desvio[desvio == 0] = 1  # Evita divisão por zero
    
    dados_norm = (dados - media) / desvio
    
    parametros = {
        "tipo": "zscore",
        "media": media,
        "desvio": desvio
    }
    
    return dados_norm, parametros


@validar_array
def normalizar_l2(dados: np.ndarray) -> np.ndarray:
    """
    Normalização L2 (norma unitária).
    
    Args:
        dados: Array de dados.
        
    Returns:
        Dados com norma L2 = 1.
    """
    norma = np.linalg.norm(dados, axis=1, keepdims=True)
    norma[norma == 0] = 1
    return dados / norma


def normalizar_para_angulo(dados: np.ndarray, escala: float = PI) -> np.ndarray:
    """
    Normaliza dados para intervalo angular.
    
    Args:
        dados: Array de dados normalizados [0, 1].
        escala: Escala angular (padrão: PI).
        
    Returns:
        Dados em radianos.
    """
    return dados * escala


# =============================================================================
# Funções de Validação
# =============================================================================

def validar_dimensao(dados: np.ndarray, dimensao_esperada: Tuple[int, ...]) -> None:
    """
    Valida dimensão de um array.
    
    Args:
        dados: Array para validar.
        dimensao_esperada: Dimensão esperada (use -1 para dimensão variável).
        
    Raises:
        ErroDimensaoDados: Se dimensões não correspondem.
    """
    dimensao_real = dados.shape
    
    if len(dimensao_real) != len(dimensao_esperada):
        raise ErroDimensaoDados(dimensao_esperada, dimensao_real)
    
    for real, esperado in zip(dimensao_real, dimensao_esperada):
        if esperado != -1 and real != esperado:
            raise ErroDimensaoDados(dimensao_esperada, dimensao_real)


def validar_tipo(valor, tipo_esperado: type, nome_parametro: str = "parametro") -> None:
    """
    Valida tipo de um valor.
    
    Args:
        valor: Valor para validar.
        tipo_esperado: Tipo esperado.
        nome_parametro: Nome do parâmetro para mensagem de erro.
        
    Raises:
        ErroTipoInvalido: Se tipo não corresponde.
    """
    if not isinstance(valor, tipo_esperado):
        raise ErroTipoInvalido(nome_parametro, tipo_esperado, type(valor))


def validar_intervalo(valor: float, minimo: float, maximo: float, nome: str = "valor") -> None:
    """
    Valida se valor está em intervalo.
    
    Args:
        valor: Valor para validar.
        minimo: Limite inferior.
        maximo: Limite superior.
        nome: Nome do parâmetro.
        
    Raises:
        ErroParametroInvalido: Se valor fora do intervalo.
    """
    if valor < minimo or valor > maximo:
        raise ErroParametroInvalido(nome, valor, f"[{minimo}, {maximo}]")


# =============================================================================
# Funções Matemáticas
# =============================================================================

def produto_tensorial(*matrizes: np.ndarray) -> np.ndarray:
    """
    Calcula produto tensorial (Kronecker) de múltiplas matrizes.
    
    Args:
        *matrizes: Matrizes para calcular produto.
        
    Returns:
        Produto tensorial.
    """
    resultado = matrizes[0]
    for matriz in matrizes[1:]:
        resultado = np.kron(resultado, matriz)
    return resultado


def fidelidade(estado1: np.ndarray, estado2: np.ndarray) -> float:
    """
    Calcula fidelidade entre dois estados quânticos.
    
    Args:
        estado1: Primeiro estado.
        estado2: Segundo estado.
        
    Returns:
        Fidelidade (0 a 1).
    """
    return np.abs(np.vdot(estado1, estado2)) ** 2


def entropia_von_neumann(matriz_densidade: np.ndarray) -> float:
    """
    Calcula entropia de Von Neumann.
    
    Args:
        matriz_densidade: Matriz densidade.
        
    Returns:
        Entropia.
    """
    autovalores = np.linalg.eigvalsh(matriz_densidade)
    autovalores = autovalores[autovalores > TOLERANCIA]
    return -np.sum(autovalores * np.log2(autovalores))


def softmax(valores: np.ndarray, temperatura: float = 1.0) -> np.ndarray:
    """
    Aplica função softmax.
    
    Args:
        valores: Array de valores.
        temperatura: Parâmetro de temperatura.
        
    Returns:
        Probabilidades normalizadas.
    """
    valores_ajustados = valores / temperatura
    exp_valores = np.exp(valores_ajustados - np.max(valores_ajustados))
    return exp_valores / np.sum(exp_valores)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Função sigmoid."""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def relu(x: np.ndarray) -> np.ndarray:
    """Função ReLU."""
    return np.maximum(0, x)


# =============================================================================
# Funções de Dados
# =============================================================================

def dividir_dados(
    X: np.ndarray, 
    y: np.ndarray, 
    proporcao_teste: float = 0.2,
    proporcao_validacao: float = 0.0,
    embaralhar: bool = True,
    semente: int = None
) -> Tuple:
    """
    Divide dados em conjuntos de treino, validação e teste.
    
    Args:
        X: Features.
        y: Labels.
        proporcao_teste: Proporção para teste.
        proporcao_validacao: Proporção para validação.
        embaralhar: Se deve embaralhar.
        semente: Semente aleatória.
        
    Returns:
        Tupla com conjuntos divididos.
    """
    if semente is not None:
        np.random.seed(semente)
    
    n_amostras = len(X)
    indices = np.arange(n_amostras)
    
    if embaralhar:
        np.random.shuffle(indices)
    
    n_teste = int(n_amostras * proporcao_teste)
    n_validacao = int(n_amostras * proporcao_validacao)
    n_treino = n_amostras - n_teste - n_validacao
    
    indices_treino = indices[:n_treino]
    indices_validacao = indices[n_treino:n_treino + n_validacao]
    indices_teste = indices[n_treino + n_validacao:]
    
    X_treino, y_treino = X[indices_treino], y[indices_treino]
    X_teste, y_teste = X[indices_teste], y[indices_teste]
    
    if proporcao_validacao > 0:
        X_validacao, y_validacao = X[indices_validacao], y[indices_validacao]
        return X_treino, X_validacao, X_teste, y_treino, y_validacao, y_teste
    
    return X_treino, X_teste, y_treino, y_teste


def one_hot_encoding(labels: np.ndarray, num_classes: int = None) -> np.ndarray:
    """
    Converte labels para one-hot encoding.
    
    Args:
        labels: Array de labels (inteiros).
        num_classes: Número de classes.
        
    Returns:
        Matriz one-hot.
    """
    if num_classes is None:
        num_classes = len(np.unique(labels))
    
    n_amostras = len(labels)
    one_hot = np.zeros((n_amostras, num_classes))
    one_hot[np.arange(n_amostras), labels.astype(int)] = 1
    
    return one_hot


def criar_lotes(
    X: np.ndarray, 
    y: np.ndarray, 
    tamanho_lote: int,
    embaralhar: bool = True
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Cria mini-lotes de dados.
    
    Args:
        X: Features.
        y: Labels.
        tamanho_lote: Tamanho de cada lote.
        embaralhar: Se deve embaralhar.
        
    Returns:
        Lista de tuplas (X_lote, y_lote).
    """
    n_amostras = len(X)
    indices = np.arange(n_amostras)
    
    if embaralhar:
        np.random.shuffle(indices)
    
    lotes = []
    for inicio in range(0, n_amostras, tamanho_lote):
        fim = min(inicio + tamanho_lote, n_amostras)
        indices_lote = indices[inicio:fim]
        lotes.append((X[indices_lote], y[indices_lote]))
    
    return lotes
