# -*- coding: utf-8 -*-
"""
Exceções Personalizadas do Sistema QNN
Hierarquia de exceções para tratamento de erros específicos.
"""


class ErroQNN(Exception):
    """Exceção base para todos os erros do QNN."""
    
    def __init__(self, mensagem: str, codigo: str = None):
        self.mensagem = mensagem
        self.codigo = codigo
        super().__init__(self.mensagem)
        
    def __str__(self):
        if self.codigo:
            return f"[{self.codigo}] {self.mensagem}"
        return self.mensagem


# =============================================================================
# Erros de Configuração
# =============================================================================

class ErroConfiguracao(ErroQNN):
    """Erro relacionado a configurações inválidas."""
    pass


class ErroParametroInvalido(ErroConfiguracao):
    """Parâmetro com valor inválido."""
    
    def __init__(self, parametro: str, valor, valores_validos=None):
        mensagem = f"Parâmetro '{parametro}' com valor inválido: {valor}"
        if valores_validos:
            mensagem += f". Valores válidos: {valores_validos}"
        super().__init__(mensagem, "PARAM_INVALIDO")


class ErroTipoInvalido(ErroConfiguracao):
    """Tipo de dado incorreto."""
    
    def __init__(self, parametro: str, tipo_esperado: type, tipo_recebido: type):
        mensagem = f"Parâmetro '{parametro}' esperava tipo {tipo_esperado.__name__}, recebeu {tipo_recebido.__name__}"
        super().__init__(mensagem, "TIPO_INVALIDO")


# =============================================================================
# Erros de Circuito Quântico
# =============================================================================

class ErroCircuito(ErroQNN):
    """Erro relacionado ao circuito quântico."""
    pass


class ErroNumeroQubits(ErroCircuito):
    """Número de qubits inválido."""
    
    def __init__(self, numero: int, minimo: int = 1, maximo: int = 30):
        mensagem = f"Número de qubits {numero} fora do intervalo [{minimo}, {maximo}]"
        super().__init__(mensagem, "QUBITS_INVALIDO")


class ErroCamadaInvalida(ErroCircuito):
    """Camada do circuito inválida."""
    
    def __init__(self, camada: str, motivo: str = None):
        mensagem = f"Camada '{camada}' inválida"
        if motivo:
            mensagem += f": {motivo}"
        super().__init__(mensagem, "CAMADA_INVALIDA")


class ErroPortaQuantica(ErroCircuito):
    """Erro ao aplicar porta quântica."""
    
    def __init__(self, porta: str, qubits: list, motivo: str = None):
        mensagem = f"Erro ao aplicar porta '{porta}' nos qubits {qubits}"
        if motivo:
            mensagem += f": {motivo}"
        super().__init__(mensagem, "PORTA_ERRO")


# =============================================================================
# Erros de Dados
# =============================================================================

class ErroDados(ErroQNN):
    """Erro relacionado aos dados de entrada."""
    pass


class ErroDimensaoDados(ErroDados):
    """Dimensão dos dados incompatível."""
    
    def __init__(self, dimensao_esperada: tuple, dimensao_recebida: tuple):
        mensagem = f"Dimensão esperada {dimensao_esperada}, recebida {dimensao_recebida}"
        super().__init__(mensagem, "DIMENSAO_INVALIDA")


class ErroCodificacao(ErroDados):
    """Erro na codificação de dados."""
    
    def __init__(self, tipo_codificacao: str, motivo: str):
        mensagem = f"Erro na codificação '{tipo_codificacao}': {motivo}"
        super().__init__(mensagem, "CODIFICACAO_ERRO")


class ErroNormalizacao(ErroDados):
    """Erro na normalização de dados."""
    
    def __init__(self, motivo: str):
        mensagem = f"Erro na normalização: {motivo}"
        super().__init__(mensagem, "NORMALIZACAO_ERRO")


# =============================================================================
# Erros de Treinamento
# =============================================================================

class ErroTreinamento(ErroQNN):
    """Erro durante o treinamento."""
    pass


class ErroConvergencia(ErroTreinamento):
    """Modelo não convergiu."""
    
    def __init__(self, epocas: int, perda_final: float):
        mensagem = f"Modelo não convergiu após {epocas} épocas. Perda final: {perda_final:.6f}"
        super().__init__(mensagem, "NAO_CONVERGIU")


class ErroGradiente(ErroTreinamento):
    """Problema com gradientes."""
    
    def __init__(self, tipo: str):
        tipos = {
            "nan": "Gradientes contêm NaN",
            "infinito": "Gradientes infinitos",
            "explosao": "Explosão de gradientes",
            "desaparecimento": "Desaparecimento de gradientes"
        }
        mensagem = tipos.get(tipo, f"Problema de gradiente: {tipo}")
        super().__init__(mensagem, "GRADIENTE_ERRO")


class ErroOtimizador(ErroTreinamento):
    """Erro do otimizador."""
    
    def __init__(self, otimizador: str, motivo: str):
        mensagem = f"Erro no otimizador '{otimizador}': {motivo}"
        super().__init__(mensagem, "OTIMIZADOR_ERRO")


# =============================================================================
# Erros de Modelo
# =============================================================================

class ErroModelo(ErroQNN):
    """Erro relacionado ao modelo."""
    pass


class ErroModeloNaoTreinado(ErroModelo):
    """Modelo não foi treinado."""
    
    def __init__(self):
        mensagem = "O modelo precisa ser treinado antes de fazer predições"
        super().__init__(mensagem, "NAO_TREINADO")


class ErroCarregamentoModelo(ErroModelo):
    """Erro ao carregar modelo."""
    
    def __init__(self, caminho: str, motivo: str):
        mensagem = f"Erro ao carregar modelo de '{caminho}': {motivo}"
        super().__init__(mensagem, "CARREGAR_ERRO")


class ErroSalvamentoModelo(ErroModelo):
    """Erro ao salvar modelo."""
    
    def __init__(self, caminho: str, motivo: str):
        mensagem = f"Erro ao salvar modelo em '{caminho}': {motivo}"
        super().__init__(mensagem, "SALVAR_ERRO")


# =============================================================================
# Erros de Visualização
# =============================================================================

class ErroVisualizacao(ErroQNN):
    """Erro de visualização."""
    pass


class ErroGrafico(ErroVisualizacao):
    """Erro ao gerar gráfico."""
    
    def __init__(self, tipo_grafico: str, motivo: str):
        mensagem = f"Erro ao gerar gráfico '{tipo_grafico}': {motivo}"
        super().__init__(mensagem, "GRAFICO_ERRO")
