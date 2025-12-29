# -*- coding: utf-8 -*-
"""
Script Principal
Demonstração do Classificador Quântico de Redes Neurais (QNN).
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Importar o pacote QNN
from qnn import (
    ClassificadorQNN, 
    TreinadorQNN, 
    obter_configuracao,
    calcular_todas_metricas,
    plotar_historico_treinamento,
    desenhar_circuito
)

def main():
    print("=== Classificador Quântico de Redes Neurais (QNN) ===")
    print("Autor: Luiz Tiago Wilcke\n")

    # 1. Configuração
    config = obter_configuracao()
    config.atualizar(semente_aleatoria=42)
    
    # 2. Carregar Dados (Iris Dataset)
    # Usaremos apenas 2 classes e 4 features para simplificar visualização binária
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Filtrar para classificação binária (classes 0 e 1)
    mask = y < 2
    X = X[mask]
    y = y[mask]
    
    print(f"Dataset Iris carregado (binário): {X.shape[0]} amostras, {X.shape[1]} features")
    
    # 3. Pré-processamento
    # Normalização é crucial para encoding quântico (escala de rotação)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Redimensionar para [0, pi] ou [-pi, pi] se usar Angle Encoding
    # StandardScaler dá média 0, desvio 1. Vamos escalar levemente.
    X = X * np.pi / 4  # Escala controlada para rotações
    
    # 4. Criar Modelo
    print("\nCriando modelo QNN...")
    # 4 Qubits (1 para cada feature), 2 Camadas Quânticas
    modelo = ClassificadorQNN(
        numero_qubits=4,
        numero_camadas=2,
        camadas_classicas=[10, 2],  # Híbrido: Camada densa 10 neuronios -> Saída 2 classes
        taxa_aprendizado=0.05,
        otimizador="adam",
        funcao_perda="cross_entropy",
        funcao_ativacao_saida="softmax"
    )
    
    # Visualizar circuito
    print("\nCircuito Quântico:")
    desenhar_circuito(modelo.circuito_qnn.obter_circuito())
    
    # 5. Treinamento
    print("\nIniciando Treinamento...")
    treinador = TreinadorQNN(modelo)
    
    historico = treinador.treinar_com_validacao(
        X, y,
        proporcao_val=0.2,
        epocas=20,          # Poucas épocas para demonstração rápida
        paciencia=5,
        caminho_checkpoint="modelo_iris.pkl"
    )
    
    # 6. Avaliação Final
    print("\nAvaliação no conjunto de testes (validação):")
    # Recalcular métricas no conjunto de teste/validação
    # (Em cenário real separaríamos teste puro antes)
    X_treino, X_val, y_treino, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    modelo.carregar("modelo_iris.pkl")
    
    y_pred = modelo.prever(X_val)
    metricas = calcular_todas_metricas(y_val, y_pred)
    
    for k, v in metricas.items():
        print(f"- {k.capitalize()}: {v:.4f}")
        
    print("\nPredições (primeiras 10):", y_pred[:10])
    print("Reais      (primeiras 10):", y_val[:10])
    
    # 7. Visualização
    try:
        plotar_historico_treinamento(historico, salvar_em="historico_treino.png")
    except Exception as e:
        print(f"Erro ao plotar: {e}")

    print("\nExecução concluída com sucesso!")

if __name__ == "__main__":
    main()
