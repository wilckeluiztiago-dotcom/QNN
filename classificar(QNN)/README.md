# 🔮 Classificador Quântico de Redes Neurais (QNN)

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![Cirq](https://img.shields.io/badge/Cirq-1.0+-green.svg)](https://quantumai.google/cirq)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Sistema completo de **Machine Learning Quântico** utilizando Google Cirq para classificação de dados.

## 👤 Autor

**Luiz Tiago Wilcke**

## 📋 Descrição

Este projeto implementa um Classificador Quântico de Redes Neurais (QNN) usando circuitos quânticos variacionais. O sistema é modular, extensível e possui todas as variáveis e documentação em português.

## 🏗️ Arquitetura

```
qnn/
├── nucleo/              # Módulos Core
│   ├── configuracao.py  # Configurações globais
│   ├── constantes.py    # Constantes do sistema
│   ├── excecoes.py      # Exceções personalizadas
│   └── utilitarios.py   # Funções auxiliares
│
├── quantico/            # Módulos Quânticos
│   ├── circuito_quantico.py    # Construção de circuitos
│   ├── portas_quanticas.py     # Portas customizadas
│   ├── codificacao_dados.py    # Encoding de dados
│   ├── camada_variacional.py   # Camadas paramétricas
│   └── medicao.py              # Medição quântica
│
├── modelo/              # Módulos do Modelo
│   ├── modelo_qnn.py        # Modelo principal
│   ├── camadas.py           # Camadas da rede
│   ├── otimizador.py        # Otimizadores
│   ├── funcoes_perda.py     # Funções de perda
│   └── funcoes_ativacao.py  # Ativações quânticas
│
├── treinamento/         # Módulos de Treinamento
│   ├── treinador.py     # Loop de treinamento
│   ├── metricas.py      # Métricas de avaliação
│   └── validacao.py     # Validação cruzada
│
└── visualizacao/        # Módulos de Visualização
    ├── visualizador_circuito.py  # Visualização de circuitos
    ├── graficos.py               # Gráficos de treinamento
    └── relatorio.py              # Relatórios
```

## 🚀 Instalação

```bash
# Clonar o repositório
git clone https://github.com/seuusuario/qnn-classificador.git
cd qnn-classificador

# Instalar dependências
pip install -r requirements.txt
```

## 📦 Dependências

```
cirq>=1.0.0
numpy>=1.21.0
matplotlib>=3.5.0
scikit-learn>=1.0.0
sympy>=1.9
```

## 💻 Uso Rápido

```python
from qnn import ClassificadorQNN
from sklearn.datasets import load_iris

# Carregar dados
iris = load_iris()
X, y = iris.data, iris.target

# Criar e treinar modelo
classificador = ClassificadorQNN(
    numero_qubits=4,
    numero_camadas=3,
    taxa_aprendizado=0.01
)

classificador.treinar(X, y, epocas=100)

# Fazer predições
predicoes = classificador.prever(X_teste)
```

## 🧪 Exemplo Completo

Execute o script de demonstração:

```bash
python principal.py
```

## 📊 Funcionalidades

- ✅ Codificação de dados clássicos em estados quânticos
- ✅ Circuitos variacionais parametrizados
- ✅ Múltiplos tipos de entanglement
- ✅ Otimizadores: Adam, SGD, SPSA
- ✅ Validação cruzada
- ✅ Visualização de circuitos
- ✅ Gráficos de treinamento
- ✅ Métricas: Acurácia, F1, AUC

## 📄 Licença

Este projeto está licenciado sob a Licença MIT.

---

Desenvolvido com ❤️ e Computação Quântica por **Luiz Tiago Wilcke**
