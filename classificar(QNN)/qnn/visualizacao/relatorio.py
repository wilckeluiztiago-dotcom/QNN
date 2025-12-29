# -*- coding: utf-8 -*-
"""
Relatório
Geração de relatórios de texto simples sobre o experimento.
"""

from typing import Dict, Any

def gerar_relatorio_txt(
    resultados: Dict[str, Any],
    configuracao: Any,
    arquivo_saida: str
) -> None:
    """
    Gera um relatório de texto com resumo do experimento.
    """
    with open(arquivo_saida, 'w') as f:
        f.write("=== Relatório de Experimento QNN ===\n\n")
        
        f.write("Configuração:\n")
        f.write(f"- Qubits: {configuracao.quantica.numero_qubits}\n")
        f.write(f"- Camadas Quânticas: {configuracao.quantica.numero_camadas}\n")
        f.write(f"- Otimizador: {configuracao.treinamento.otimizador}\n")
        f.write(f"- LR: {configuracao.treinamento.taxa_aprendizado}\n\n")
        
        f.write("Resultados Finais:\n")
        if "acuracia" in resultados:
            f.write(f"- Acurácia: {resultados['acuracia']:.4f}\n")
        if "f1" in resultados:
            f.write(f"- F1-Score: {resultados['f1']:.4f}\n")
        
        f.write("\n====================================")
