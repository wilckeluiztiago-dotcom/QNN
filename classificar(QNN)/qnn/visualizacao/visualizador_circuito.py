# -*- coding: utf-8 -*-
"""
Visualizador de Circuito
Ferramentas para visualizar circuitos quânticos Cirq.
"""

import cirq
from typing import Optional
import matplotlib.pyplot as plt

def desenhar_circuito(
    circuito: cirq.Circuit, 
    arquivo_saida: Optional[str] = None
) -> None:
    """
    Desenha o circuito quântico no console ou salva em arquivo.
    
    Args:
        circuito: Circuito Cirq.
        arquivo_saida: Caminho para salvar (opcional).
    """
    print("\n=== Diagrama do Circuito ===\n")
    print(circuito)
    print("\n============================")
    
    if arquivo_saida:
        with open(arquivo_saida, 'w') as f:
            f.write(str(circuito))
            
def gerar_diagrama_svg(circuito: cirq.Circuit, arquivo_saida: str) -> None:
    """
    Gera diagrama SVG do circuito usando contribuição do Cirq.
    
    Args:
        circuito: Circuito Cirq.
        arquivo_saida: Caminho para salvar SVG.
    """
    from cirq.contrib.svg import SVGCircuit
    svg = SVGCircuit(circuito)
    
    with open(arquivo_saida, 'w') as f:
        f.write(svg._repr_svg_())
