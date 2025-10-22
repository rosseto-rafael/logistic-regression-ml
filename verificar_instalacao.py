"""
Script de Verificacao da Instalacao
====================================

Verifica se todas as dependencias estao instaladas corretamente
e se os arquivos do projeto estao presentes.
"""

import sys
import os


def verificar_python():
    """Verifica versao do Python."""
    print("Verificando Python...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 7:
        print(f"  [OK] Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"  [ERRO] Python {version.major}.{version.minor}.{version.micro}")
        print("  Python 3.7+ e necessario")
        return False


def verificar_dependencias():
    """Verifica instalacao das dependencias."""
    print("\nVerificando dependencias...")
    
    sucesso = True
    
    # NumPy
    try:
        import numpy as np
        print(f"  [OK] NumPy {np.__version__}")
    except ImportError:
        print("  [ERRO] NumPy nao instalado")
        print("  Instale com: pip install numpy")
        sucesso = False
    
    # Matplotlib
    try:
        import matplotlib
        print(f"  [OK] Matplotlib {matplotlib.__version__}")
    except ImportError:
        print("  [ERRO] Matplotlib nao instalado")
        print("  Instale com: pip install matplotlib")
        sucesso = False
    
    return sucesso


def verificar_arquivos():
    """Verifica presenca dos arquivos do projeto."""
    print("\nVerificando arquivos do projeto...")
    
    arquivos_esperados = [
        'regressao_logistica.py',
        'exemplo_uso.py',
        'matematica_explicada.py',
        'teste_rapido.py',
        'demo_completa.py',
        'requirements.txt',
        'README.md',
        'GUIA_RAPIDO.md',
        'RESUMO.md',
        'INDEX.md'
    ]
    
    todos_presentes = True
    
    for arquivo in arquivos_esperados:
        if os.path.exists(arquivo):
            print(f"  [OK] {arquivo}")
        else:
            print(f"  [FALTA] {arquivo}")
            todos_presentes = False
    
    return todos_presentes


def testar_importacao():
    """Testa importacao da classe principal."""
    print("\nTestando importacao da classe...")
    
    try:
        from regressao_logistica import RegressaoLogistica
        print("  [OK] RegressaoLogistica importada com sucesso")
        
        # Criar instancia
        modelo = RegressaoLogistica()
        print("  [OK] Instancia criada com sucesso")
        
        return True
    except Exception as e:
        print(f"  [ERRO] {e}")
        return False


def teste_rapido_funcional():
    """Executa teste funcional rapido."""
    print("\nExecutando teste funcional rapido...")
    
    try:
        import numpy as np
        from regressao_logistica import RegressaoLogistica
        
        # Dados simples
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        # Treinar
        modelo = RegressaoLogistica(learning_rate=0.1, n_iterations=100)
        modelo.fit(X, y, verbose=False)
        
        # Testar
        acuracia = modelo.score(X, y)
        
        if acuracia >= 0.5:
            print(f"  [OK] Modelo treinado (acuracia: {acuracia:.1%})")
            return True
        else:
            print(f"  [AVISO] Acuracia baixa: {acuracia:.1%}")
            return False
            
    except Exception as e:
        print(f"  [ERRO] {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Funcao principal."""
    print("="*70)
    print("VERIFICACAO DA INSTALACAO - REGRESSAO LOGISTICA")
    print("="*70)
    
    resultados = []
    
    # Verificacoes
    resultados.append(("Python", verificar_python()))
    resultados.append(("Dependencias", verificar_dependencias()))
    resultados.append(("Arquivos", verificar_arquivos()))
    resultados.append(("Importacao", testar_importacao()))
    resultados.append(("Teste Funcional", teste_rapido_funcional()))
    
    # Resumo
    print("\n" + "="*70)
    print("RESUMO DA VERIFICACAO")
    print("="*70)
    
    for nome, sucesso in resultados:
        status = "[OK]" if sucesso else "[ERRO]"
        print(f"  {status} {nome}")
    
    # Resultado final
    print("\n" + "="*70)
    
    if all(r[1] for r in resultados):
        print("INSTALACAO COMPLETA E FUNCIONAL!")
        print("\nProximos passos:")
        print("  1. python teste_rapido.py")
        print("  2. python demo_completa.py")
        print("  3. Leia GUIA_RAPIDO.md")
    else:
        print("INSTALACAO INCOMPLETA!")
        print("\nCorija os erros acima antes de continuar.")
        print("Consulte GUIA_RAPIDO.md secao 'Ajuda' para solucoes.")
    
    print("="*70 + "\n")
    
    return all(r[1] for r in resultados)


if __name__ == "__main__":
    sucesso = main()
    sys.exit(0 if sucesso else 1)
