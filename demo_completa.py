"""
Demonstração Completa do Projeto
=================================

Este script executa uma demonstração rápida de todas as funcionalidades
principais da implementação de Regressão Logística.
"""

import numpy as np
import matplotlib.pyplot as plt
from regressao_logistica import RegressaoLogistica, gerar_dados_exemplo


def separador(titulo):
    """Imprime um separador visual."""
    print("\n" + "=" * 70)
    print(f"  {titulo}")
    print("=" * 70 + "\n")


def demo_completa():
    """Executa demonstração completa do projeto."""
    
    print("\n" * 2)
    print("#" * 70)
    print("#" + " " * 68 + "#")
    print("#" + "  DEMONSTRACAO COMPLETA - REGRESSAO LOGISTICA".center(68) + "#")
    print("#" + "  Implementacao Didatica em Python".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)
    
    # 1. CONCEITOS BÁSICOS
    separador("1. CONCEITOS BASICOS")
    
    print("A Regressao Logistica e um algoritmo de CLASSIFICACAO que:")
    print("  - Prediz probabilidades entre 0 e 1")
    print("  - Usa a funcao sigmoid: sigma(z) = 1 / (1 + e^-z)")
    print("  - Aprende via gradiente descendente")
    print("  - Minimiza a funcao de custo (log loss)")
    
    input("\nPressione ENTER para continuar...")
    
    # 2. GERANDO DADOS
    separador("2. GERANDO DADOS SINTETICOS")
    
    print("Criando dataset com 2 features e 2 classes...")
    X, y = gerar_dados_exemplo(n_samples=100, random_state=42)
    
    print(f"  Dataset shape: {X.shape}")
    print(f"  Numero de amostras: {len(X)}")
    print(f"  Numero de features: {X.shape[1]}")
    print(f"  Classes: {np.unique(y)}")
    print(f"  Distribuicao: Classe 0: {np.sum(y==0)}, Classe 1: {np.sum(y==1)}")
    
    print("\nPrimeiras 5 amostras:")
    for i in range(5):
        print(f"  x{i+1}: {X[i]}, y{i+1}: {int(y[i])}")
    
    input("\nPressione ENTER para continuar...")
    
    # 3. DIVIDINDO DADOS
    separador("3. DIVIDINDO EM TREINO E TESTE")
    
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"  Treino: {len(X_train)} amostras ({len(X_train)/len(X)*100:.0f}%)")
    print(f"  Teste: {len(X_test)} amostras ({len(X_test)/len(X)*100:.0f}%)")
    
    input("\nPressione ENTER para iniciar treinamento...")
    
    # 4. TREINANDO MODELO
    separador("4. TREINANDO MODELO")
    
    print("Configuracao:")
    print("  Learning rate: 0.1")
    print("  Iteracoes: 1000")
    print("\nIniciando treinamento...\n")
    
    modelo = RegressaoLogistica(learning_rate=0.1, n_iterations=1000)
    modelo.fit(X_train, y_train, verbose=True)
    
    input("\nPressione ENTER para avaliar modelo...")
    
    # 5. AVALIANDO MODELO
    separador("5. AVALIANDO MODELO")
    
    acuracia_treino = modelo.score(X_train, y_train)
    acuracia_teste = modelo.score(X_test, y_test)
    
    print(f"Acuracia no treino: {acuracia_treino:.2%}")
    print(f"Acuracia no teste:  {acuracia_teste:.2%}")
    
    diferenca = abs(acuracia_treino - acuracia_teste)
    if diferenca < 0.05:
        print("\n  Boa generalizacao! Sem overfitting aparente.")
    elif diferenca < 0.10:
        print("\n  Generalizacao razoavel.")
    else:
        print("\n  Atencao: Possivel overfitting.")
    
    print(f"\nParametros aprendidos:")
    print(f"  Pesos (w): {modelo.weights}")
    print(f"  Bias (b): {modelo.bias:.4f}")
    
    input("\nPressione ENTER para fazer predicoes...")
    
    # 6. FAZENDO PREDIÇÕES
    separador("6. FAZENDO PREDICOES")
    
    print("Predicoes em amostras de teste:")
    print(f"\n{'Features':<20} {'Real':<8} {'Prob':<10} {'Pred':<8} {'Status':<10}")
    print("-" * 60)
    
    for i in range(min(10, len(X_test))):
        features = X_test[i]
        y_real = int(y_test[i])
        prob = modelo.predict_proba(X_test[i:i+1])[0]
        pred = modelo.predict(X_test[i:i+1])[0]
        status = "OK" if pred == y_real else "ERRO"
        
        print(f"{str(features):<20} {y_real:<8} {prob:<10.3f} {pred:<8} {status:<10}")
    
    input("\nPressione ENTER para visualizacoes...")
    
    # 7. VISUALIZAÇÕES
    separador("7. VISUALIZACOES")
    
    print("Gerando graficos...")
    print("  1. Evolucao do custo durante treinamento")
    print("  2. Fronteira de decisao")
    print("\n(Feche as janelas para continuar)")
    
    # Gráfico 1: Custo
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(modelo.custos, linewidth=2, color='blue')
    plt.xlabel('Iteracao', fontsize=12)
    plt.ylabel('Custo (Log Loss)', fontsize=12)
    plt.title('Evolucao do Custo Durante Treinamento', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Adicionar anotações
    plt.annotate(f'Custo Inicial: {modelo.custos[0]:.4f}',
                xy=(0, modelo.custos[0]), xytext=(100, modelo.custos[0]),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=10, color='red')
    
    plt.annotate(f'Custo Final: {modelo.custos[-1]:.4f}',
                xy=(len(modelo.custos)-1, modelo.custos[-1]), 
                xytext=(len(modelo.custos)-300, modelo.custos[-1]+0.1),
                arrowprops=dict(arrowstyle='->', color='green'),
                fontsize=10, color='green')
    
    # Gráfico 2: Fronteira de decisão
    plt.subplot(1, 2, 2)
    
    # Criar grid
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 100),
                          np.linspace(x2_min, x2_max, 100))
    
    Z = modelo.predict(np.c_[xx1.ravel(), xx2.ravel()])
    Z = Z.reshape(xx1.shape)
    
    plt.contourf(xx1, xx2, Z, alpha=0.3, cmap='RdYlBu', levels=1)
    plt.contour(xx1, xx2, Z, colors='black', linewidths=2, levels=[0.5])
    
    # Plotar dados de treino
    plt.scatter(X_train[y_train==0, 0], X_train[y_train==0, 1], 
               c='blue', marker='o', s=50, edgecolors='black', label='Classe 0 (treino)')
    plt.scatter(X_train[y_train==1, 0], X_train[y_train==1, 1], 
               c='red', marker='o', s=50, edgecolors='black', label='Classe 1 (treino)')
    
    # Plotar dados de teste
    plt.scatter(X_test[y_test==0, 0], X_test[y_test==0, 1], 
               c='blue', marker='s', s=80, edgecolors='yellow', linewidths=2, label='Classe 0 (teste)')
    plt.scatter(X_test[y_test==1, 0], X_test[y_test==1, 1], 
               c='red', marker='s', s=80, edgecolors='yellow', linewidths=2, label='Classe 1 (teste)')
    
    plt.xlabel('Feature 1', fontsize=12)
    plt.ylabel('Feature 2', fontsize=12)
    plt.title('Fronteira de Decisao', fontsize=14, fontweight='bold')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 8. RESUMO FINAL
    separador("8. RESUMO FINAL")
    
    print("Caracteristicas da Implementacao:")
    print("  OK  Funcao sigmoid implementada")
    print("  OK  Funcao de custo (log loss) implementada")
    print("  OK  Gradiente descendente implementado")
    print("  OK  Predicoes de probabilidade")
    print("  OK  Predicoes de classe")
    print("  OK  Calculo de acuracia")
    print("  OK  Visualizacoes interativas")
    
    print("\nResultados Obtidos:")
    print(f"  - Acuracia treino: {acuracia_treino:.1%}")
    print(f"  - Acuracia teste:  {acuracia_teste:.1%}")
    print(f"  - Reducao de custo: {modelo.custos[0]:.4f} -> {modelo.custos[-1]:.4f}")
    print(f"  - Convergencia: {'Sim' if modelo.custos[-1] < 0.2 else 'Parcial'}")
    
    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#" + "  DEMONSTRACAO CONCLUIDA COM SUCESSO!".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)
    
    print("\nProximos passos:")
    print("  1. Execute: python exemplo_uso.py")
    print("  2. Execute: python matematica_explicada.py")
    print("  3. Leia: README.md")
    print("  4. Leia: GUIA_RAPIDO.md")
    print("\n")


if __name__ == "__main__":
    try:
        demo_completa()
    except KeyboardInterrupt:
        print("\n\nDemonstracao interrompida pelo usuario.")
    except Exception as e:
        print(f"\n\nErro durante demonstracao: {e}")
        import traceback
        traceback.print_exc()
