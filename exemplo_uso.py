"""
Exemplos de Uso da Regressão Logística
=======================================

Este arquivo demonstra diferentes formas de usar a implementação
da Regressão Logística em diversos cenários.
"""

import numpy as np
import matplotlib.pyplot as plt
from regressao_logistica import RegressaoLogistica, gerar_dados_exemplo


def exemplo_1_basico():
    """
    Exemplo 1: Uso básico da Regressão Logística
    """
    print("\n" + "="*70)
    print("EXEMPLO 1: USO BÁSICO")
    print("="*70 + "\n")
    
    # Criar dados simples
    X = np.array([[1, 2], [2, 3], [3, 4], [4, 5],
                  [5, 6], [6, 7], [7, 8], [8, 9]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    
    # Treinar modelo
    modelo = RegressaoLogistica(learning_rate=0.1, n_iterations=500)
    modelo.fit(X, y, verbose=False)
    
    # Fazer predição
    novo_dado = np.array([[3.5, 4.5]])
    probabilidade = modelo.predict_proba(novo_dado)[0]
    classe = modelo.predict(novo_dado)[0]
    
    print(f"Para o dado {novo_dado[0]}:")
    print(f"  Probabilidade da classe 1: {probabilidade:.2%}")
    print(f"  Classe predita: {classe}")
    print(f"  Acurácia no treino: {modelo.score(X, y):.2%}")


def exemplo_2_diferentes_taxas():
    """
    Exemplo 2: Comparando diferentes taxas de aprendizado
    """
    print("\n" + "="*70)
    print("EXEMPLO 2: COMPARANDO TAXAS DE APRENDIZADO")
    print("="*70 + "\n")
    
    # Gerar dados
    X, y = gerar_dados_exemplo(n_samples=100)
    
    # Testar diferentes taxas
    learning_rates = [0.001, 0.01, 0.1, 1.0]
    
    plt.figure(figsize=(12, 8))
    
    for i, lr in enumerate(learning_rates, 1):
        print(f"Testando learning_rate = {lr}")
        modelo = RegressaoLogistica(learning_rate=lr, n_iterations=500)
        modelo.fit(X, y, verbose=False)
        
        plt.subplot(2, 2, i)
        plt.plot(modelo.custos, linewidth=2)
        plt.xlabel('Iteração')
        plt.ylabel('Custo')
        plt.title(f'Learning Rate = {lr}\nAcurácia: {modelo.score(X, y):.2%}')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\nObservação: Note como diferentes taxas de aprendizado")
    print("afetam a convergência do algoritmo!")


def exemplo_3_threshold():
    """
    Exemplo 3: Impacto do threshold de decisão
    """
    print("\n" + "="*70)
    print("EXEMPLO 3: IMPACTO DO THRESHOLD DE DECISÃO")
    print("="*70 + "\n")
    
    # Gerar dados
    X, y = gerar_dados_exemplo(n_samples=100)
    
    # Treinar modelo
    modelo = RegressaoLogistica(learning_rate=0.1, n_iterations=1000)
    modelo.fit(X, y, verbose=False)
    
    # Testar diferentes thresholds
    thresholds = [0.3, 0.5, 0.7]
    
    print(f"{'Threshold':<12} {'Acurácia':<12} {'Classe 0':<12} {'Classe 1':<12}")
    print("-" * 50)
    
    for threshold in thresholds:
        predicoes = modelo.predict(X, threshold=threshold)
        acuracia = np.mean(predicoes == y)
        n_classe_0 = np.sum(predicoes == 0)
        n_classe_1 = np.sum(predicoes == 1)
        
        print(f"{threshold:<12.1f} {acuracia:<12.2%} {n_classe_0:<12d} {n_classe_1:<12d}")
    
    print("\nObservação: Um threshold menor classifica mais exemplos como classe 1,")
    print("enquanto um threshold maior classifica mais como classe 0.")


def exemplo_4_dataset_real():
    """
    Exemplo 4: Simulando um dataset de diagnóstico médico
    """
    print("\n" + "="*70)
    print("EXEMPLO 4: DIAGNÓSTICO MÉDICO (SIMULADO)")
    print("="*70 + "\n")
    
    np.random.seed(42)
    
    # Simular dados médicos
    # Feature 1: Nível de glicose (mg/dL)
    # Feature 2: Pressão arterial (mmHg)
    
    # Pacientes saudáveis (classe 0)
    glicose_saudavel = np.random.normal(90, 10, 80)
    pressao_saudavel = np.random.normal(120, 10, 80)
    X_saudavel = np.column_stack([glicose_saudavel, pressao_saudavel])
    y_saudavel = np.zeros(80)
    
    # Pacientes com diabetes (classe 1)
    glicose_diabetes = np.random.normal(140, 15, 80)
    pressao_diabetes = np.random.normal(140, 12, 80)
    X_diabetes = np.column_stack([glicose_diabetes, pressao_diabetes])
    y_diabetes = np.ones(80)
    
    # Combinar
    X = np.vstack([X_saudavel, X_diabetes])
    y = np.concatenate([y_saudavel, y_diabetes])
    
    # Embaralhar
    indices = np.random.permutation(len(y))
    X = X[indices]
    y = y[indices]
    
    # Dividir treino/teste
    split = int(0.7 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Treinar modelo
    print("Treinando modelo para diagnóstico...")
    modelo = RegressaoLogistica(learning_rate=0.01, n_iterations=1000)
    modelo.fit(X_train, y_train, verbose=False)
    
    # Avaliar
    acuracia_teste = modelo.score(X_test, y_test)
    print(f"\nAcurácia no teste: {acuracia_teste:.2%}")
    
    # Diagnosticar novo paciente
    print("\n" + "-"*70)
    print("Diagnóstico de novos pacientes:")
    print("-"*70)
    
    novos_pacientes = [
        [95, 125, "João"],
        [150, 145, "Maria"],
        [110, 130, "Pedro"]
    ]
    
    for glicose, pressao, nome in novos_pacientes:
        dados = np.array([[glicose, pressao]])
        prob = modelo.predict_proba(dados)[0]
        diagnostico = "DIABETES" if prob > 0.5 else "SAUDÁVEL"
        
        print(f"\nPaciente: {nome}")
        print(f"  Glicose: {glicose} mg/dL")
        print(f"  Pressão: {pressao} mmHg")
        print(f"  Risco de diabetes: {prob:.1%}")
        print(f"  Diagnóstico: {diagnostico}")
    
    # Visualizar
    modelo.plot_fronteira_decisao(X, y, 
                                   title="Diagnóstico de Diabetes\n(Glicose vs Pressão)")


def exemplo_5_matematica():
    """
    Exemplo 5: Visualizando a matemática por trás
    """
    print("\n" + "="*70)
    print("EXEMPLO 5: VISUALIZANDO A MATEMÁTICA")
    print("="*70 + "\n")
    
    # Visualizar função sigmoid
    z = np.linspace(-10, 10, 100)
    modelo_temp = RegressaoLogistica()
    sigmoid_values = modelo_temp.sigmoid(z)
    
    plt.figure(figsize=(14, 5))
    
    # Subplot 1: Função Sigmoid
    plt.subplot(1, 2, 1)
    plt.plot(z, sigmoid_values, linewidth=3, color='blue')
    plt.axhline(y=0.5, color='red', linestyle='--', label='Threshold = 0.5')
    plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('z (combinação linear)', fontsize=12)
    plt.ylabel('σ(z)', fontsize=12)
    plt.title('Função Sigmoid\nσ(z) = 1 / (1 + e⁻ᶻ)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Subplot 2: Interpretação
    plt.subplot(1, 2, 2)
    plt.text(0.5, 0.7, 'Interpretação da Sigmoid:', 
             fontsize=14, fontweight='bold', ha='center', transform=plt.gca().transAxes)
    
    texto = """
    • z < 0  →  σ(z) < 0.5  →  Classe 0
    • z = 0  →  σ(z) = 0.5  →  Fronteira
    • z > 0  →  σ(z) > 0.5  →  Classe 1
    
    onde: z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
    
    • w: pesos (importância das features)
    • b: bias (ajuste da fronteira)
    • x: valores das features
    """
    
    plt.text(0.5, 0.3, texto, fontsize=11, ha='center', 
             verticalalignment='center', transform=plt.gca().transAxes,
             family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("A função sigmoid transforma qualquer valor real em uma probabilidade!")
    print("Valores muito negativos → próximo de 0")
    print("Valores muito positivos → próximo de 1")


def menu():
    """
    Menu interativo para escolher exemplos
    """
    print("\n" + "="*70)
    print("EXEMPLOS DE USO - REGRESSÃO LOGÍSTICA")
    print("="*70)
    print("\nEscolha um exemplo:")
    print("  1 - Uso Básico")
    print("  2 - Comparar Taxas de Aprendizado")
    print("  3 - Impacto do Threshold")
    print("  4 - Dataset Real (Diagnóstico Médico)")
    print("  5 - Visualizar Matemática")
    print("  6 - Executar TODOS os exemplos")
    print("  0 - Sair")
    print()
    
    escolha = input("Digite sua escolha: ")
    
    if escolha == "1":
        exemplo_1_basico()
    elif escolha == "2":
        exemplo_2_diferentes_taxas()
    elif escolha == "3":
        exemplo_3_threshold()
    elif escolha == "4":
        exemplo_4_dataset_real()
    elif escolha == "5":
        exemplo_5_matematica()
    elif escolha == "6":
        exemplo_1_basico()
        exemplo_2_diferentes_taxas()
        exemplo_3_threshold()
        exemplo_4_dataset_real()
        exemplo_5_matematica()
    elif escolha == "0":
        print("\nAté logo!")
        return False
    else:
        print("\nOpção inválida!")
    
    return True


if __name__ == "__main__":
    continuar = True
    while continuar:
        continuar = menu()
        if continuar:
            input("\nPressione ENTER para voltar ao menu...")
