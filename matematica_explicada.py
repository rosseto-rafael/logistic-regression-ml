"""
Matemática da Regressão Logística - Explicação Didática
========================================================

Este arquivo demonstra passo a passo a matemática por trás da 
Regressão Logística de forma visual e interativa.
"""

import numpy as np
import matplotlib.pyplot as plt


def demonstrar_funcao_sigmoid():
    """
    Demonstra como a função sigmoid funciona.
    """
    print("\n" + "="*70)
    print("1. FUNÇÃO SIGMOID (LOGÍSTICA)")
    print("="*70)
    
    print("\nFórmula: sigma(z) = 1 / (1 + e^(-z))")
    print("\nCaracterísticas:")
    print("  - Domínio: todos os números reais (-infinito a +infinito)")
    print("  - Imagem: valores entre 0 e 1")
    print("  - Formato de 'S'")
    print("  - Simétrica em torno do ponto (0, 0.5)")
    
    # Criar valores de z
    z = np.linspace(-10, 10, 100)
    sigmoid = 1 / (1 + np.exp(-z))
    
    # Calcular alguns pontos específicos
    pontos_z = [-5, -2, 0, 2, 5]
    print("\nExemplos de valores:")
    print(f"{'z':<8} {'sigma(z)':<12} {'Interpretação':<30}")
    print("-" * 50)
    
    for z_val in pontos_z:
        sig_val = 1 / (1 + np.exp(-z_val))
        if sig_val < 0.3:
            interp = "Forte evidência classe 0"
        elif sig_val < 0.45:
            interp = "Provável classe 0"
        elif sig_val < 0.55:
            interp = "Incerto (fronteira)"
        elif sig_val < 0.7:
            interp = "Provável classe 1"
        else:
            interp = "Forte evidência classe 1"
        print(f"{z_val:<8} {sig_val:<12.4f} {interp:<30}")
    
    # Plotar
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(z, sigmoid, linewidth=3, color='blue', label='sigma(z)')
    plt.axhline(y=0.5, color='red', linestyle='--', linewidth=2, label='Threshold = 0.5')
    plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    plt.scatter([0], [0.5], color='red', s=100, zorder=5)
    plt.xlabel('z (entrada)', fontsize=12)
    plt.ylabel('sigma(z) (saída)', fontsize=12)
    plt.title('Função Sigmoid', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(-0.1, 1.1)
    
    # Plotar derivada
    plt.subplot(1, 2, 2)
    derivada = sigmoid * (1 - sigmoid)
    plt.plot(z, derivada, linewidth=3, color='green')
    plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('z', fontsize=12)
    plt.ylabel("sigma'(z)", fontsize=12)
    plt.title('Derivada da Sigmoid\nsigma\'(z) = sigma(z) * (1 - sigma(z))', 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def demonstrar_combinacao_linear():
    """
    Demonstra como a combinação linear funciona.
    """
    print("\n" + "="*70)
    print("2. COMBINAÇÃO LINEAR")
    print("="*70)
    
    print("\nFórmula: z = w1*x1 + w2*x2 + ... + wn*xn + b")
    print("         z = w^T * x + b")
    print("\nOnde:")
    print("  - w (weights): pesos que aprendemos")
    print("  - x: valores das features")
    print("  - b (bias): termo de ajuste")
    
    print("\nExemplo prático:")
    print("-" * 50)
    
    # Exemplo concreto
    w = np.array([0.5, -0.3])
    b = 0.1
    x = np.array([2, 3])
    
    print(f"\nPesos (w): {w}")
    print(f"Bias (b): {b}")
    print(f"Features (x): {x}")
    
    z = np.dot(w, x) + b
    print(f"\nCálculo:")
    print(f"  z = {w[0]}*{x[0]} + {w[1]}*{x[1]} + {b}")
    print(f"  z = {w[0]*x[0]} + {w[1]*x[1]} + {b}")
    print(f"  z = {z}")
    
    sigmoid_z = 1 / (1 + np.exp(-z))
    print(f"\nAplicando sigmoid:")
    print(f"  sigma(z) = sigma({z:.2f}) = {sigmoid_z:.4f}")
    print(f"  Probabilidade da classe 1: {sigmoid_z:.1%}")
    
    classe = 1 if sigmoid_z >= 0.5 else 0
    print(f"  Classe predita: {classe}")


def demonstrar_funcao_custo():
    """
    Demonstra como a função de custo funciona.
    """
    print("\n" + "="*70)
    print("3. FUNÇÃO DE CUSTO (LOG LOSS)")
    print("="*70)
    
    print("\nFórmula para uma amostra:")
    print("  L = -[y*log(y_pred) + (1-y)*log(1-y_pred)]")
    
    print("\nFórmula para o dataset completo:")
    print("  J = -(1/m) * Soma de todas as amostras")
    
    print("\nIntuição:")
    print("  - Se y=1 e predizemos y_pred=1: custo baixo (bom!)")
    print("  - Se y=1 e predizemos y_pred=0: custo alto (ruim!)")
    print("  - Se y=0 e predizemos y_pred=0: custo baixo (bom!)")
    print("  - Se y=0 e predizemos y_pred=1: custo alto (ruim!)")
    
    # Calcular custos para diferentes predições
    y_pred = np.linspace(0.01, 0.99, 100)
    
    plt.figure(figsize=(12, 5))
    
    # Quando y=1
    plt.subplot(1, 2, 1)
    custo_y1 = -np.log(y_pred)
    plt.plot(y_pred, custo_y1, linewidth=3, color='blue')
    plt.xlabel('Probabilidade predita', fontsize=12)
    plt.ylabel('Custo', fontsize=12)
    plt.title('Custo quando y=1 (classe real é 1)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.axvline(x=1.0, color='green', linestyle='--', alpha=0.5, label='Predição perfeita')
    plt.legend()
    
    # Quando y=0
    plt.subplot(1, 2, 2)
    custo_y0 = -np.log(1 - y_pred)
    plt.plot(y_pred, custo_y0, linewidth=3, color='red')
    plt.xlabel('Probabilidade predita', fontsize=12)
    plt.ylabel('Custo', fontsize=12)
    plt.title('Custo quando y=0 (classe real é 0)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.axvline(x=0.0, color='green', linestyle='--', alpha=0.5, label='Predição perfeita')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Exemplos numéricos
    print("\nExemplos numéricos:")
    print(f"{'y real':<10} {'y predito':<12} {'Custo':<15}")
    print("-" * 40)
    
    exemplos = [
        (1, 0.9),
        (1, 0.5),
        (1, 0.1),
        (0, 0.1),
        (0, 0.5),
        (0, 0.9),
    ]
    
    for y_real, y_pred_val in exemplos:
        if y_real == 1:
            custo = -np.log(y_pred_val)
        else:
            custo = -np.log(1 - y_pred_val)
        print(f"{y_real:<10} {y_pred_val:<12.1f} {custo:<15.4f}")


def demonstrar_gradiente_descendente():
    """
    Demonstra como o gradiente descendente funciona.
    """
    print("\n" + "="*70)
    print("4. GRADIENTE DESCENDENTE")
    print("="*70)
    
    print("\nObjetivo: Minimizar a função de custo J(w, b)")
    print("\nAlgoritmo:")
    print("  1. Calcular predições: y_pred = sigma(w^T * x + b)")
    print("  2. Calcular erro: erro = y_pred - y")
    print("  3. Calcular gradientes:")
    print("     dw = (1/m) * X^T * erro")
    print("     db = (1/m) * soma(erro)")
    print("  4. Atualizar parâmetros:")
    print("     w = w - alpha * dw")
    print("     b = b - alpha * db")
    print("\nOnde alpha é o learning rate (taxa de aprendizado)")
    
    # Simular otimização em função simples
    print("\nSimulação: otimizando função f(w) = w^2")
    
    # Criar dados
    w_values = []
    f_values = []
    
    w = 5.0  # Ponto inicial
    alpha = 0.3  # Learning rate
    
    for i in range(20):
        w_values.append(w)
        f = w**2  # Função
        f_values.append(f)
        
        # Gradiente: df/dw = 2*w
        grad = 2 * w
        
        # Atualização
        w = w - alpha * grad
        
        if i < 5:
            print(f"  Iteração {i}: w={w_values[-1]:.4f}, f(w)={f_values[-1]:.4f}, "
                  f"grad={grad:.4f}, novo_w={w:.4f}")
    
    # Plotar
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    w_plot = np.linspace(-6, 6, 100)
    f_plot = w_plot**2
    plt.plot(w_plot, f_plot, linewidth=2, color='blue', label='f(w) = w^2')
    plt.plot(w_values, f_values, 'ro-', linewidth=2, markersize=8, label='Caminho do gradiente')
    plt.xlabel('w', fontsize=12)
    plt.ylabel('f(w)', fontsize=12)
    plt.title('Otimização via Gradiente Descendente', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(range(len(f_values)), f_values, 'go-', linewidth=2, markersize=8)
    plt.xlabel('Iteração', fontsize=12)
    plt.ylabel('f(w)', fontsize=12)
    plt.title('Convergência do Custo', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def demonstrar_exemplo_completo():
    """
    Demonstra um exemplo completo passo a passo.
    """
    print("\n" + "="*70)
    print("5. EXEMPLO COMPLETO PASSO A PASSO")
    print("="*70)
    
    # Dados simples
    print("\nDataset:")
    X = np.array([[1, 2], [2, 1], [2, 3], [3, 2]])
    y = np.array([0, 0, 1, 1])
    
    for i in range(len(X)):
        print(f"  x{i+1} = {X[i]}, y{i+1} = {y[i]}")
    
    # Inicialização
    print("\nInicialização:")
    w = np.zeros(2)
    b = 0
    alpha = 0.1
    print(f"  w = {w}, b = {b}")
    print(f"  learning_rate = {alpha}")
    
    # Primeira iteração detalhada
    print("\nPRIMEIRA ITERAÇÃO (detalhada):")
    print("-" * 70)
    
    # Forward
    print("\n1. Forward Propagation:")
    z = np.dot(X, w) + b
    y_pred = 1 / (1 + np.exp(-z))
    
    for i in range(len(X)):
        print(f"  Amostra {i+1}: z={z[i]:.4f}, sigma(z)={y_pred[i]:.4f}")
    
    # Custo
    m = len(y)
    custo = -(1/m) * np.sum(y * np.log(y_pred + 1e-15) + (1-y) * np.log(1-y_pred + 1e-15))
    print(f"\n2. Custo: J = {custo:.4f}")
    
    # Gradientes
    print("\n3. Calcular Gradientes:")
    erro = y_pred - y
    dw = (1/m) * np.dot(X.T, erro)
    db = (1/m) * np.sum(erro)
    
    print(f"  Erro = {erro}")
    print(f"  dw = {dw}")
    print(f"  db = {db:.4f}")
    
    # Atualização
    print("\n4. Atualizar Parâmetros:")
    w_novo = w - alpha * dw
    b_novo = b - alpha * db
    
    print(f"  w_antigo = {w}")
    print(f"  w_novo = w - {alpha} * {dw}")
    print(f"  w_novo = {w_novo}")
    print(f"  b_novo = {b_novo:.4f}")
    
    print("\n" + "="*70)
    print("Este processo se repete por muitas iterações até convergir!")


def menu_matematica():
    """
    Menu para explorar diferentes conceitos matemáticos.
    """
    print("\n" + "="*70)
    print("MATEMÁTICA DA REGRESSÃO LOGÍSTICA")
    print("="*70)
    print("\nEscolha um tópico para explorar:")
    print("  1 - Função Sigmoid")
    print("  2 - Combinação Linear")
    print("  3 - Função de Custo")
    print("  4 - Gradiente Descendente")
    print("  5 - Exemplo Completo Passo a Passo")
    print("  6 - TODOS os tópicos")
    print("  0 - Sair")
    print()
    
    escolha = input("Digite sua escolha: ")
    
    if escolha == "1":
        demonstrar_funcao_sigmoid()
    elif escolha == "2":
        demonstrar_combinacao_linear()
    elif escolha == "3":
        demonstrar_funcao_custo()
    elif escolha == "4":
        demonstrar_gradiente_descendente()
    elif escolha == "5":
        demonstrar_exemplo_completo()
    elif escolha == "6":
        demonstrar_funcao_sigmoid()
        input("\nPressione ENTER para continuar...")
        demonstrar_combinacao_linear()
        input("\nPressione ENTER para continuar...")
        demonstrar_funcao_custo()
        input("\nPressione ENTER para continuar...")
        demonstrar_gradiente_descendente()
        input("\nPressione ENTER para continuar...")
        demonstrar_exemplo_completo()
    elif escolha == "0":
        print("\nAté logo!")
        return False
    else:
        print("\nOpção inválida!")
    
    return True


if __name__ == "__main__":
    continuar = True
    while continuar:
        continuar = menu_matematica()
        if continuar:
            input("\nPressione ENTER para voltar ao menu...")
