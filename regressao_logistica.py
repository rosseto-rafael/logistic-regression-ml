"""
Implementação Didática de Regressão Logística
==============================================

A Regressão Logística é um algoritmo de classificação usado para prever 
a probabilidade de uma instância pertencer a uma determinada classe.

Autor: Implementação educacional
"""

import numpy as np
import matplotlib.pyplot as plt


class RegressaoLogistica:
    """
    Implementação didática da Regressão Logística.
    
    A regressão logística usa a função sigmoid para transformar uma 
    combinação linear de features em uma probabilidade entre 0 e 1.
    
    Atributos:
        learning_rate (float): Taxa de aprendizado para o gradiente descendente
        n_iterations (int): Número de iterações do treinamento
        weights (np.array): Pesos do modelo (coeficientes)
        bias (float): Termo de viés (intercepto)
        custos (list): Histórico do custo durante o treinamento
    """
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        """
        Inicializa o modelo de Regressão Logística.
        
        Args:
            learning_rate: Taxa de aprendizado (padrão: 0.01)
            n_iterations: Número de iterações do treinamento (padrão: 1000)
        """
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.custos = []
    
    def sigmoid(self, z):
        """
        Função Sigmoid (Logística).
        
        Transforma qualquer valor real em um valor entre 0 e 1.
        Fórmula: σ(z) = 1 / (1 + e^(-z))
        
        Args:
            z: Valor ou array de valores
            
        Returns:
            Valor(es) transformado(s) entre 0 e 1
        """
        # Clipping para evitar overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def calcular_custo(self, y_true, y_pred):
        """
        Calcula a função de custo (Log Loss ou Entropia Cruzada).
        
        A função de custo mede o quão bem o modelo está performando.
        Quanto menor o custo, melhor o modelo.
        
        Fórmula: J = -(1/m) * Σ[y*log(ŷ) + (1-y)*log(1-ŷ)]
        
        Args:
            y_true: Valores reais (0 ou 1)
            y_pred: Probabilidades preditas (entre 0 e 1)
            
        Returns:
            Valor do custo
        """
        m = len(y_true)
        # Adiciona pequeno valor epsilon para evitar log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        custo = -1/m * np.sum(
            y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
        )
        return custo
    
    def fit(self, X, y, verbose=True):
        """
        Treina o modelo usando Gradiente Descendente.
        
        O algoritmo ajusta iterativamente os pesos e o bias para 
        minimizar a função de custo.
        
        Passos do algoritmo:
        1. Inicializar pesos e bias
        2. Para cada iteração:
            a. Calcular predições (forward propagation)
            b. Calcular gradientes (backward propagation)
            c. Atualizar pesos e bias
            d. Calcular e armazenar custo
        
        Args:
            X: Dados de treinamento (n_samples, n_features)
            y: Rótulos (0 ou 1)
            verbose: Se True, imprime o progresso do treinamento
        """
        # Número de amostras e features
        n_samples, n_features = X.shape
        
        # 1. Inicializar pesos com zeros e bias com zero
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # 2. Gradiente Descendente
        for i in range(self.n_iterations):
            # 2a. Forward Propagation
            # Calcula z = w^T * x + b
            z = np.dot(X, self.weights) + self.bias
            # Aplica função sigmoid para obter probabilidades
            y_pred = self.sigmoid(z)
            
            # 2b. Backward Propagation - Calcula gradientes
            # Erro = predição - valor real
            erro = y_pred - y
            
            # Gradientes
            dw = (1/n_samples) * np.dot(X.T, erro)  # Gradiente dos pesos
            db = (1/n_samples) * np.sum(erro)        # Gradiente do bias
            
            # 2c. Atualizar parâmetros
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # 2d. Calcular e armazenar custo
            custo = self.calcular_custo(y, y_pred)
            self.custos.append(custo)
            
            # Imprimir progresso
            if verbose and i % 100 == 0:
                print(f"Iteração {i:4d} | Custo: {custo:.6f}")
        
        if verbose:
            print(f"\nTreinamento concluído!")
            print(f"Custo final: {self.custos[-1]:.6f}")
    
    def predict_proba(self, X):
        """
        Calcula as probabilidades de pertencer à classe positiva.
        
        Args:
            X: Dados para predição (n_samples, n_features)
            
        Returns:
            Array de probabilidades entre 0 e 1
        """
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)
    
    def predict(self, X, threshold=0.5):
        """
        Faz predições de classe (0 ou 1).
        
        Args:
            X: Dados para predição (n_samples, n_features)
            threshold: Limiar de decisão (padrão: 0.5)
            
        Returns:
            Array de predições (0 ou 1)
        """
        probabilidades = self.predict_proba(X)
        return (probabilidades >= threshold).astype(int)
    
    def score(self, X, y):
        """
        Calcula a acurácia do modelo.
        
        Args:
            X: Dados de teste
            y: Rótulos verdadeiros
            
        Returns:
            Acurácia (proporção de acertos)
        """
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
    
    def plot_custo(self):
        """
        Plota a evolução do custo durante o treinamento.
        
        Útil para verificar se o modelo está convergindo corretamente.
        """
        plt.figure(figsize=(10, 6))
        plt.plot(self.custos, linewidth=2)
        plt.xlabel('Iteração', fontsize=12)
        plt.ylabel('Custo (Log Loss)', fontsize=12)
        plt.title('Evolução do Custo Durante o Treinamento', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_fronteira_decisao(self, X, y, title="Fronteira de Decisão"):
        """
        Plota a fronteira de decisão para dados 2D.
        
        Funciona apenas para dados com 2 features.
        
        Args:
            X: Dados (n_samples, 2)
            y: Rótulos (0 ou 1)
            title: Título do gráfico
        """
        if X.shape[1] != 2:
            print("Este método funciona apenas para dados com 2 features!")
            return
        
        plt.figure(figsize=(10, 6))
        
        # Criar grid de pontos
        x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx1, xx2 = np.meshgrid(
            np.linspace(x1_min, x1_max, 100),
            np.linspace(x2_min, x2_max, 100)
        )
        
        # Fazer predições para todo o grid
        Z = self.predict(np.c_[xx1.ravel(), xx2.ravel()])
        Z = Z.reshape(xx1.shape)
        
        # Plotar contorno
        plt.contourf(xx1, xx2, Z, alpha=0.3, cmap='RdYlBu', levels=1)
        plt.contour(xx1, xx2, Z, colors='black', linewidths=2, levels=[0.5])
        
        # Plotar pontos de dados
        scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', 
                             edgecolors='black', s=100, linewidth=1.5)
        
        plt.xlabel('Feature 1', fontsize=12)
        plt.ylabel('Feature 2', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.colorbar(scatter, label='Classe')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def gerar_dados_exemplo(n_samples=100, random_state=42):
    """
    Gera dados sintéticos para demonstração.
    
    Cria duas classes linearmente separáveis com algum ruído.
    
    Args:
        n_samples: Número de amostras por classe
        random_state: Seed para reprodutibilidade
        
    Returns:
        X: Features (n_samples*2, 2)
        y: Rótulos (n_samples*2,)
    """
    np.random.seed(random_state)
    
    # Classe 0 (valores menores)
    X0 = np.random.randn(n_samples, 2) + np.array([-2, -2])
    y0 = np.zeros(n_samples)
    
    # Classe 1 (valores maiores)
    X1 = np.random.randn(n_samples, 2) + np.array([2, 2])
    y1 = np.ones(n_samples)
    
    # Combinar
    X = np.vstack([X0, X1])
    y = np.concatenate([y0, y1])
    
    # Embaralhar
    indices = np.random.permutation(len(y))
    X = X[indices]
    y = y[indices]
    
    return X, y


if __name__ == "__main__":
    print("=" * 70)
    print("DEMONSTRAÇÃO: REGRESSÃO LOGÍSTICA")
    print("=" * 70)
    print()
    
    # 1. Gerar dados de exemplo
    print("1. Gerando dados sintéticos...")
    X, y = gerar_dados_exemplo(n_samples=100)
    print(f"   Dataset: {X.shape[0]} amostras, {X.shape[1]} features")
    print(f"   Classes: {np.unique(y)}")
    print()
    
    # 2. Dividir em treino e teste
    print("2. Dividindo em treino (80%) e teste (20%)...")
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    print(f"   Treino: {len(X_train)} amostras")
    print(f"   Teste: {len(X_test)} amostras")
    print()
    
    # 3. Criar e treinar o modelo
    print("3. Treinando o modelo...")
    print("-" * 70)
    modelo = RegressaoLogistica(learning_rate=0.1, n_iterations=1000)
    modelo.fit(X_train, y_train, verbose=True)
    print("-" * 70)
    print()
    
    # 4. Avaliar o modelo
    print("4. Avaliando o modelo...")
    acuracia_treino = modelo.score(X_train, y_train)
    acuracia_teste = modelo.score(X_test, y_test)
    print(f"   Acurácia no treino: {acuracia_treino:.2%}")
    print(f"   Acurácia no teste: {acuracia_teste:.2%}")
    print()
    
    # 5. Fazer algumas predições
    print("5. Exemplos de predições:")
    print("-" * 70)
    for i in range(min(5, len(X_test))):
        proba = modelo.predict_proba(X_test[i:i+1])[0]
        pred = modelo.predict(X_test[i:i+1])[0]
        real = y_test[i]
        print(f"   Amostra {i+1}: Features={X_test[i]} | "
              f"Prob={proba:.3f} | Pred={pred} | Real={int(real)}")
    print("-" * 70)
    print()
    
    # 6. Visualizações
    print("6. Gerando visualizações...")
    print("   (Feche as janelas para continuar)")
    
    # Plotar evolução do custo
    modelo.plot_custo()
    
    # Plotar fronteira de decisão
    modelo.plot_fronteira_decisao(X_train, y_train, 
                                   title="Fronteira de Decisão (Dados de Treino)")
    
    print()
    print("=" * 70)
    print("DEMONSTRAÇÃO CONCLUÍDA!")
    print("=" * 70)
