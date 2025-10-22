# Regressão Logística - Implementação Didática

Uma implementação educacional completa do algoritmo de **Regressão Logística** em Python, com explicações detalhadas e exemplos práticos.

## 📚 O que é Regressão Logística?

A **Regressão Logística** é um algoritmo de **classificação** (não de regressão, apesar do nome!) usado para prever a probabilidade de uma instância pertencer a uma determinada classe.

### Conceitos Principais

1. **Função Sigmoid (Logística)**
   ```
   σ(z) = 1 / (1 + e^(-z))
   ```
   - Transforma qualquer valor real em uma probabilidade entre 0 e 1

2. **Combinação Linear**
   ```
   z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
   ```
   - w: pesos (importância das features)
   - b: bias (intercepto)
   - x: valores das features

3. **Função de Custo (Log Loss)**
   ```
   J = -(1/m) * Σ[y*log(ŷ) + (1-y)*log(1-ŷ)]
   ```
   - Mede o quão bem o modelo está performando
   - Quanto menor, melhor

4. **Gradiente Descendente**
   - Algoritmo de otimização para encontrar os melhores pesos
   - Atualiza iterativamente os parâmetros na direção que minimiza o custo

## 🚀 Como Usar

### Instalação das Dependências

```bash
pip install -r requirements.txt
```

### Exemplo Básico

```python
from regressao_logistica import RegressaoLogistica
import numpy as np

# Criar dados
X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
y = np.array([0, 0, 1, 1])

# Treinar modelo
modelo = RegressaoLogistica(learning_rate=0.1, n_iterations=1000)
modelo.fit(X, y)

# Fazer predições
novo_dado = np.array([[2.5, 3.5]])
probabilidade = modelo.predict_proba(novo_dado)
classe = modelo.predict(novo_dado)

print(f"Probabilidade: {probabilidade[0]:.2%}")
print(f"Classe: {classe[0]}")
```

### Executar Demonstração Completa

```bash
python regressao_logistica.py
```

### Executar Exemplos Interativos

```bash
python exemplo_uso.py
```

### Explorar a Matemática Detalhadamente

```bash
python matematica_explicada.py
```

### Teste Rápido

```bash
python teste_rapido.py
```

## 📁 Estrutura dos Arquivos

- **`regressao_logistica.py`**: Implementação principal da classe `RegressaoLogistica`
  - Função sigmoid
  - Cálculo do custo (log loss)
  - Gradiente descendente
  - Métodos de predição
  - Visualizações (gráficos)

- **`exemplo_uso.py`**: Diversos exemplos práticos
  - Uso básico
  - Comparação de taxas de aprendizado
  - Impacto do threshold de decisão
  - Aplicação em diagnóstico médico
  - Visualização da matemática

- **`matematica_explicada.py`**: Explicações matemáticas detalhadas
  - Visualização da função sigmoid
  - Como funciona a combinação linear
  - Entendendo a função de custo
  - Demonstração do gradiente descendente
  - Exemplo completo passo a passo

- **`teste_rapido.py`**: Teste rápido para verificar instalação

- **`requirements.txt`**: Dependências necessárias

## 🎯 Funcionalidades

### Classe RegressaoLogistica

#### Parâmetros do Construtor
- `learning_rate` (float): Taxa de aprendizado (padrão: 0.01)
- `n_iterations` (int): Número de iterações do treinamento (padrão: 1000)

#### Métodos Principais

1. **`fit(X, y, verbose=True)`**
   - Treina o modelo usando gradiente descendente
   - `X`: dados de treinamento (matriz n_samples × n_features)
   - `y`: rótulos (0 ou 1)
   - `verbose`: se True, imprime progresso

2. **`predict_proba(X)`**
   - Retorna probabilidades de pertencer à classe 1
   - Valores entre 0 e 1

3. **`predict(X, threshold=0.5)`**
   - Retorna predições de classe (0 ou 1)
   - `threshold`: limiar de decisão (padrão: 0.5)

4. **`score(X, y)`**
   - Calcula a acurácia do modelo
   - Retorna proporção de acertos

5. **`plot_custo()`**
   - Plota a evolução do custo durante o treinamento
   - Útil para verificar convergência

6. **`plot_fronteira_decisao(X, y)`**
   - Plota a fronteira de decisão (apenas para 2 features)
   - Visualiza como o modelo separa as classes

## 📊 Exemplos de Uso

### Exemplo 1: Diagnóstico Médico

```python
# Simular dados de pacientes
# Feature 1: Nível de glicose
# Feature 2: Pressão arterial

X_train = np.array([[90, 120], [95, 125], [140, 145], [150, 150]])
y_train = np.array([0, 0, 1, 1])  # 0: saudável, 1: diabetes

# Treinar
modelo = RegressaoLogistica(learning_rate=0.01, n_iterations=1000)
modelo.fit(X_train, y_train)

# Diagnosticar novo paciente
novo_paciente = np.array([[130, 135]])
risco = modelo.predict_proba(novo_paciente)[0]
print(f"Risco de diabetes: {risco:.1%}")
```

### Exemplo 2: Análise de Taxa de Aprendizado

```python
# Testar diferentes learning rates
for lr in [0.001, 0.01, 0.1, 1.0]:
    modelo = RegressaoLogistica(learning_rate=lr, n_iterations=500)
    modelo.fit(X, y, verbose=False)
    print(f"LR={lr}: Custo final={modelo.custos[-1]:.4f}")
```

## 🔍 Interpretação dos Resultados

### Probabilidades
- **< 0.5**: Provavelmente classe 0
- **= 0.5**: Fronteira de decisão
- **> 0.5**: Provavelmente classe 1

### Acurácia
- Proporção de predições corretas
- Varia de 0 (0%) a 1 (100%)

### Custo (Log Loss)
- Sempre positivo
- Quanto menor, melhor
- Deve diminuir durante o treinamento

## 🎓 Conceitos Importantes

### 1. Taxa de Aprendizado (Learning Rate)
- **Muito pequena**: Convergência lenta
- **Muito grande**: Pode não convergir (oscila)
- **Ideal**: Convergência rápida e estável
- Valores típicos: 0.001 a 0.1

### 2. Número de Iterações
- Mais iterações → mais tempo de treinamento
- Poucas iterações → modelo pode não convergir
- Observar o gráfico de custo para decidir

### 3. Threshold de Decisão
- Padrão: 0.5
- Aumentar → Mais conservador (menos falsos positivos)
- Diminuir → Mais sensível (menos falsos negativos)

### 4. Overfitting e Underfitting
- **Overfitting**: Acurácia alta no treino, baixa no teste
  - Solução: Mais dados, regularização
- **Underfitting**: Acurácia baixa em ambos
  - Solução: Mais features, mais iterações

## 🔬 Matemática Detalhada

### Forward Propagation
```
1. z = Xw + b           (combinação linear)
2. ŷ = σ(z)             (aplicar sigmoid)
```

### Backward Propagation
```
1. erro = ŷ - y
2. dw = (1/m) * X^T * erro
3. db = (1/m) * Σ(erro)
```

### Atualização dos Parâmetros
```
w = w - α * dw
b = b - α * db
```
onde α é o learning rate.

## 📈 Vantagens da Regressão Logística

✅ Simples e eficiente  
✅ Interpretável (pesos indicam importância)  
✅ Fornece probabilidades  
✅ Funciona bem com dados linearmente separáveis  
✅ Baixo custo computacional  

## ⚠️ Limitações

❌ Assume relação linear entre features e log-odds  
❌ Sensível a outliers  
❌ Pode não funcionar bem com dados não-linearmente separáveis  
❌ Requer normalização de features em escalas diferentes  

## 🎯 Quando Usar Regressão Logística?

- **Classificação binária** (duas classes)
- Quando você precisa de **probabilidades** (não apenas classes)
- Dados **linearmente separáveis** ou aproximadamente
- Quando **interpretabilidade** é importante
- Como **baseline** antes de tentar modelos mais complexos

## 🌟 Extensões Possíveis

1. **Regularização** (L1/L2) para evitar overfitting
2. **Normalização** de features
3. **Regressão Logística Multinomial** (múltiplas classes)
4. **Validação cruzada** para melhor avaliação
5. **Curva ROC** para análise de performance
6. **Feature engineering** para capturar não-linearidades

## 📚 Referências

- Bishop, C. M. (2006). Pattern Recognition and Machine Learning
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning
- Murphy, K. P. (2012). Machine Learning: A Probabilistic Perspective

## 👨‍💻 Autor

Implementação educacional criada para fins didáticos.

## 📄 Licença

Este código é livre para uso educacional.

---

**Dica**: Comece executando `python exemplo_uso.py` e explore os diferentes exemplos interativos! 🚀
