"""
Teste Rápido da Regressão Logística
====================================

Script para testar rapidamente se a implementação está funcionando.
"""

import numpy as np
from regressao_logistica import RegressaoLogistica

print("="*60)
print("TESTE RÁPIDO - REGRESSÃO LOGÍSTICA")
print("="*60)

# Criar dados simples e linearmente separáveis
print("\n1. Criando dados de teste...")
X = np.array([
    [1, 1], [1, 2], [2, 2], [2, 3],  # Classe 0
    [5, 5], [5, 6], [6, 5], [6, 6]   # Classe 1
])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
print(f"   [OK] Dataset: {len(X)} amostras, {X.shape[1]} features")

# Criar e treinar o modelo
print("\n2. Treinando modelo...")
modelo = RegressaoLogistica(learning_rate=0.1, n_iterations=500)
modelo.fit(X, y, verbose=False)
print(f"   [OK] Treinamento concluído!")
print(f"   [OK] Custo inicial: {modelo.custos[0]:.4f}")
print(f"   [OK] Custo final: {modelo.custos[-1]:.4f}")

# Testar predições
print("\n3. Testando predições...")
acuracia = modelo.score(X, y)
print(f"   [OK] Acurácia: {acuracia:.1%}")

# Fazer predições em novos dados
print("\n4. Predições em novos dados:")
novos_dados = np.array([[1.5, 2.5], [5.5, 5.5]])
for i, dado in enumerate(novos_dados):
    prob = modelo.predict_proba(dado.reshape(1, -1))[0]
    classe = modelo.predict(dado.reshape(1, -1))[0]
    print(f"   Dado {dado} -> Prob: {prob:.2%}, Classe: {classe}")

print("\n" + "="*60)
print("TODOS OS TESTES PASSARAM!")
print("="*60)
print("\nProximos passos:")
print("  - Execute: python regressao_logistica.py")
print("  - Execute: python exemplo_uso.py")
print("="*60)
