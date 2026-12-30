# Detecção de anomalias em transações com cartão de crédito

Projeto de classificação em Python para identificar transações fraudulentas em um cenário fortemente desbalanceado, priorizando métricas da classe de fraude, ajuste de limiar e explicabilidade com SHAP.

## 1. O problema: desbalanceamento
A base utilizada reúne transações reais anonimizadas por PCA (`V1` a `V28`), além de `Time`, `Amount` e `Class` (`0` = normal, `1` = fraude). Cerca de **99,8%** das operações são normais e apenas **0,17%** são fraudes.

Nesse cenário, a **acurácia engana**: um modelo que classificasse tudo como normal teria acurácia altíssima, mas deixaria passar todas as fraudes. Por isso, a avaliação foca na classe **Fraude**:
- **Recall:** entre todas as fraudes reais, quantas o modelo conseguiu detectar;
- **Precisão:** entre os alertas disparados, quantos eram realmente fraude;
- **F1-Score:** equilíbrio entre precisão e recall;
- **Curva Precisão-Recall (PR-AUC):** mais informativa que a curva ROC em bases muito desbalanceadas.

## 2. Preparação dos dados
- Leitura direta pela URL pública oficial via `pd.read_csv` (o CSV não foi incluído no repositório por ultrapassar o limite de 100 MB do GitHub).
- Verificação inicial de dimensões, proporção de classes, valores nulos e linhas duplicadas.
- Criação de `Amount_log` com `np.log1p` e remoção da coluna `Amount` original para reduzir a assimetria dos valores.
- Separação entre treino e teste (80/20) com `stratify=y` para preservar a proporção de fraudes (no teste: **56.864** normais e **98** fraudes, totalizando **56.962** transações).
- Padronização com `StandardScaler` encapsulada dentro de um `Pipeline`, evitando vazamento de dados (`data leakage`) entre treino e teste.

## 3. Comparação entre modelos (limiar padrão 0,5)

| Modelo | Precision (Fraude) | Recall (Fraude) | F1 (Fraude) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (Baseline) | 0.0603 | 0.9184 | 0.1131 | 0.9711 | 0.7113 |
| Random Forest (`class_weight='balanced'`, 300 árvores) | 0.8941 | 0.7755 | 0.8306 | 0.9711 | 0.8463 |
| XGBoost (`scale_pos_weight`, `tree_method='hist'`) | 0.8632 | 0.8367 | 0.8497 | 0.9679 | 0.8738 |

A **Regressão Logística** obteve o maior recall (**0,9184**), mas com precisão de apenas **0,0603** (cerca de **94%** dos alertas seriam falsos positivos, derrubando o F1 para **0,1131**), enquanto o **Random Forest** liderou em precisão (**0,8941**), porém com menor recall (**0,7755**). O **XGBoost** entregou o melhor desempenho geral no limiar padrão de 0,5, liderando em **PR-AUC (0,8738)** e **F1 (0,8497)** ao detectar mais fraudes que o Random Forest (**0,8367** vs. **0,7755**) sem sacrificar de forma drástica a precisão (**0,8632**).

Vale notar que a Regressão Logística empatou com o Random Forest em **ROC-AUC (0,9711)** — acima do XGBoost (**0,9679**), apesar da **PR-AUC muito menor (0,7113)**, evidenciando na prática por que a curva Precisão-Recall é mais confiável nesse cenário desbalanceado.

Seguindo a proposta do desafio, o **Random Forest**, que apresentou a maior precisão inicial (**0,8941**), foi levado ao `Pipeline` com `GridSearchCV`, ajuste de limiar e análise SHAP para verificar o quanto o seu recall poderia avançar sem perder controle sobre os falsos positivos.

## 4. Limiar de decisão, hiperparâmetros e explicabilidade (SHAP)

### Ajuste de limiar (Random Forest inicial, antes do `GridSearchCV`)

| Limiar | Precision (Fraude) | Recall (Fraude) | F1 (Fraude) | Transações alertadas |
| :---: | :---: | :---: | :---: | :---: |
| 0.5 | 0.8941 | 0.7755 | 0.8306 | 85 |
| 0.3 | 0.7757 | 0.8469 | 0.8098 | 107 |
| 0.2 | 0.7131 | 0.8878 | 0.7909 | 122 |

Ao reduzir o limiar de **0,5** para **0,3**, o recall subiu de **0,7755** para **0,8469** (+7,14 p.p., passando de **76** para **83** fraudes detectadas), com **22 alertas adicionais** (de 85 para 107) e queda de precisão de **0,8941** para **0,7757** — ainda mantendo uma taxa de acerto bem acima do baseline logístico. Em **0,2**, o recall chegou a **0,8878** (**87/98** fraudes), mas com aumento proporcional maior de alarmes falsos (122 alertas e F1 de **0,7909**). Assim, **0,3** foi adotado como concessão entre capturar mais fraudes e evitar uma sobrecarga de alertas.

### Validação cruzada (`GridSearchCV`)
Executada com `StratifiedKFold(n_splits=3)` (4 combinações) dentro do `Pipeline`, rastreando `recall`, `precision`, `f1` e `pr_auc`, com seleção final pelo recall (`refit="recall"`).
- **Melhores hiperparâmetros selecionados (critério recall):** `n_estimators=100`, `max_depth=8`, `min_samples_leaf=1`.

| max_depth | min_samples_leaf | Recall CV | Precision CV | F1 CV | PR-AUC CV |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 1 | 0.8046 | 0.8363 | 0.8192 | 0.8073 |
| 8 | 3 | 0.8046 | 0.8420 | 0.8222 | 0.8102 |
| 12 | 3 | 0.7818 | 0.8988 | 0.8356 | 0.8284 |
| 12 | 1 | 0.7792 | 0.8878 | 0.8293 | 0.8220 |

As duas combinações com `max_depth=8` empataram em recall (`0,8046`), e o `GridSearchCV` reteve o primeiro candidato (`min_samples_leaf=1`), embora `min_samples_leaf=3` tenha apresentado leve vantagem em precisão, F1 e PR-AUC. Já `max_depth=12` e `min_samples_leaf=3` liderou em **F1 (0,8356)**, **PR-AUC (0,8284)** e **precisão (0,8988)** na validação cruzada.

No conjunto de teste (`best_rf` com limiar **0,3**), o modelo atingiu recall de **0,8878** (`87/98` fraudes detectadas, `11` não detectadas), precisão de **0,3199** (`185` falsos positivos em `272` alertas — cerca de **68%** de alarmes falsos) e F1 de **0,4703**, mesmo mantendo acurácia global de **0,9966**.

**Lição prática:** embora otimizar apenas o recall tenha selecionado árvores mais rasas (`max_depth=8`), a combinação com `class_weight='balanced'` e limiar **0,3** inflou os falsos positivos em comparação ao Random Forest inicial (`max_depth=16`, 300 árvores), que atingiu o mesmo recall (**0,8878**) no limiar **0,2** com apenas **35** falsos positivos. Em produção, a escolha mais equilibrada recairia sobre o **XGBoost** (PR-AUC **0,8738**, F1 **0,8497**) ou o **Random Forest mais profundo**, ajustando o limiar conforme o custo operacional de cada alerta falso.

### Explicabilidade (Importância das Variáveis e SHAP)
A análise foi feita no Random Forest ajustado (`best_rf`) usando todas as **98** fraudes do teste somadas a uma amostra de **2.000** transações normais (com valores padronizados pelo `StandardScaler`):
- **Principais variáveis:** tanto a importância nativa do Random Forest quanto o SHAP destacaram o mesmo grupo no topo — **V14**, **V10**, **V4**, **V12** e **V17**, seguidas por **V3**, **V11** e **V16**. A variável `Amount_log` apareceu apenas na 17ª posição no SHAP, com impacto próximo de zero, mostrando que os padrões anonimizados via PCA pesaram bem mais que o valor da transação isolado.
- **Direção do impacto (SHAP `summary_plot`):** valores padronizados **baixos** (negativos) em **V14**, **V12**, **V10**, **V3** e **V16**, assim como os menores valores de **V17**, empurram a previsão fortemente para **fraude**. Em **V4** e **V11**, ocorre o oposto: valores **altos** (positivos) empurram para **fraude**.
- **Análise individual (`waterfall`):** para a fraude analisada no teste, a previsão saiu do valor base `E[f(X)] = 0.5` (efeito do `class_weight='balanced'` no treino) até **`f(x) = 0.999`**. Todas as 9 principais variáveis puxaram para fraude: **V14 = -6.458** (`+0.14`), **V10 = -4.493** (`+0.09`), **V12 = -4.706** (`+0.07`), **V17 = -7.743** (`+0.07`), **V4 = 1.642** (`+0.05`), **V16 = -5.546** (`+0.03`), **V11 = 2.213** (`+0.03`), **V3 = -1.881** (`+0.03`) e **V7 = -2.475** (`+0.01`), enquanto as demais 21 variáveis somaram **`-0.01`**.

## 5. O que mudou em relação à abordagem da expert
- O `StandardScaler` foi encapsulado estritamente dentro do `Pipeline` após o `train_test_split`, evitando vazamento de estatísticas do conjunto de teste para o treino.
- O Random Forest foi levado para dentro do `Pipeline` com `GridSearchCV` de **3 folds** e **rastreamento múltiplo de métricas** (`recall`, `precision`, `f1` e `pr_auc`), revelando o impacto real de selecionar apenas pelo recall.
- Comparação sistemática entre limiares (`0.5`, `0.3` e `0.2`) no Random Forest inicial e linha de baseline adicionada à Curva Precisão-Recall.
- Amostra ampliada no SHAP (todas as fraudes do teste + 2.000 transações normais) e explicação conjunta com gráfico global (`summary_plot`) e individual (`waterfall`).

## Como executar
1. Abra `deteccao_fraude_cartao.ipynb` no Google Colab.
2. Execute todas as células na ordem (**Ambiente de execução → Executar tudo**). A base é carregada em memória diretamente pela URL oficial.
