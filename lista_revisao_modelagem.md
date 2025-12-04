# Lista de Revisão - Modelagem Estatística
## 4º Semestre BCC - Preparação para Prova

---

## Dataset: Preços de Imóveis nos EUA (USA House Prices)

Para esta lista, utilizaremos o dataset **"USA House Prices"** do Kaggle que contém informações sobre imóveis vendidos nos EUA (principalmente região de Seattle), incluindo:
- **price**: Preço de venda (variável dependente)
- **bedrooms**: Número de quartos
- **bathrooms**: Número de banheiros
- **sqft_living**: Área habitável em pés quadrados
- **sqft_lot**: Área do lote em pés quadrados
- **floors**: Número de andares
- **waterfront**: Vista para água (0=Não, 1=Sim)
- **view**: Qualidade da vista (0-4)
- **condition**: Condição do imóvel (1-5)
- **sqft_above**: Área acima do solo em pés quadrados
- **sqft_basement**: Área do porão em pés quadrados
- **yr_built**: Ano de construção
- **yr_renovated**: Ano de renovação (0 se nunca foi renovado)
- **date**: Data da venda
- **street**: Endereço
- **city**: Cidade
- **statezip**: Estado e CEP
- **country**: País (USA)

**Dataset do Kaggle**: https://www.kaggle.com/datasets/fratzcan/usa-house-prices

**Como baixar o dataset:**
```python
import kagglehub

# Download latest version
path = kagglehub.dataset_download("fratzcan/usa-house-prices")
print("Path to dataset files:", path)
```

---

## Questões

### **Questão 1: Carregamento e Exploração Inicial (1.0 ponto)**
Carregue o dataset de preços de imóveis e realize uma análise exploratória inicial:
- a) Mostre as primeiras 10 linhas do dataset
- b) Exiba informações sobre os tipos de dados e valores ausentes
- c) Calcule estatísticas descritivas (média, mediana, desvio padrão, mínimo, máximo) para as variáveis numéricas
- d) Identifique quantas variáveis categóricas e numéricas existem

---

### **Questão 2: Análise de Dados Faltantes e Limpeza (1.0 ponto)**
- a) Verifique se existem valores nulos no dataset e quantifique-os por coluna
- b) Caso existam valores nulos, proponha e implemente uma estratégia de tratamento (remoção ou imputação)
- c) Verifique se existem duplicatas no dataset e, se existirem, remova-as
- d) Justifique suas escolhas de tratamento de dados

---

### **Questão 3: Visualização - Distribuições (1.0 ponto)**
Crie visualizações para entender a distribuição dos dados:
- a) Plote um histograma da variável `price` (preço dos imóveis)
- b) Crie um boxplot para identificar outliers em `price`
- c) Plote a distribuição da variável `sqft_living` (área habitável) usando histograma
- d) Interprete os gráficos: os dados apresentam assimetria? Existem outliers significativos?

---

### **Questão 4: Visualização - Relações Bivariadas (1.0 ponto)**
Explore as relações entre variáveis:
- a) Crie um gráfico de dispersão (scatter plot) entre `sqft_living` e `price`
- b) Crie um gráfico de dispersão entre `bedrooms` e `price`
- c) Faça um boxplot comparando `price` entre imóveis com e sem vista para água (`waterfront`)
- d) Baseado nos gráficos, quais variáveis parecem ter relação mais forte com o preço?

---

### **Questão 5: Matriz de Correlação (1.0 ponto)**
- a) Calcule a matriz de correlação para todas as variáveis numéricas
- b) Visualize essa matriz usando um heatmap
- c) Identifique as 3 variáveis com maior correlação positiva com `price`
- d) Existe alguma multicolinearidade preocupante entre as variáveis independentes? (Ex: `sqft_living` vs `sqft_above`)

---

### **Questão 6: Regressão Linear Simples - Modelo 1 (1.5 pontos)**
Construa um modelo de regressão linear simples para prever `price` usando apenas `sqft_living` (área habitável) como variável independente:
- a) Divida os dados em conjunto de treino (80%) e teste (20%)
- b) Ajuste o modelo de regressão linear
- c) Apresente a equação da reta de regressão (y = β₀ + β₁x)
- d) Interprete os coeficientes β₀ (intercepto) e β₁ (inclinação)
- e) Calcule o R² (coeficiente de determinação) e interprete seu valor

---

### **Questão 7: Avaliação do Modelo Simples (1.0 ponto)**
Para o modelo de regressão simples da Questão 6:
- a) Calcule o RMSE (Root Mean Squared Error) no conjunto de teste
- b) Calcule o MAE (Mean Absolute Error) no conjunto de teste
- c) Plote os valores reais vs. valores preditos
- d) Plote o gráfico de resíduos e avalie se os pressupostos da regressão são atendidos

---

### **Questão 8: Regressão Linear Múltipla - Modelo Completo (1.5 pontos)**
Construa um modelo de regressão linear múltipla usando múltiplas variáveis:
- a) Selecione pelo menos 4 variáveis independentes relevantes (ex: `sqft_living`, `bedrooms`, `bathrooms`, `floors`, `waterfront`, `view`, `condition`)
- b) Prepare variáveis categóricas (se necessário, use encoding para `city` ou outras)
- c) Ajuste o modelo de regressão múltipla
- d) Apresente os coeficientes de todas as variáveis
- e) Calcule o R² ajustado e compare com o R² do modelo simples

---

### **Questão 9: Seleção e Comparação de Modelos (1.0 ponto)**
- a) Compare o desempenho (R², RMSE, MAE) do modelo simples (Questão 6) com o modelo múltiplo (Questão 8)
- b) Identifique quais variáveis no modelo múltiplo são estatisticamente significativas (p-valor < 0.05)
- c) Teste um modelo reduzido usando apenas as variáveis significativas
- d) Qual modelo você recomendaria? Justifique considerando performance e interpretabilidade

---

### **Questão 10: Predição e Validação (1.0 ponto)**
Usando seu melhor modelo da Questão 9:
- a) Faça predições para 3 novos imóveis (você pode criar dados fictícios mas realistas)
- b) Calcule o intervalo de confiança de 95% para uma dessas predições
- c) Analise os resíduos: plote resíduos vs. valores preditos e um Q-Q plot
- d) Com base na análise de resíduos, os pressupostos da regressão linear são atendidos? (normalidade, homocedasticidade, independência)

---

## Critérios de Avaliação

- **Código**: clareza, organização e boas práticas
- **Visualizações**: qualidade, legibilidade e adequação
- **Interpretação**: capacidade de extrair insights dos resultados
- **Fundamentação**: uso correto dos conceitos estatísticos
- **Documentação**: comentários e explicações claras

---

## Bibliotecas Recomendadas (Python)

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
```

---

## Dicas de Estudo

1. **Análise Exploratória**: Sempre comece entendendo seus dados antes de modelar
2. **Visualização**: Gráficos revelam padrões que estatísticas descritivas podem ocultar
3. **Pressupostos**: Regressão linear requer normalidade dos resíduos, homocedasticidade e independência
4. **Multicolinearidade**: Cuidado com variáveis independentes altamente correlacionadas
5. **Interpretação**: R² não é tudo - analise os coeficientes e sua significância estatística
6. **Validação**: Sempre avalie seu modelo em dados não vistos (conjunto de teste)

---

**Boa sorte nos estudos!** 📊📈

*Prof. Modelagem Estatística - BCC 4º Semestre*
