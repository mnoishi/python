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
import kagglehub
import os

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

path = kagglehub.dataset_download("fratzcan/usa-house-prices")
print("Path to dataset files:", path)

files_in_path = os.listdir(path)
print("Arquivos disponíveis:", files_in_path)

csv_file = [f for f in files_in_path if f.endswith('.csv')][0]
df = pd.read_csv(os.path.join(path, csv_file))

print(f"\nDataset carregado: {df.shape[0]} linhas x {df.shape[1]} colunas")

print("\n" + "="*80)
print("QUESTÃO 1: Exploração Inicial")
print("="*80)
print("\nPrimeiras 10 linhas:")
print(df.head(10))
print("\nInformações:")
print(df.info())
print("\nEstatísticas:")
print(df.describe())

numeric_vars = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_vars = df.select_dtypes(include=['object']).columns.tolist()
print(f"\nVariáveis numéricas ({len(numeric_vars)}): {numeric_vars}")
print(f"Variáveis categóricas ({len(categorical_vars)}): {categorical_vars}")

if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])

print("\n" + "="*80)
print("QUESTÃO 2: Dados Faltantes e Limpeza")
print("="*80)
null_counts = df.isnull().sum()
print("\nValores nulos:")
print(null_counts[null_counts > 0] if null_counts.sum() > 0 else "Nenhum valor nulo encontrado!")

print(f"\nDuplicatas: {df.duplicated().sum()}")
if df.duplicated().sum() > 0:
    df = df.drop_duplicates()
    print("Duplicatas removidas!")

print("\n" + "="*80)
print("QUESTÃO 3: Visualização de Distribuições")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].hist(df['price'], bins=30, edgecolor='black', alpha=0.7)
axes[0, 0].set_xlabel('Preço (USD)')
axes[0, 0].set_ylabel('Frequência')
axes[0, 0].set_title('Distribuição do Preço dos Imóveis')

axes[0, 1].boxplot(df['price'])
axes[0, 1].set_ylabel('Preço (USD)')
axes[0, 1].set_title('Boxplot - Identificação de Outliers no Preço')

axes[1, 0].hist(df['sqft_living'], bins=30, edgecolor='black', alpha=0.7, color='green')
axes[1, 0].set_xlabel('Área Habitável (sqft)')
axes[1, 0].set_ylabel('Frequência')
axes[1, 0].set_title('Distribuição da Área Habitável dos Imóveis')

axes[1, 1].axis('off')
axes[1, 1].text(0.1, 0.5, "Interpretação:\n\n• Price: [Analisar assimetria e outliers]\n• Area: [Analisar distribuição]\n• Outliers: [Comentar sobre valores extremos]", fontsize=12, verticalalignment='center')

plt.tight_layout()
plt.savefig('questao3_distribuicoes.png', dpi=300, bbox_inches='tight')
print("\nGráfico salvo: questao3_distribuicoes.png")

print("\n" + "="*80)
print("QUESTÃO 4: Relações Bivariadas")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].scatter(df['sqft_living'], df['price'], alpha=0.5)
axes[0, 0].set_xlabel('Área Habitável (sqft)')
axes[0, 0].set_ylabel('Preço (USD)')
axes[0, 0].set_title('Relação: Área Habitável vs Preço')

axes[0, 1].scatter(df['bedrooms'], df['price'], alpha=0.5, color='green')
axes[0, 1].set_xlabel('Número de Quartos')
axes[0, 1].set_ylabel('Preço (USD)')
axes[0, 1].set_title('Relação: Quartos vs Preço')

if 'waterfront' in df.columns:
    df.boxplot(column='price', by='waterfront', ax=axes[1, 0])
    axes[1, 0].set_xlabel('Vista para Água (0=Não, 1=Sim)')
    axes[1, 0].set_ylabel('Preço (USD)')
    axes[1, 0].set_title('Preço por Vista para Água')
    plt.sca(axes[1, 0])
    plt.xticks(rotation=0)

axes[1, 1].axis('off')
axes[1, 1].text(0.1, 0.5, "Análise das Relações:\n\n• Área: [Comentar sobre a relação]\n• Quartos: [Comentar sobre a relação]\n• Waterfront: [Comentar sobre diferenças]\n• Conclusão: [Variável com maior influência]", fontsize=12, verticalalignment='center')

plt.tight_layout()
plt.savefig('questao4_relacoes.png', dpi=300, bbox_inches='tight')
print("\nGráfico salvo: questao4_relacoes.png")

print("\n" + "="*80)
print("QUESTÃO 5: Matriz de Correlação")
print("="*80)

numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True, linewidths=1)
plt.title('Matriz de Correlação - Variáveis Numéricas')
plt.tight_layout()
plt.savefig('questao5_correlacao.png', dpi=300, bbox_inches='tight')
print("\nGráfico salvo: questao5_correlacao.png")

price_corr = correlation_matrix['price'].sort_values(ascending=False)
print("\nTop 3 variáveis correlacionadas com Price:")
print(price_corr[1:4])

print("\nPares de variáveis com alta correlação (|r| > 0.7):")
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        if abs(correlation_matrix.iloc[i, j]) > 0.7:
            print(f"  {correlation_matrix.columns[i]} <-> {correlation_matrix.columns[j]}: {correlation_matrix.iloc[i, j]:.3f}")

print("\n" + "="*80)
print("QUESTÃO 6: Regressão Linear Simples")
print("="*80)

X_simple = df[['sqft_living']]
y = df['price']
X_train_simple, X_test_simple, y_train, y_test = train_test_split(X_simple, y, test_size=0.2, random_state=42)
print(f"\nDivisão: {len(X_train_simple)} treino, {len(X_test_simple)} teste")

modelo_simples = LinearRegression()
modelo_simples.fit(X_train_simple, y_train)

beta_0 = modelo_simples.intercept_
beta_1 = modelo_simples.coef_[0]
print(f"\nEquação: Price = {beta_0:.2f} + {beta_1:.2f} × sqft_living")
print(f"β₀ = {beta_0:.2f} | β₁ = {beta_1:.2f}")

y_pred_train_simple = modelo_simples.predict(X_train_simple)
r2_train_simple = r2_score(y_train, y_pred_train_simple)
print(f"R² (treino) = {r2_train_simple:.4f}")

print("\n" + "="*80)
print("QUESTÃO 7: Avaliação do Modelo Simples")
print("="*80)

y_pred_simple = modelo_simples.predict(X_test_simple)
rmse_simple = np.sqrt(mean_squared_error(y_test, y_pred_simple))
mae_simple = mean_absolute_error(y_test, y_pred_simple)
print(f"\nRMSE (teste) = {rmse_simple:.2f}")
print(f"MAE (teste) = {mae_simple:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].scatter(y_test, y_pred_simple, alpha=0.5)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Predição Perfeita')
axes[0].set_xlabel('Valores Reais')
axes[0].set_ylabel('Valores Preditos')
axes[0].set_title('Real vs Predito - Modelo Simples')
axes[0].legend()

residuos_simple = y_test - y_pred_simple
axes[1].scatter(y_pred_simple, residuos_simple, alpha=0.5)
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Valores Preditos')
axes[1].set_ylabel('Resíduos')
axes[1].set_title('Gráfico de Resíduos')

plt.tight_layout()
plt.savefig('questao7_avaliacao_simples.png', dpi=300, bbox_inches='tight')
print("\nGráfico salvo: questao7_avaliacao_simples.png")

print("\n" + "="*80)
print("QUESTÃO 8: Regressão Linear Múltipla")
print("="*80)

features = ['sqft_living', 'bedrooms', 'bathrooms', 'floors', 'waterfront', 'view', 'condition']
X_multiple = df[features]
X_train_mult, X_test_mult, y_train_mult, y_test_mult = train_test_split(X_multiple, y, test_size=0.2, random_state=42)
print(f"\nVariáveis: {features}")

modelo_multiplo = LinearRegression()
modelo_multiplo.fit(X_train_mult, y_train_mult)

print(f"\nIntercepto: {modelo_multiplo.intercept_:.2f}")
for feature, coef in zip(features, modelo_multiplo.coef_):
    print(f"{feature}: {coef:.2f}")

y_pred_train_mult = modelo_multiplo.predict(X_train_mult)
r2_mult = r2_score(y_train_mult, y_pred_train_mult)
n = len(y_train_mult)
p = len(features)
r2_adj = 1 - (1 - r2_mult) * (n - 1) / (n - p - 1)
print(f"\nR² = {r2_mult:.4f} | R² ajustado = {r2_adj:.4f}")

print("\n" + "="*80)
print("QUESTÃO 9: Comparação de Modelos")
print("="*80)

y_pred_mult = modelo_multiplo.predict(X_test_mult)
rmse_mult = np.sqrt(mean_squared_error(y_test_mult, y_pred_mult))
mae_mult = mean_absolute_error(y_test_mult, y_pred_mult)
r2_test_mult = r2_score(y_test_mult, y_pred_mult)
r2_test_simple = r2_score(y_test, y_pred_simple)

print("\nModelo Simples:")
print(f"R²: {r2_test_simple:.4f} | RMSE: {rmse_simple:.2f} | MAE: {mae_simple:.2f}")
print("\nModelo Múltiplo:")
print(f"R²: {r2_test_mult:.4f} | RMSE: {rmse_mult:.2f} | MAE: {mae_mult:.2f}")

print("\nRecomendação:")
print("Modelo MÚLTIPLO recomendado" if r2_test_mult > r2_test_simple + 0.05 else "Modelo SIMPLES recomendado")

print("\n" + "="*80)
print("QUESTÃO 10: Predição e Validação Final")
print("="*80)

novos_imoveis = pd.DataFrame({
    'sqft_living': [2000, 1500, 3500],
    'bedrooms': [3, 2, 5],
    'bathrooms': [2, 1, 3],
    'floors': [2, 1, 2],
    'waterfront': [0, 0, 1],
    'view': [0, 2, 4],
    'condition': [3, 3, 4]
})

predicoes = modelo_multiplo.predict(novos_imoveis)
print("\nPredições:")
for i, pred in enumerate(predicoes):
    print(f"Imóvel {i+1}: ${pred:,.2f}")

residuos_std = np.std(y_test_mult - y_pred_mult)
ic_95 = 1.96 * residuos_std
print(f"\nIntervalo de confiança 95% (Imóvel 1): [{predicoes[0] - ic_95:.2f}, {predicoes[0] + ic_95:.2f}]")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

residuos_mult = y_test_mult - y_pred_mult
axes[0].scatter(y_pred_mult, residuos_mult, alpha=0.5)
axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
axes[0].set_xlabel('Valores Preditos')
axes[0].set_ylabel('Resíduos')
axes[0].set_title('Resíduos vs Preditos - Modelo Múltiplo')

stats.probplot(residuos_mult, dist="norm", plot=axes[1])
axes[1].set_title('Q-Q Plot - Normalidade dos Resíduos')

plt.tight_layout()
plt.savefig('questao10_validacao.png', dpi=300, bbox_inches='tight')
print("\nGráfico salvo: questao10_validacao.png")

print("\n" + "="*80)
print("ANÁLISE COMPLETA!")
print("="*80)