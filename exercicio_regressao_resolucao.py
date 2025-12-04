import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as ptc
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

RANDOM = 42

def resumo_regressao(y_true, y_pred, prefix=""):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    return {"R2": round(r2, 3), "MAE": round(mae, 3), "RMSE": round(rmse, 3)}

def calcular_vif(df_features):
    X = sm.add_constant(df_features)
    vif = pd.Series(
        [variance_inflation_factor(X.values, i) for i in range(X.shape[1])],
        index=X.columns,
        name="VIF"
    )
    return vif

from ucimlrepo import fetch_ucirepo 
auto_mpg = fetch_ucirepo(id=9)

df = auto_mpg.data.original

df.info()

df.drop("car_name", axis=1, inplace=True)

fig, axs = plt.subplots(nrows=2,ncols=4)
i = 0
j = 0

for coluna in df.columns:
    if j>3:
        i+=1
        j=0
    
    print(f"####### {coluna} #######")
    display(df[coluna].describe())
    axs[i, j].boxplot(df[coluna])
    axs[i, j].set_title(coluna)
    j+=1

plt.tight_layout()
plt.show()

print(100*df.isna().sum()/df.shape[0])

df.dropna(axis=0, subset="horsepower", inplace=True)

print(100*df.isna().sum()/df.shape[0])

df["usa"] = df["origin"].apply(lambda x: 1 if x == 1 else 0)
df["eu"] = df["origin"].apply(lambda x: 1 if x == 2 else 0)
df["jp"] = df["origin"].apply(lambda x: 1 if x == 3 else 0)

display(df["origin"].value_counts())
display(df["usa"].value_counts())
display(df["eu"].value_counts())
display(df["jp"].value_counts())

df.drop("origin", axis=1, inplace=True)

df.drop_duplicates(inplace=True)

correlacao = df.corr()

fig, axes = plt.subplots(figsize=(10,7))
fig.tight_layout()
sns.heatmap(correlacao, vmin=-1, vmax=1, annot=True,cmap="coolwarm")
plt.show()

fig, axes = plt.subplots(ncols=3)

for ax, coluna in zip(axes, ["weight", "horsepower", "displacement"]):
    sns.scatterplot(data=df, x=coluna, y="mpg", ax=ax)

fig.tight_layout()
plt.show()

fig, axes = plt.subplots(ncols=3)

for ax, coluna in zip(axes, ["weight", "horsepower", "displacement"]):
    ax.scatter(x=np.log(df[coluna]), y=df["mpg"])
    ax.set_xlabel(coluna)
    
fig.tight_layout()
plt.show()

X = df[['cylinders', 'displacement', 'horsepower',
        'weight', 'acceleration', 'model_year',
        'usa', 'eu', 'jp']].copy(deep=True)

X.head(5)

y = df["mpg"].copy(deep=True)
y.head(5)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM)

modelo = LinearRegression().fit(X_train, y_train)

y_train_pred = modelo.predict(X_train)
y_test_pred = modelo.predict(X_test)

resumo_train = resumo_regressao(y_train, y_train_pred)
print(f"original treino: {resumo_train}")

resumo_test = resumo_regressao(y_test, y_test_pred)
print(f"original teste: {resumo_test}")

fig, ax = plt.subplots(nrows=2)
plt.subplots_adjust(hspace=0.5)

ax[0].set_xlim(5, 50)
ax[0].boxplot(y_train, orientation="horizontal")

ax[0].text(x=y_train.median()-1.5, y=1.1, s=str(y_train.median()))
ax[0].text(x=y_train.quantile(0.25)-1.5, y=1.1, s=str(y_train.quantile(0.25)))
ax[0].text(x=y_train.quantile(0.75)-1.5, y=1.1, s=str(y_train.quantile(0.75)))

ax[0].axhline(y=0.9, xmin=0.267, xmax=0.555, color="red")
ax[0].text(x=y_train.median()-1.5, y=0.80, s=str(y_train.quantile(0.75)-y_train.quantile(0.25)), color="red")

ax[0].set_title(f"Diagrama de caixa do mpg de treinamento | std: {round(y_train.std(),2)}")

ax[1].set_xlim(5, 50)
ax[1].boxplot(y_test, orientation="horizontal")

ax[1].text(x=y_test.median()-1.5, y=1.1, s=str(y_test.median()))
ax[1].text(x=y_test.quantile(0.25)-1.5, y=1.1, s=str(y_test.quantile(0.25)))
ax[1].text(x=y_test.quantile(0.75)-1.5, y=1.1, s=str(y_test.quantile(0.75)))

ax[1].axhline(y=0.9, xmin=0.275, xmax=0.49, color="red")
ax[1].text(x=y_test.median()-1.5, y=0.80, s=str(y_test.quantile(0.75)-y_test.quantile(0.25)), color="red")

ax[1].set_title(f"Diagrama de caixa do mpg de teste | std: {round(y_test.std(),2)}")

plt.show()

residuos = y_test - y_test_pred

plt.scatter(x=y_test_pred, y=residuos)
plt.axhline(y=0, color="red")
plt.title("Gráfico de resíduos dos testes")
plt.show()

sm.qqplot(y_test, line="45", fit=True)
plt.show()

X_sm = sm.add_constant(X_test)

ols = sm.OLS(y_test, X_sm).fit()

print(ols.summary())

print(calcular_vif(X_test))

X_pior_train, X_pior_test, y_pior_train, y_pior_test = train_test_split(
    df[['cylinders', 'horsepower', 'acceleration', 'usa', 'eu', 'jp']],
    y,
    test_size=0.2, random_state=RANDOM
)

modelo_pior = LinearRegression().fit(X_pior_train, y_pior_train)

y_pior_train_pred = modelo_pior.predict(X_pior_train)
y_pior_test_pred = modelo_pior.predict(X_pior_test)

resumo_pior_train = resumo_regressao(y_pior_train, y_pior_train_pred)
print(f"treino pior: {resumo_pior_train}")

resumo_pior_test = resumo_regressao(y_pior_test, y_pior_test_pred)
print(f"teste pior: {resumo_pior_test}")

print("\nValores originais")
print(f"original treino: {resumo_train}")
print(f"original teste: {resumo_test}")

residuos_pior = y_pior_test - y_pior_test_pred

plt.scatter(x=y_pior_test_pred, y=residuos_pior)
plt.scatter(x=y_test_pred, y=residuos, color="green", alpha=0.6)
plt.axhline(y=0, color="red")
plt.title("Gráfico de resíduos dos testes")
plt.legend(["pior", "original"])
plt.xlabel("Pontos calculados pelo modelo")
plt.ylabel("Erro (original - gerado)")

plt.text(x=18.5, y=15.5, s="Novo maior erro -->", color="red")
plt.text(x=25.5, y=7.9, s="Antigo maior erro -->", color="red")

plt.show()

X_pior_sm = sm.add_constant(X_pior_test)

ols_pior = sm.OLS(y_pior_test, X_pior_sm).fit()

print(ols_pior.summary())

df["power_weight"] = df.apply(lambda x: x["horsepower"]/x["weight"], axis=1)
df["specific_power"] = df.apply(lambda x: x["horsepower"]/x["displacement"], axis=1)
df["displacement_cylinder"] = df.apply(lambda x: x["displacement"]/x["cylinders"], axis=1)

fig, axes = plt.subplots(figsize=(10,7))
fig.tight_layout()
sns.heatmap(df.corr(), vmin=-1, vmax=1, annot=True,cmap="coolwarm")

rect = ptc.Rectangle((10,6), 3, 1, edgecolor="yellow", linewidth=3, facecolor="none")
axes.add_patch(rect)

plt.show()

X_melhor_power_train, X_melhor_power_test, y_melhor_power_train, y_melhor_power_test = train_test_split(
    df[['displacement', 'cylinders', 'acceleration',
       'model_year', 'usa', 'eu', 'jp', 'power_weight']],
    y,
    test_size=0.2, random_state=RANDOM
)

modelo_melhor_power = LinearRegression().fit(X_melhor_power_train, y_melhor_power_train)

y_melhor_power_train_pred = modelo_melhor_power.predict(X_melhor_power_train)
y_melhor_power_test_pred = modelo_melhor_power.predict(X_melhor_power_test)

resumo_melhor_power_train = resumo_regressao(y_melhor_power_train, y_melhor_power_train_pred)
print(f"treino melhor: {resumo_melhor_power_train}")

resumo_melhor_power_test = resumo_regressao(y_melhor_power_test, y_melhor_power_test_pred)
print(f"teste melhor: {resumo_melhor_power_test}")

print("\nValores originais")
print(f"original treino: {resumo_train}")
print(f"original teste: {resumo_test}")

residuos_melhor_power = y_melhor_power_test - y_melhor_power_test_pred

plt.scatter(x=y_melhor_power_test_pred, y=residuos_melhor_power)
plt.scatter(x=y_test_pred, y=residuos, color="green", alpha=0.6)
plt.axhline(y=0, color="red")
plt.title("Gráfico de resíduos dos testes")
plt.legend(["melhor power", "original"])
plt.xlabel("Pontos calculados pelo modelo")
plt.ylabel("Erro (original - gerado)")

plt.show()

X_melhor_power_sm = sm.add_constant(X_melhor_power_test)

ols_melhor_power = sm.OLS(y_melhor_power_test, X_melhor_power_sm).fit()

print(ols_melhor_power.summary())

X_melhor_specific_train, X_melhor_specific_test, y_melhor_specific_train, y_melhor_specific_test = train_test_split(
    df[['cylinders', 'weight', 'acceleration',
       'model_year', 'usa', 'eu', 'jp',
       'specific_power']],
    y,
    test_size=0.2, random_state=RANDOM
)

modelo_melhor_specific = LinearRegression().fit(X_melhor_specific_train, y_melhor_specific_train)

y_melhor_specific_train_pred = modelo_melhor_specific.predict(X_melhor_specific_train)
y_melhor_specific_test_pred = modelo_melhor_specific.predict(X_melhor_specific_test)

resumo_melhor_specific_train = resumo_regressao(y_melhor_specific_train, y_melhor_specific_train_pred)
print(f"treino melhor: {resumo_melhor_specific_train}")

resumo_melhor_specific_test = resumo_regressao(y_melhor_specific_test, y_melhor_specific_test_pred)
print(f"teste melhor: {resumo_melhor_specific_test}")

print("\nValores originais")
print(f"original treino: {resumo_train}")
print(f"original teste: {resumo_test}")

residuos_melhor_specific = y_melhor_specific_test - y_melhor_specific_test_pred

plt.scatter(x=y_melhor_specific_test_pred, y=residuos_melhor_specific)
plt.scatter(x=y_test_pred, y=residuos, color="green", alpha=0.6)
plt.axhline(y=0, color="red")
plt.title("Gráfico de resíduos dos testes")
plt.legend(["melhor specific", "original"])
plt.xlabel("Pontos calculados pelo modelo")
plt.ylabel("Erro (original - gerado)")

plt.show()

X_melhor_specific_sm = sm.add_constant(X_melhor_specific_test)

ols_melhor_specific = sm.OLS(y_melhor_specific_test, X_melhor_specific_sm).fit()

print(ols_melhor_specific.summary())

X_melhor_displacement_train, X_melhor_displacement_test, y_melhor_displacement_train, y_melhor_displacement_test = train_test_split(
    df[['horsepower', 'weight', 'acceleration',
       'model_year', 'usa', 'eu', 'jp', 'displacement_cylinder']],
    y,
    test_size=0.2, random_state=RANDOM
)

modelo_melhor_displacement = LinearRegression().fit(X_melhor_displacement_train, y_melhor_displacement_train)

y_melhor_displacement_train_pred = modelo_melhor_displacement.predict(X_melhor_displacement_train)
y_melhor_displacement_test_pred = modelo_melhor_displacement.predict(X_melhor_displacement_test)

resumo_melhor_displacement_train = resumo_regressao(y_melhor_displacement_train, y_melhor_displacement_train_pred)
print(f"treino melhor: {resumo_melhor_displacement_train}")

resumo_melhor_displacement_test = resumo_regressao(y_melhor_displacement_test, y_melhor_displacement_test_pred)
print(f"teste melhor: {resumo_melhor_displacement_test}")

print("\nValores originais")
print(f"original treino: {resumo_train}")
print(f"original teste: {resumo_test}")

residuos_melhor_displacement = y_melhor_displacement_test - y_melhor_displacement_test_pred

plt.scatter(x=y_melhor_displacement_test_pred, y=residuos_melhor_displacement)
plt.scatter(x=y_test_pred, y=residuos, color="green", alpha=0.6)
plt.axhline(y=0, color="red")
plt.title("Gráfico de resíduos dos testes")
plt.legend(["melhor power", "original"])
plt.xlabel("Pontos calculados pelo modelo")
plt.ylabel("Erro (original - gerado)")

plt.show()

X_melhor_displacement_sm = sm.add_constant(X_melhor_displacement_test)

ols_melhor_displacement = sm.OLS(y_melhor_displacement_test, X_melhor_displacement_sm).fit()

print(ols_melhor_displacement.summary())

df["horsepower"] = np.log(df["horsepower"])
df["displacement"] = np.log(df["displacement"])
df["weight"] = np.log(df["weight"])

df["power_weight"] = df.apply(lambda x: x["horsepower"]/x["weight"], axis=1)
df["specific_power"] = df.apply(lambda x: x["horsepower"]/x["displacement"], axis=1)
df["displacement_cylinder"] = df.apply(lambda x: x["displacement"]/x["cylinders"], axis=1)

correlacao = df.corr()

fig, axes = plt.subplots(figsize=(10,7))
fig.tight_layout()
sns.heatmap(correlacao, vmin=-1, vmax=1, annot=True,cmap="coolwarm")

rect = ptc.Rectangle((10,6), 3, 1, edgecolor="yellow", linewidth=3, facecolor="none")
axes.add_patch(rect)

plt.show()

X_melhor_power_train, X_melhor_power_test, y_melhor_power_train, y_melhor_power_test = train_test_split(
    df[['displacement', 'cylinders', 'acceleration',
       'model_year', 'usa', 'eu', 'jp', 'power_weight']],
    y,
    test_size=0.2, random_state=RANDOM
)

modelo_melhor_power = LinearRegression().fit(X_melhor_power_train, y_melhor_power_train)

y_melhor_power_train_pred = modelo_melhor_power.predict(X_melhor_power_train)
y_melhor_power_test_pred = modelo_melhor_power.predict(X_melhor_power_test)

resumo_melhor_power_train = resumo_regressao(y_melhor_power_train, y_melhor_power_train_pred)
print(f"treino melhor: {resumo_melhor_power_train}")

resumo_melhor_power_test = resumo_regressao(y_melhor_power_test, y_melhor_power_test_pred)
print(f"teste melhor: {resumo_melhor_power_test}")

print("\nValores originais")
print(f"original treino: {resumo_train}")
print(f"original teste: {resumo_test}")

residuos_melhor_power = y_melhor_power_test - y_melhor_power_test_pred

plt.scatter(x=y_melhor_power_test_pred, y=residuos_melhor_power)
plt.scatter(x=y_test_pred, y=residuos, color="green", alpha=0.6)
plt.axhline(y=0, color="red")
plt.title("Gráfico de resíduos dos testes")
plt.legend(["melhor power", "original"])
plt.xlabel("Pontos calculados pelo modelo")
plt.ylabel("Erro (original - gerado)")

plt.show()

X_melhor_power_sm = sm.add_constant(X_melhor_power_test)

ols_melhor_power = sm.OLS(y_melhor_power_test, X_melhor_power_sm).fit()

print(ols_melhor_power.summary())

X_melhor_specific_train, X_melhor_specific_test, y_melhor_specific_train, y_melhor_specific_test = train_test_split(
    df[['cylinders', 'weight', 'acceleration',
       'model_year', 'usa', 'eu', 'jp',
       'specific_power']],
    y,
    test_size=0.2, random_state=RANDOM
)

modelo_melhor_specific = LinearRegression().fit(X_melhor_specific_train, y_melhor_specific_train)

y_melhor_specific_train_pred = modelo_melhor_specific.predict(X_melhor_specific_train)
y_melhor_specific_test_pred = modelo_melhor_specific.predict(X_melhor_specific_test)

resumo_melhor_specific_train = resumo_regressao(y_melhor_specific_train, y_melhor_specific_train_pred)
print(f"treino melhor: {resumo_melhor_specific_train}")

resumo_melhor_specific_test = resumo_regressao(y_melhor_specific_test, y_melhor_specific_test_pred)
print(f"teste melhor: {resumo_melhor_specific_test}")

print("\nValores originais")
print(f"original treino: {resumo_train}")
print(f"original teste: {resumo_test}")

residuos_melhor_specific = y_melhor_specific_test - y_melhor_specific_test_pred

plt.scatter(x=y_melhor_specific_test_pred, y=residuos_melhor_specific)
plt.scatter(x=y_test_pred, y=residuos, color="green", alpha=0.6)
plt.axhline(y=0, color="red")
plt.title("Gráfico de resíduos dos testes")
plt.legend(["melhor power", "original"])
plt.xlabel("Pontos calculados pelo modelo")
plt.ylabel("Erro (original - gerado)")

plt.show()

X_melhor_specific_sm = sm.add_constant(X_melhor_specific_test)

ols_melhor_specific = sm.OLS(y_melhor_specific_test, X_melhor_specific_sm).fit()

print(ols_melhor_specific.summary())

X_melhor_displacement_train, X_melhor_displacement_test, y_melhor_displacement_train, y_melhor_displacement_test = train_test_split(
    df[['horsepower', 'weight', 'acceleration',
       'model_year', 'usa', 'eu', 'jp', 'displacement_cylinder']],
    y,
    test_size=0.2, random_state=RANDOM
)

modelo_melhor_displacement = LinearRegression().fit(X_melhor_displacement_train, y_melhor_displacement_train)

y_melhor_displacement_train_pred = modelo_melhor_displacement.predict(X_melhor_displacement_train)
y_melhor_displacement_test_pred = modelo_melhor_displacement.predict(X_melhor_displacement_test)

resumo_melhor_displacement_train = resumo_regressao(y_melhor_displacement_train, y_melhor_displacement_train_pred)
print(f"treino melhor: {resumo_melhor_displacement_train}")

resumo_melhor_displacement_test = resumo_regressao(y_melhor_displacement_test, y_melhor_displacement_test_pred)
print(f"teste melhor: {resumo_melhor_displacement_test}")

print("\nValores originais")
print(f"original treino: {resumo_train}")
print(f"original teste: {resumo_test}")

residuos_melhor_displacement = y_melhor_displacement_test - y_melhor_displacement_test_pred

plt.scatter(x=y_melhor_displacement_test_pred, y=residuos_melhor_displacement)
plt.scatter(x=y_test_pred, y=residuos, color="green", alpha=0.6)
plt.axhline(y=0, color="red")
plt.title("Gráfico de resíduos dos testes")
plt.legend(["melhor power", "original"])
plt.xlabel("Pontos calculados pelo modelo")
plt.ylabel("Erro (original - gerado)")

plt.show()

X_melhor_displacement_sm = sm.add_constant(X_melhor_displacement_test)

ols_melhor_displacement = sm.OLS(y_melhor_displacement_test, X_melhor_displacement_sm).fit()

print(ols_melhor_displacement.summary())
