"""
Implementación de prueba de McNemar, para analizar muestras pareadas, en las que cada observación tiene su homólogo en la otra muestra.

Basada en la implementación de la librería mlxtend: https://github.com/rasbt/mlxtend/blob/master/mlxtend/evaluate/mcnemar.py
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import seaborn as sns
from matplotlib.colors import ListedColormap


def mcnemar_table(*, y_target, y_model1, y_model2):
    """
    Construye la tabla de contingencia para la prueba de McNemar.

    Parámetros
    ==========
    y_target: Valores verdaderos de la variable objetivo.
    y_hat1: Predicciones del primer modelo.
    y_hat2: Predicciones del segundo modelo.

    Returns
    ========
    table: Tabla de contingencia con la siguiente estructura:
        [[x00, x01],
         [x10, x11]]
    """
    for arr in (y_target, y_model1, y_model2):
        if len(arr.shape) != 1:
            raise ValueError("Todos los párametros deben ser vectores")

    if len(y_target) != len(y_model1):
        raise ValueError("y_target y y_hat1 deben tener la misma longitud")
    if len(y_target) != len(y_model2):
        raise ValueError("y_target y y_hat2 deben tener la misma longitud")

    model1_true_predictions = (y_target == y_model1).astype(int)
    model2_true_predictions = (y_target == y_model2).astype(int)

    true_sum = model1_true_predictions + model2_true_predictions
    true_diff = model1_true_predictions - model2_true_predictions

    # Construcción de la tabla de contingencia 2x2
    # Ambas modelos aciertan
    x00 = (true_sum == 2).sum().item()
    # Sólo el modelo 1 acierta
    x01 = (true_diff == 1).sum().item()
    # Sólo el modelo 2 acierta
    x10 = (true_diff == -1).sum().item()
    # Ningún modelo acierta
    x11 = (true_sum == 0).sum().item()

    return np.array([[x00, x01], [x10, x11]])


def plot_mcnemar_table(table, *, figsize=(5, 4)):
    """
    Genera un gráfico de la tabla de contingencia de McNemar.


    Parámetros
    ==========
    table: Tabla de contingencia 2x2 generada por la función macnemar_table.
    figsize: Tupla que especifica el tamaño de la figura del gráfico. Por defecto es (5, 4).


    Returns
    =======
    fig: Objeto Figure de Matplotlib con la figura generada.
    ax: Objeto Axes de Matplotlib con el gráfico generado.
    """

    fig, ax = plt.subplots(figsize=figsize)
    colors = ListedColormap(["lightgreen", "lightblue", "lightblue", "salmon"])

    sns.heatmap(
        np.arange(4).reshape(2, 2),
        annot=table,
        fmt="d",
        annot_kws={"va": "bottom"},
        cmap=colors,
        cbar=False,
        linewidths=0.75,
        ax=ax,
    )
    sns.heatmap(
        np.arange(4).reshape(2, 2),
        annot=np.array(["(a)", "(b)", "(c)", "(d)"]).reshape(2, 2),
        annot_kws={"va": "top"},
        fmt="",
        cmap=colors,
        cbar=False,
        linewidths=0.75,
        ax=ax,
    )

    ax.set_xlabel("Modelo 2", fontweight="bold")
    ax.set_ylabel("Modelo 1", fontweight="bold")
    ax.set_title(
        "Tabla de contingencia de McNemar", fontsize=12, fontweight="bold", y=1.2
    )
    ax.set_xticklabels(["acierta", "falla"])
    ax.set_yticklabels(["acierta", "falla"])
    ax.xaxis.set_label_position("top")
    ax.tick_params(
        top=False, bottom=False, labeltop=True, labelbottom=False, left=False
    )

    return fig, ax


def mcnemar_test(table, *, continuity=True, exact=False):
    """
    Realiza la prueba de McNemar a partir de una tabla de contingencia 2x2.

    Parámetros
    ==========
    table: Tabla de contingencia 2x2 generada por la función mcnemar_table.
    continuity: Booleano que indica si se debe aplicar la corrección de continuidad de Edwards. Por defecto es True.
    exact: Booleano que indica se debe aplicar la versión exacta binomial, recomendada cuando el número de casos en los
        que los modelos difieren es pequeño (b + c < 25). Por defecto es False.

    Returns
    =======
    chi2, p: Tupla con el resultado de la prueba de McNemar (valor de chi-cuadrado y p-valor).
    """
    if table.shape != (2, 2):
        raise ValueError("La tabla de contingencia debe ser de tamaño 2x2")

    # Sólo acierta el modelo 1
    b = table[0, 1]
    # Sólo acierta el modelo 2
    c = table[1, 0]
    # Casos en los que los modelos difieren
    n = b + c

    if n == 0:
        # Si no hay casos en los que los modelos difieren
        return None if exact else 0.0, 1.0

    if not exact:
        if continuity:
            chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        else:
            chi2 = (b - c) ** 2 / (b + c)
        p = stats.chi2.sf(chi2, df=1)

    else:
        # Versión exacta binomial
        chi2 = None
        p = min(stats.binom.cdf(min(b, c), b + c, 0.5) * 2.0, 1.0)

    return chi2, p
