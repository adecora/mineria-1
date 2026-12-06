"""
Implementación del test 5x2 de Dietterich para comparar dos clasificadores.

Basadada en la implementación de la librería mlxtend: https://github.com/rasbt/mlxtend/blob/master/mlxtend/evaluate/ttest.py
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def t_test_5x2_classifiers(model_1, model_2, X, y, *, random_state=None):
    """
    Validación de dos clasificadores usando el test 5x2 de Dietterich.


    Parámetros
    ==========
    model_1: Primer clasificador a evaluar.
    model_2: Segundo clasificador a evaluar.
    X: Matriz de características.
    y: Vector de etiquetas.
    random_state: Semilla para la generación de números aleatorios (opcional).

    Returns
    =======
    t_stat: Estadístico t calculado usando el test 5x2 de Dietterich.
    p_value: Valor p asociado al estadístico t.
    """
    rng = np.random.default_rng(random_state)

    first_diff = None
    variance = 0

    def score_diff(X_train, X_test, y_train, y_test):
        clf_1 = clone(model_1)
        clf_2 = clone(model_2)

        # Entreno sobre el conjunto de entrenamiento
        clf_1.fit(X_train, y_train)
        clf_2.fit(X_train, y_train)

        # Predicción sobre el conjunto de prueba
        y_hat_1 = clf_1.predict(X_test)
        y_hat_2 = clf_2.predict(X_test)

        # Cálculo de la exactitud de los modelos sobre el conjunto de prueba
        score_1 = accuracy_score(y_test, y_hat_1)
        score_2 = accuracy_score(y_test, y_hat_2)

        return score_1 - score_2

    for i in range(5):
        randint = rng.integers(0, 32767)
        X_1, X_2, y_1, y_2 = train_test_split(
            X, y, test_size=0.5, stratify=y, random_state=randint
        )

        # Evaluación sobre la primera partición
        diff_1 = score_diff(X_1, X_2, y_1, y_2)
        # Evaluación sobre la segunda partición
        diff_2 = score_diff(X_2, X_1, y_2, y_1)

        # Actualización de la varianza de las diferencias de exactitud
        diff_mean = (diff_1 + diff_2) / 2.0
        score_var = (diff_1 - diff_mean) ** 2 + (diff_2 - diff_mean) ** 2
        variance += score_var

        # Sólo se guarda la primera diferencia de exactitud, para evitar contaminar el cálculo del estadístico t
        if first_diff is None:
            first_diff = diff_1

    numerator = first_diff
    denominator = np.sqrt(variance / 5.0)

    t_stat = numerator / denominator
    # Cálculo del valor p asociado al estadístico t con 5 grados de libertad
    p_value = stats.t.sf(np.abs(t_stat), 5) * 2.0

    return float(t_stat), float(p_value)


def plot_t_distribution(t_stat, df=5, *, figsize=(8, 6)):
    """
    Grafica la distribución t con el estadístico t indicado.


    Parámetros
    ==========
    t_stat: Estadístico t calculado.
    df: Grados de libertad de la distribución t.
    figsize: Tamaño de la figura (opcional).

    Returns
    =======
    fig: Objeto Figure de Matplotlib con la figura generada.
    ax: Objeto Axes de Matplotlib con el gráfico generado.
    """
    fig, ax = plt.subplots(figsize=figsize)

    x = np.linspace(-5, 5, 1000)
    y = stats.t.pdf(x, df)

    ax.plot(x, y)
    ax.set_title(f"Distribución t ({df} grados de libertad)")
    ax.set_xlabel("t")
    ax.set_ylabel("Densidad de probabilidad")

    # Marcar la región de rechazo para el estadístico t, alpha = 0.05
    alpha = 0.05
    t_lower = stats.t.ppf(alpha / 2, df)
    t_upper = stats.t.ppf(1 - alpha / 2, df)

    ax.fill_between(
        x, y, where=(x <= t_lower), color="salmon", alpha=0.6, label="Región de rechazo"
    )
    ax.fill_between(x, y, where=(x >= t_upper), color="salmon", alpha=0.6)

    ax.axvline(t_stat, color="b", linestyle="--", label=f"t_stat = {t_stat:.2f}")
    ax.axvline(-t_stat, color="b", linestyle="--")

    ax.legend()

    return fig, ax
