# Ajuste de Hiperparametros y Evaluacion de Modelos Supervisados

<p>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-2F4A43">
  <img alt="ML: Regresion y Clasificacion" src="https://img.shields.io/badge/ML-regresi%C3%B3n%20%2B%20clasificaci%C3%B3n-5A5650">
  <img alt="Pruebas: pytest" src="https://img.shields.io/badge/pruebas-pytest-007A5A">
  <img alt="Licencia: GPL-3.0" src="https://img.shields.io/badge/licencia-GPL--3.0-5A5650">
</p>

Comparativa sistematica de ajuste de hiperparametros en modelos supervisados: tasa de aprendizaje (`learning_rate`), epocas y tamano de lote en regresion lineal (`SGDRegressor`), y seleccion de regularizacion `C` mediante validacion cruzada (`GridSearchCV`) con evaluacion por `ROC-AUC`, `F1`, `Precision` y `Recall` en clasificacion binaria.

## Estructura del repositorio

```text
regresionlinealhyperparametros/
├── regresión_lineal_taxi_parte1_amv0.ipynb  # Experimentos de learning rate y epochs (Chicago Taxi)
├── REGRESIONLOGISTICA.ipynb                 # Clasificacion binaria y curva ROC (Breast Cancer)
├── src/
│   └── evaluate_models.py                   # Benchmark reproducible con GridSearchCV y SGD
├── tests/
│   └── test_models.py                       # Pruebas unitarias con pytest
└── requirements.txt
```

## Como usarlo

```bash
git clone https://github.com/alexismuela95/regresionlinealhyperparametros.git
cd regresionlinealhyperparametros
pip install -r requirements.txt
python -m src.evaluate_models
```

Ejecutar pruebas unitarias:

```bash
python -m pytest -v
```

<details>
<summary>Criterio tecnico de evaluacion</summary>

- **Regresion:** comparacion de sensibilidad del `RMSE` frente a tasas de aprendizaje (`0.0005`, `0.01`, `0.05`) con escalamiento `StandardScaler` dentro de `Pipeline`.
- **Clasificacion binaria:** validacion cruzada de 5 pliegues (`cv=5`) maximizando `roc_auc` para seleccionar el parametro de regularizacion `C`.

</details>
