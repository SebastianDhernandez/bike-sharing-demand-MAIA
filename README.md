# Predicting Hourly Bike Rental Demand

Regression study on 17,379 hours of bike-share records. The goal is to predict
how many bikes are rented in a given hour from weather and calendar conditions.

> **Academic context.** This is a coursework exercise, developed as the first
> project of *Principios de Machine Learning* for the **Maestría en Inteligencia
> Artificial (MAIA)** at the **Universidad de los Andes**, Bogotá, Colombia.

**🇪🇸 [Versión en español](#-versión-en-español)** — this document is available in full in Spanish below.

---

## Summary

I set out to predict hourly bike rentals in Washington D.C. from weather and
calendar conditions, and to find out how far those conditions alone can take
you. I built four models — a mean baseline, linear regression, Ridge/Lasso, and
a random forest — each one motivated by a specific failure of the last.

**The random forest won: RMSE 120.8, MAE 87.3, R² 0.539 on the held-out test
set.** Against the target's own standard deviation of 178 rentals, that removes
**32%** of the error you get from knowing nothing but the average. A typical
hour is still mispredicted by about **87 bikes** when the average hour sees 185
rentals.

The most interesting thing I learned came from the error analysis rather than
the scores. **60% of the twenty worst predictions are `Morning` hours**, which
are only 34% of the test set, and every one of them is an under-prediction —
some by 500 rentals. `Morning` is a single bucket covering both an 8am commuter
peak and a quiet 10am, because the original `hr` column was dropped from this
dataset upstream. The model's failures cluster precisely where the missing
hour-of-day information would have resolved them. That is a ceiling no amount
of tuning can lift, and it turned out to matter far more than any modelling
choice I made.

## Data

The dataset covers the Capital Bikeshare system in Washington, D.C. Each row is
one hour, described by season, day of the week, weather, temperature, humidity
and wind speed, with the number of bikes rented as the target.

Full column dictionary and data-quality notes: [`data/README.md`](data/README.md).

Two data-quality defects I found that were **not** in the supplied notes:

- **`windspeed` is partly fabricated** — 2,180 values (12.5%) are exactly `0.00`,
  spread over only 30 distinct levels. It looks discretised and zero-imputed.
- **22 rows record `hum` as exactly `0.00`.** True zero relative humidity does
  not occur in Washington D.C.; this is a failed sensor. Those rows average 34
  rentals and break an otherwise clean monotonic humidity trend.

## Approach

### 1. Exploration ([`01-exploratory-analysis.ipynb`](notebooks/01-exploratory-analysis.ipynb))

The target is **right-skewed** (skew +1.28, mean 189 vs median 142). I tested a
log transform and rejected it: `log1p` does not reduce the skew, it *reverses*
it to −0.82, and adds an inversion bias when converting predictions back to
rentals. Modelling the raw count was the better trade.

Temperature is the strongest numeric predictor (r = +0.41) but its relationship
with demand is **not linear** — mean rentals climb from 42 in the coldest bin to
331 around 30–34 °C, then fall back to 293 in the hottest. People do not cycle
in freezing cold or fierce heat. This single observation is what later justified
trying a non-linear model.

`temp` and `atemp` correlate at **r = 0.988** — effectively one column recorded
twice.

### 2. Preparation ([`02-preprocessing.ipynb`](notebooks/02-preprocessing.ipynb))

I split 80/20 **before fitting any transformer**, because a scaler's mean or an
encoder's category list learned from all the rows leaks test information into
training — which does not make the model better, only the measurement less
trustworthy.

Two choices worth explaining:

- **`weekday` is encoded as categorical, not numeric.** It holds integers 0–6
  with no published mapping to day names. Treating it as a quantity would ask
  the model to fit a straight line through the days of the week.
- **I kept every one-hot level instead of using `drop="first"`.** The two are
  incompatible in scikit-learn: with `handle_unknown="ignore"` (needed because
  `Heavy Rain` has 3 rows and can land wholly on one side of the split), an
  unseen category and the dropped reference level would both encode as
  all-zeros and become indistinguishable. I chose robustness and let Ridge
  handle the resulting collinearity — a decision whose consequences show up
  clearly in the next notebook.

The preprocessor is saved **unfitted**, so that cross-validation in notebook 03
refits it per fold rather than scoring each validation fold with statistics
derived partly from itself.

### 3. Models ([`03-modelling.ipynb`](notebooks/03-modelling.ipynb))

Each model exists to fix something the previous one got wrong:

| Model | Motivated by |
| :--- | :--- |
| `DummyRegressor` | Nothing — it is the yardstick every other number is judged against |
| `LinearRegression` | The baseline ignores the features entirely |
| `Ridge` / `Lasso` | `temp` and `atemp` are collinear at r = 0.988 |
| `RandomForest` | Temperature's effect turns over at ~34 °C; no line can bend |

All tuning was done by 5-fold cross-validation **on the training set**. The test
set was touched once, and its numbers are quoted once.

## Results

All figures are **test-set** results, computed a single time.

| Model | train RMSE | **test RMSE** | MAE | R² | train/test gap |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline (mean) | 182.2 | **178.0** | 140.1 | −0.001 | −4.2 |
| Linear regression | 137.7 | **132.7** | 99.5 | 0.444 | −5.0 |
| Ridge (α = 31.6) | 137.7 | **132.7** | 99.5 | 0.444 | −5.0 |
| Lasso (α = 0.316) | 137.7 | **132.7** | 99.4 | 0.444 | −5.0 |
| **Random forest** | 99.2 | **120.8** | **87.3** | **0.539** | +21.6 |

Random forest parameters chosen by cross-validation: `max_depth=12`,
`min_samples_leaf=1`, `n_estimators=300`.

![Model comparison](reports/figures/03-model-comparison.png)

### Three findings the scores alone do not show

**Regularisation bought no accuracy — but rescued interpretability.** Ridge and
Lasso matched plain linear regression to the decimal. With 22 features over
13,903 rows and a *negative* train/test gap, there was simply no overfitting to
correct. What regularisation did fix was dramatic: because I kept every dummy
level, each block sums to 1 on every row and is perfectly collinear with the
intercept, so the unpenalised solver returned an arbitrary solution with
coefficients around **3.4 × 10¹⁴** — enormous opposing terms that cancel out.
Predictions were unaffected; interpretability was destroyed. Ridge's penalty
selects the minimum-norm solution among infinitely many equivalent ones, and the
largest coefficient drops to **97.4**.

Ridge also did exactly what it is meant to for the collinear temperature pair:
`temp`/`atemp` moved from 40.1 / 22.0 to **38.4 / 23.6**, shrunk towards each
other. Lasso independently zeroed **6 of 22** coefficients, including
`weathersit_Heavy Rain` — correctly concluding there was nothing to learn from
3 rows.

**Time of day dominates everything else.** Permutation importance of 52.2,
more than double the next feature.

![Permutation importance](reports/figures/03-permutation-importance.png)

One result here reversed the exploratory analysis: **`weekday` (7.96) outranks
`weathersit` (3.67)**, despite looking almost flat in the EDA (a 19-rental
spread across all seven days). The explanation is that box plots measure
*marginal* effects, while the forest can use `weekday` in **interaction** with
`time_of_day` — weekend mornings behaving unlike weekday mornings. A flat box
plot is not proof that a feature is useless.

**The linear models predict impossible values.** About **4% of their predictions
are negative numbers of bikes** (lowest: −119.5), a structural consequence of
fitting an unbounded linear function to a non-negative count. The random forest
averages training observations, all ≥ 1, so it cannot — its lowest prediction is
+9.1. No clipping was needed.

![Residuals](reports/figures/03-residuals.png)

Errors are **heteroscedastic**: the residual plot funnels outward, and error
ranges from 33% of demand in the busiest hours to 534% in the quietest. A single
RMSE figure describes no actual hour well.

## What I would do differently

Ordered by how much each caps the result. The first two are **structural** —
they cannot be fixed by more tuning:

1. **Recover `hr` from the UCI original.** `dteday` and `hr` were dropped
   upstream, leaving `time_of_day` as a 3-level proxy for the single most
   informative variable in bike-demand forecasting. The error analysis
   quantified the cost precisely: 60% of the twenty worst errors are `Morning`
   hours, all under-predictions, because one bucket must cover both an 8am peak
   and a quiet 10am. **This is the binding constraint on the entire project**,
   and fixing it would almost certainly matter more than every modelling
   decision I made combined.

2. **Split by time, not at random — and expect a worse score.** Rows are
   consecutive hours and strongly autocorrelated, but a random split scatters
   neighbouring hours across both sides, letting a deep tree partly memorise its
   way across that correlation. The forest's +21.6 train/test gap is consistent
   with this, where every linear model sat at −5.0. **The reported 120.8 is
   therefore somewhat optimistic.** A time-ordered split is impossible here,
   because the columns needed to order the data by time are precisely the ones
   that were dropped.

3. **Ignore anything this project appears to say about heavy rain.**
   `Heavy Rain` has 3 rows in 17,379 — 2 in train, 1 in test. Lasso zeroed its
   coefficient outright, which was the correct conclusion.

4. **Drop `atemp`.** At r = 0.988 with `temp` it adds nothing and actively
   confuses both the coefficients and the importance ranking — its permutation
   importance of 9.39 understates it, because shuffling it barely hurts while
   `temp` still carries the same information.

5. **Try gradient boosting, or a Poisson objective** that respects the target
   being a non-negative count, before concluding 120.8 is the ceiling for this
   feature set.

## Repository layout

```
├── data/
│   ├── raw/            # the dataset as received, read-only
│   └── processed/      # generated, not tracked
├── notebooks/
│   ├── 01-exploratory-analysis.ipynb
│   ├── 02-preprocessing.ipynb
│   └── 03-modelling.ipynb
├── reports/figures/    # exported plots used in this README
├── src/data.py         # shared loading helpers
└── NOTES.md            # working log: decisions, dead ends, questions
```

## Running it

```bash
git clone https://github.com/<your-username>/bike-sharing-demand.git
cd bike-sharing-demand

python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash); use .venv/bin/activate on macOS or Linux
pip install -r requirements.txt

jupyter lab
```

Run the notebooks in numerical order. Notebook 02 writes the train/test split
that notebook 03 reads, so 03 will fail if 02 has not been run.

Every result above is reproducible: the split, the cross-validation and the
forest all use `random_state=42`.

## License

MIT. See [`LICENSE`](LICENSE).

<br>

---

<br>

# 🇪🇸 Versión en español

# Predicción de la Demanda Horaria de Bicicletas

Estudio de regresión sobre 17.379 horas de registros de bicicletas compartidas.
El objetivo es predecir cuántas bicicletas se alquilan en una hora determinada a
partir de las condiciones meteorológicas y de calendario.

> **Contexto académico.** Este es un ejercicio desarrollado como primer proyecto
> de *Principios de Machine Learning* para la **Maestría en Inteligencia
> Artificial (MAIA)** de la **Universidad de los Andes**, Bogotá, Colombia.

**🇬🇧 [English version](#predicting-hourly-bike-rental-demand)**

## Resumen

Me propuse predecir los alquileres horarios de bicicletas en Washington D.C. a
partir de condiciones meteorológicas y de calendario, y averiguar hasta dónde
pueden llevarte esas condiciones por sí solas. Construí cuatro modelos —una
línea base de la media, regresión lineal, Ridge/Lasso y un bosque aleatorio—,
cada uno motivado por un fallo concreto del anterior.

**Ganó el bosque aleatorio: RMSE 120,8, MAE 87,3, R² 0,539 sobre el conjunto de
prueba reservado.** Frente a la desviación estándar del propio objetivo, de 178
alquileres, eso elimina el **32%** del error que se obtiene sin saber más que el
promedio. Una hora típica sigue prediciéndose con un error de unas **87
bicicletas**, cuando la hora promedio registra 185 alquileres.

Lo más interesante que aprendí vino del análisis de errores, no de las
puntuaciones. **El 60% de las veinte peores predicciones son horas de
`Morning`** (mañana), que representan solo el 34% del conjunto de prueba, y
todas ellas son subestimaciones —algunas de 500 alquileres—. `Morning` es un
único bloque que abarca tanto el pico de desplazamientos de las 8 de la mañana
como unas tranquilas 10 de la mañana, porque la columna original `hr` fue
eliminada de este conjunto de datos aguas arriba. Los fallos del modelo se
concentran precisamente donde la información horaria ausente los habría
resuelto. Ese es un techo que ningún ajuste puede levantar, y resultó importar
mucho más que cualquier decisión de modelado que tomé.

## Datos

El conjunto de datos cubre el sistema Capital Bikeshare de Washington, D.C. Cada
fila es una hora, descrita por estación del año, día de la semana, clima,
temperatura, humedad y velocidad del viento, siendo el número de bicicletas
alquiladas la variable objetivo.

Diccionario completo de columnas y notas de calidad de datos:
[`data/README.md`](data/README.md).

Dos defectos de calidad de datos que encontré y que **no** figuraban en las
notas suministradas:

- **`windspeed` está parcialmente fabricada** — 2.180 valores (12,5%) son
  exactamente `0,00`, repartidos en solo 30 niveles distintos. Parece
  discretizada e imputada con ceros.
- **22 filas registran `hum` como exactamente `0,00`.** La humedad relativa cero
  real no se da en Washington D.C.; se trata de un sensor averiado. Esas filas
  promedian 34 alquileres y rompen una tendencia de humedad por lo demás
  limpiamente monótona.

## Enfoque

### 1. Exploración ([`01-exploratory-analysis.ipynb`](notebooks/01-exploratory-analysis.ipynb))

La variable objetivo presenta **asimetría a la derecha** (asimetría +1,28, media
189 frente a mediana 142). Probé una transformación logarítmica y la descarté:
`log1p` no reduce la asimetría, sino que la *invierte* a −0,82, y añade un sesgo
de inversión al reconvertir las predicciones a alquileres. Modelar el conteo
bruto resultó ser el mejor compromiso.

La temperatura es el predictor numérico más fuerte (r = +0,41), pero su relación
con la demanda **no es lineal**: los alquileres medios suben de 42 en el
intervalo más frío a 331 en torno a los 30–34 °C, y luego caen a 293 en el más
caluroso. La gente no pedalea con un frío glacial ni con un calor sofocante.
Esta única observación es la que después justificó probar un modelo no lineal.

`temp` y `atemp` correlacionan a **r = 0,988** — en la práctica, una misma
columna registrada dos veces.

### 2. Preparación ([`02-preprocessing.ipynb`](notebooks/02-preprocessing.ipynb))

Dividí 80/20 **antes de ajustar ningún transformador**, porque la media de un
escalador o la lista de categorías de un codificador aprendidas sobre todas las
filas filtran información de prueba al entrenamiento —lo que no mejora el
modelo, solo hace la medición menos fiable—.

Dos decisiones que merecen explicación:

- **`weekday` se codifica como categórica, no numérica.** Contiene enteros 0–6
  sin correspondencia publicada con nombres de días. Tratarla como cantidad
  pediría al modelo ajustar una recta a través de los días de la semana.
- **Conservé todos los niveles del one-hot en lugar de usar `drop="first"`.**
  Ambas opciones son incompatibles en scikit-learn: con
  `handle_unknown="ignore"` (necesario porque `Heavy Rain` tiene 3 filas y puede
  caer íntegramente a un lado de la partición), una categoría no vista y el
  nivel de referencia eliminado se codificarían ambos como todo ceros y serían
  indistinguibles. Elegí la robustez y dejé que Ridge manejara la colinealidad
  resultante —una decisión cuyas consecuencias se ven claramente en el siguiente
  cuaderno—.

El preprocesador se guarda **sin ajustar**, para que la validación cruzada del
cuaderno 03 lo reajuste en cada partición en lugar de puntuar cada partición de
validación con estadísticos derivados en parte de ella misma.

### 3. Modelos ([`03-modelling.ipynb`](notebooks/03-modelling.ipynb))

Cada modelo existe para corregir algo que el anterior hizo mal:

| Modelo | Motivado por |
| :--- | :--- |
| `DummyRegressor` | Nada — es el patrón con el que se juzga cualquier otra cifra |
| `LinearRegression` | La línea base ignora por completo las variables |
| `Ridge` / `Lasso` | `temp` y `atemp` son colineales a r = 0,988 |
| `RandomForest` | El efecto de la temperatura se invierte hacia los ~34 °C; ninguna recta se curva |

Todo el ajuste se hizo mediante validación cruzada de 5 particiones **sobre el
conjunto de entrenamiento**. El conjunto de prueba se tocó una sola vez, y sus
cifras se citan una sola vez.

## Resultados

Todas las cifras son resultados sobre el **conjunto de prueba**, calculados una
única vez.

| Modelo | RMSE entren. | **RMSE prueba** | MAE | R² | brecha entren./prueba |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Línea base (media) | 182,2 | **178,0** | 140,1 | −0,001 | −4,2 |
| Regresión lineal | 137,7 | **132,7** | 99,5 | 0,444 | −5,0 |
| Ridge (α = 31,6) | 137,7 | **132,7** | 99,5 | 0,444 | −5,0 |
| Lasso (α = 0,316) | 137,7 | **132,7** | 99,4 | 0,444 | −5,0 |
| **Bosque aleatorio** | 99,2 | **120,8** | **87,3** | **0,539** | +21,6 |

Parámetros del bosque aleatorio elegidos por validación cruzada:
`max_depth=12`, `min_samples_leaf=1`, `n_estimators=300`.

![Comparación de modelos](reports/figures/03-model-comparison.png)

### Tres hallazgos que las puntuaciones por sí solas no muestran

**La regularización no compró precisión, pero rescató la interpretabilidad.**
Ridge y Lasso igualaron a la regresión lineal simple hasta el decimal. Con 22
variables sobre 13.903 filas y una brecha entrenamiento/prueba *negativa*,
sencillamente no había sobreajuste que corregir. Lo que la regularización sí
arregló fue drástico: como conservé todos los niveles del one-hot, cada bloque
suma 1 en cada fila y es perfectamente colineal con el intercepto, de modo que
el solucionador sin penalización devolvió una solución arbitraria con
coeficientes en torno a **3,4 × 10¹⁴** —términos enormes de signo opuesto que se
cancelan—. Las predicciones no se vieron afectadas; la interpretabilidad quedó
destruida. La penalización de Ridge selecciona la solución de norma mínima entre
infinitas equivalentes, y el coeficiente mayor baja a **97,4**.

Ridge además hizo exactamente lo que debe con el par colineal de temperatura:
`temp`/`atemp` pasaron de 40,1 / 22,0 a **38,4 / 23,6**, contraídos el uno hacia
el otro. Lasso, por su parte, anuló **6 de 22** coeficientes, incluido
`weathersit_Heavy Rain` —concluyendo correctamente que no había nada que
aprender de 3 filas—.

**La franja horaria domina sobre todo lo demás.** Importancia por permutación de
52,2, más del doble que la siguiente variable.

![Importancia por permutación](reports/figures/03-permutation-importance.png)

Un resultado aquí invirtió el análisis exploratorio: **`weekday` (7,96) supera a
`weathersit` (3,67)**, pese a parecer casi plana en el AED (una diferencia de 19
alquileres entre los siete días). La explicación es que los diagramas de caja
miden efectos *marginales*, mientras que el bosque puede usar `weekday` en
**interacción** con `time_of_day` —mañanas de fin de semana que se comportan
distinto a las de entre semana—. Un diagrama de caja plano no prueba que una
variable sea inútil.

**Los modelos lineales predicen valores imposibles.** Cerca del **4% de sus
predicciones son números negativos de bicicletas** (el mínimo: −119,5), una
consecuencia estructural de ajustar una función lineal no acotada a un conteo no
negativo. El bosque aleatorio promedia observaciones de entrenamiento, todas
≥ 1, así que no puede —su predicción más baja es +9,1—. No hizo falta recortar
nada.

![Residuos](reports/figures/03-residuals.png)

Los errores son **heterocedásticos**: el gráfico de residuos se abre en embudo,
y el error va del 33% de la demanda en las horas más concurridas al 534% en las
más tranquilas. Una única cifra de RMSE no describe bien ninguna hora real.

## Qué haría de otra manera

Ordenado según cuánto limita cada punto el resultado. Los dos primeros son
**estructurales** —no se arreglan con más ajuste—:

1. **Recuperar `hr` del original de UCI.** `dteday` y `hr` fueron eliminadas
   aguas arriba, dejando `time_of_day` como un sustituto de 3 niveles de la
   variable más informativa que existe en la predicción de demanda de
   bicicletas. El análisis de errores cuantificó el coste con precisión: el 60%
   de los veinte peores errores son horas de `Morning`, todas subestimaciones,
   porque un único bloque debe cubrir tanto el pico de las 8 como unas
   tranquilas 10 de la mañana. **Esta es la restricción determinante de todo el
   proyecto**, y corregirla importaría casi con seguridad más que todas mis
   decisiones de modelado juntas.

2. **Partir por tiempo, no al azar — y esperar una puntuación peor.** Las filas
   son horas consecutivas y están fuertemente autocorrelacionadas, pero una
   partición aleatoria dispersa horas vecinas a ambos lados, permitiendo que un
   árbol profundo memorice en parte a través de esa correlación. La brecha de
   +21,6 del bosque es coherente con ello, frente al −5,0 de todos los modelos
   lineales. **Por tanto, el 120,8 reportado es algo optimista.** Una partición
   ordenada temporalmente es imposible aquí, porque las columnas necesarias para
   ordenar los datos por tiempo son precisamente las que se eliminaron.

3. **Ignorar cualquier cosa que este proyecto parezca decir sobre la lluvia
   fuerte.** `Heavy Rain` tiene 3 filas de 17.379 —2 en entrenamiento, 1 en
   prueba—. Lasso anuló su coeficiente por completo, que era la conclusión
   correcta.

4. **Eliminar `atemp`.** Con r = 0,988 respecto a `temp` no aporta nada y
   confunde activamente tanto los coeficientes como el ranking de importancia
   —su importancia por permutación de 9,39 la subestima, porque barajarla apenas
   perjudica mientras `temp` siga portando la misma información—.

5. **Probar gradient boosting, o un objetivo de Poisson** que respete que la
   variable objetivo es un conteo no negativo, antes de concluir que 120,8 es el
   techo para este conjunto de variables.

## Estructura del repositorio

```
├── data/
│   ├── raw/            # el conjunto de datos tal como se recibió, solo lectura
│   └── processed/      # generado, no versionado
├── notebooks/
│   ├── 01-exploratory-analysis.ipynb
│   ├── 02-preprocessing.ipynb
│   └── 03-modelling.ipynb
├── reports/figures/    # gráficos exportados usados en este README
├── src/data.py         # utilidades compartidas de carga
└── NOTES.md            # bitácora de trabajo: decisiones, callejones sin salida, dudas
```

## Cómo ejecutarlo

```bash
git clone https://github.com/<tu-usuario>/bike-sharing-demand.git
cd bike-sharing-demand

python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash); usa .venv/bin/activate en macOS o Linux
pip install -r requirements.txt

jupyter lab
```

Ejecuta los cuadernos en orden numérico. El cuaderno 02 escribe la partición
entrenamiento/prueba que lee el 03, por lo que el 03 fallará si no se ha
ejecutado antes el 02.

Todos los resultados anteriores son reproducibles: la partición, la validación
cruzada y el bosque usan `random_state=42`.

## Licencia

MIT. Ver [`LICENSE`](LICENSE).
