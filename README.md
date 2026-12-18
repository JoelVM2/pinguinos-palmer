# Clasificación de pingüinos de Palmer con cuatro modelos y servicios Flask

Proyecto de la tarea 3.1 de Programació d'intel·ligència artificial. Se entrenan cuatro modelos de clasificación sobre el dataset de los pingüinos del archipiélago Palmer (`sns.load_dataset("penguins")`), se serializan y se despliegan, cada uno en su propio servicio web con Flask.

## Estructura

| Fichero | Para qué sirve |
|---|---|
| `datos.py` | Carga del dataset, eliminación de filas con NA, división 80 % / 20 %, escalado estándar y codificación one-hot con `DictVectorizer`. |
| `entrenar.py` | Entrena regresión logística, SVM, árbol de decisión y KNN, y los serializa en `modelos/`. |
| `servicio.py` | Código común de los servicios Flask. |
| `servicio_*.py` | Un servicio por modelo (puertos 5001 a 5004). |
| `iniciar_servicios.py` | Arranca los cuatro servicios a la vez. |
| `cliente.py` | Envía dos peticiones a cada modelo y muestra las respuestas. |
| `environment.yml` | Entorno Conda exportado. |

## Cómo se prepara el dataset

1. Se eliminan las filas con algún valor `NA` (quedan 333 pingüinos).
2. Se divide en 80 % de entrenamiento y 20 % de prueba.
3. La variable objetivo es `species`, convertida a número (Adelie 0, Chinstrap 1, Gentoo 2).
4. Las variables numéricas se normalizan con `StandardScaler`, con media y desviación calculadas **solo con el conjunto de entrenamiento** y aplicadas a los dos conjuntos.
5. Las variables categóricas (`island` y `sex`) se codifican en one-hot con `DictVectorizer`.

## Cómo ejecutarlo

```
conda env create -f environment.yml
conda activate pinguinos
python entrenar.py
python iniciar_servicios.py
python cliente.py
```

`iniciar_servicios.py` deja los cuatro servicios en marcha (hay que dejarlo abierto), y `cliente.py` se ejecuta en otra terminal.

## Servicios

Cada servicio responde a `POST /predecir` con un JSON con los campos `island`, `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g` y `sex`.

| Modelo | Puerto |
|---|---|
| Regresión logística | 5001 |
| SVM | 5002 |
| Árbol de decisión | 5003 |
| KNN | 5004 |

Los ficheros `.pkl` de `modelos/` los genera `entrenar.py` y los carga el servidor: son datos propios del proyecto, no hay que cargar ficheros `.pkl` de otras fuentes.
