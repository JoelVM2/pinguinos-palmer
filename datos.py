import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer

COLUMNAS_NUMERICAS = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
COLUMNAS_CATEGORICAS = ['island', 'sex']
ESPECIES = ['Adelie', 'Chinstrap', 'Gentoo']


def cargar_datos():
    df = sns.load_dataset('penguins')
    df = df.dropna().reset_index(drop=True)
    df['especie_num'] = df['species'].map({nombre: i for i, nombre in enumerate(ESPECIES)})
    return df


def dividir(df):
    caracteristicas = df[COLUMNAS_NUMERICAS + COLUMNAS_CATEGORICAS]
    objetivo = df['especie_num']
    return train_test_split(caracteristicas, objetivo, test_size=0.2, random_state=1, stratify=objetivo)


def ajustar_preprocesado(x_entrenamiento):
    escalador = StandardScaler()
    escalador.fit(x_entrenamiento[COLUMNAS_NUMERICAS])
    vectorizador = DictVectorizer(sparse=False)
    vectorizador.fit(aplicar_escalado(x_entrenamiento, escalador).to_dict(orient='records'))
    return escalador, vectorizador


def aplicar_escalado(x, escalador):
    x = x.copy()
    x[COLUMNAS_NUMERICAS] = escalador.transform(x[COLUMNAS_NUMERICAS])
    return x


def transformar(x, escalador, vectorizador):
    return vectorizador.transform(aplicar_escalado(x, escalador).to_dict(orient='records'))
