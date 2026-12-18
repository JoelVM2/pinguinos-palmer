import pickle
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from datos import ESPECIES, ajustar_preprocesado, cargar_datos, dividir, transformar

CARPETA_MODELOS = Path(__file__).parent / 'modelos'

MODELOS = {
    'regresion_logistica': LogisticRegression(max_iter=1000),
    'svm': SVC(kernel='rbf', C=1.0),
    'arbol_decision': DecisionTreeClassifier(max_depth=4, random_state=1),
    'knn': KNeighborsClassifier(n_neighbors=5),
}


def main():
    df = cargar_datos()
    print('Pingüinos tras eliminar los NA:', len(df))
    x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = dividir(df)
    print('Entrenamiento:', len(x_entrenamiento), '| Prueba:', len(x_prueba))

    escalador, vectorizador = ajustar_preprocesado(x_entrenamiento)
    matriz_entrenamiento = transformar(x_entrenamiento, escalador, vectorizador)
    matriz_prueba = transformar(x_prueba, escalador, vectorizador)
    print('Columnas tras la codificación one-hot:', list(vectorizador.get_feature_names_out()))

    CARPETA_MODELOS.mkdir(exist_ok=True)
    for nombre, modelo in MODELOS.items():
        modelo.fit(matriz_entrenamiento, y_entrenamiento)
        exactitud = modelo.score(matriz_prueba, y_prueba)
        print(f'{nombre}: exactitud en prueba = {exactitud:.4f}')
        with open(CARPETA_MODELOS / f'{nombre}.pkl', 'wb') as fichero:
            pickle.dump({'escalador': escalador, 'vectorizador': vectorizador, 'modelo': modelo, 'especies': ESPECIES}, fichero)
    print('Modelos serializados en', CARPETA_MODELOS)


if __name__ == '__main__':
    main()
