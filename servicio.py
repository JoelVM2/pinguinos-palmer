import pickle
import sys
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request

from datos import COLUMNAS_CATEGORICAS, COLUMNAS_NUMERICAS, transformar

CARPETA_MODELOS = Path(__file__).parent / 'modelos'
CAMPOS = COLUMNAS_NUMERICAS + COLUMNAS_CATEGORICAS


def crear_app(nombre_modelo):
    with open(CARPETA_MODELOS / f'{nombre_modelo}.pkl', 'rb') as fichero:
        paquete = pickle.load(fichero)
    escalador, vectorizador = paquete['escalador'], paquete['vectorizador']
    modelo, especies = paquete['modelo'], paquete['especies']

    app = Flask(nombre_modelo)

    @app.route('/')
    def inicio():
        return jsonify({'modelo': nombre_modelo, 'campos': CAMPOS})

    @app.route('/predecir', methods=['POST'])
    def predecir():
        datos = request.get_json(silent=True)
        if not datos or any(campo not in datos for campo in CAMPOS):
            return jsonify({'error': 'Faltan campos', 'campos': CAMPOS}), 400
        x = pd.DataFrame([datos])[CAMPOS]
        matriz = transformar(x, escalador, vectorizador)
        clase = int(modelo.predict(matriz)[0])
        respuesta = {'modelo': nombre_modelo, 'especie': especies[clase], 'clase': clase}
        if hasattr(modelo, 'predict_proba'):
            probabilidades = modelo.predict_proba(matriz)[0]
            respuesta['probabilidades'] = {especie: round(float(p), 4) for especie, p in zip(especies, probabilidades)}
        return jsonify(respuesta)

    return app


def ejecutar(nombre_modelo, puerto):
    crear_app(nombre_modelo).run(host='127.0.0.1', port=puerto)


if __name__ == '__main__':
    ejecutar(sys.argv[1], int(sys.argv[2]))
