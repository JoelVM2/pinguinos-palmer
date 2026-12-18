import json

import requests

SERVICIOS = {
    'regresion_logistica': 'http://127.0.0.1:5001/predecir',
    'svm': 'http://127.0.0.1:5002/predecir',
    'arbol_decision': 'http://127.0.0.1:5003/predecir',
    'knn': 'http://127.0.0.1:5004/predecir',
}

PINGUINOS = {
    'Pingüino 1 (se espera Adelie)': {
        'island': 'Torgersen',
        'bill_length_mm': 39.1,
        'bill_depth_mm': 18.7,
        'flipper_length_mm': 181,
        'body_mass_g': 3750,
        'sex': 'Male',
    },
    'Pingüino 2 (se espera Gentoo)': {
        'island': 'Biscoe',
        'bill_length_mm': 47.5,
        'bill_depth_mm': 14.2,
        'flipper_length_mm': 209,
        'body_mass_g': 4600,
        'sex': 'Female',
    },
}


def main():
    for modelo, url in SERVICIOS.items():
        print('=' * 70)
        print('Modelo:', modelo, '->', url)
        for descripcion, pinguino in PINGUINOS.items():
            respuesta = requests.post(url, json=pinguino, timeout=10)
            print()
            print(descripcion)
            print('Petición :', json.dumps(pinguino, ensure_ascii=False))
            print('Respuesta:', respuesta.status_code, json.dumps(respuesta.json(), ensure_ascii=False))


if __name__ == '__main__':
    main()
