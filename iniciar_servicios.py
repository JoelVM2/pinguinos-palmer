import subprocess
import sys
import time

SERVICIOS = ['servicio_regresion_logistica.py', 'servicio_svm.py', 'servicio_arbol_decision.py', 'servicio_knn.py']

if __name__ == '__main__':
    procesos = [subprocess.Popen([sys.executable, servicio]) for servicio in SERVICIOS]
    print('Servicios iniciados en los puertos 5001, 5002, 5003 y 5004. Pulsa Ctrl+C para pararlos.')
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        for proceso in procesos:
            proceso.terminate()
