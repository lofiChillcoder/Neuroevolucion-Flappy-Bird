import numpy as np

from entorno_flappy_bird import (
    EntornoFlappyBird,
    ACCION_ALETEAR,
    ACCION_NADA
)
from red_neuronal import RedNeuronal

BONIFICACION_TUBERIA = 100
UMBRAL_ALETEO = 0.5

def evaluar_solucion(parametros, semillas):
    parametros = np.asarray(parametros, dtype=float)

    if parametros.shape != (RedNeuronal.NUM_PARAMETROS,):
        raise ValueError(
            f"La solucion debe tener 25 parámetros"
        )

    if not np.all(np.isfinite(parametros)):
        raise ValueError("La solucion contiene valores no finitos")

    
    semillas = tuple(semillas)

    if not semillas:
        raise ValueError("Se necesita al menos una semilla")

    red = RedNeuronal(parametros)
    aptitudes = []

    for semilla in semillas:

        entorno = EntornoFlappyBird()
        entorno.reiniciar(semilla)

        while not entorno.terminado:

            entradas = entorno.obtener_estado()
            salida = red.predecir(entradas)

            accion = (
                ACCION_ALETEAR
                if salida >= UMBRAL_ALETEO
                else ACCION_NADA
            )

            entorno.ejecutar_paso(accion)

        aptitud = (
            entorno.fotogramas_sobrevividos
            + BONIFICACION_TUBERIA * entorno.tuberias_superadas
        )

        aptitudes.append(aptitud)

    return float(np.mean(aptitudes))

