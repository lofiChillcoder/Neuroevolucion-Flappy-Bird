
import csv
import json
from pathlib import Path

import numpy as np

from red_neuronal import RedNeuronal
from entorno_flappy_bird import (
    EntornoFlappyBird,
    ACCION_ALETEAR,
    ACCION_NADA
)
from funcion_aptitud import UMBRAL_ALETEO, BONIFICACION_TUBERIA


# Configuración de la evaluación.
SEMILLAS_EVALUACION = range(2001, 2011)
SEMILLA_RNA_ALEATORIA = 999

RUTA_SOLUCION = Path("resultados/mejor_solucion.json")
DIRECTORIO_RESULTADOS = Path("resultados")


def cargar_solucion():
    """Carga los parámetros de la RNA optimizada."""
    with RUTA_SOLUCION.open("r", encoding="utf-8") as archivo:
        datos = json.load(archivo)

    return np.array(datos["parametros"], dtype=float)


def evaluar_rna(parametros, semilla, tipo):
    """Evalúa una RNA en una partida y devuelve sus métricas."""
    red = RedNeuronal(parametros)

    entorno = EntornoFlappyBird()
    entorno.reiniciar(semilla)

    while not entorno.terminado:
        estado = entorno.obtener_estado()
        salida = red.predecir(estado)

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

    return {
        "tipo_rna": tipo,
        "semilla": semilla,
        "fotogramas_sobrevividos": entorno.fotogramas_sobrevividos,
        "tuberias_superadas": entorno.tuberias_superadas,
        "aptitud": aptitud,
        "motivo_terminacion": entorno.motivo_terminacion
    }


def guardar_resultados(resultados):
    """Guarda los resultados individuales y el resumen."""
    ruta_csv = DIRECTORIO_RESULTADOS / "evaluacion_comparativa.csv"

    with ruta_csv.open("w", newline="", encoding="utf-8") as archivo:
        campos = [
            "tipo_rna",
            "semilla",
            "fotogramas_sobrevividos",
            "tuberias_superadas",
            "aptitud",
            "motivo_terminacion"
        ]

        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(resultados)

    resumen = {}

    for tipo in ("aleatoria", "optimizada"):
        registros = [
            r for r in resultados if r["tipo_rna"] == tipo
        ]

        resumen[tipo] = {
            "aptitud_promedio": float(np.mean(
                [r["aptitud"] for r in registros]
            )),
            "fotogramas_promedio": float(np.mean(
                [r["fotogramas_sobrevividos"] for r in registros]
            )),
            "tuberias_promedio": float(np.mean(
                [r["tuberias_superadas"] for r in registros]
            )),
            "aptitud_minima": int(min(
                r["aptitud"] for r in registros
            )),
            "aptitud_maxima": int(max(
                r["aptitud"] for r in registros
            ))
        }

    ruta_json = DIRECTORIO_RESULTADOS / "resumen_evaluacion.json"

    with ruta_json.open("w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=4, ensure_ascii=False)

    return resumen


def main():
    DIRECTORIO_RESULTADOS.mkdir(parents=True, exist_ok=True)

    print("Iniciando evaluación comparativa...")

    parametros_optimizados = cargar_solucion()

    generador = np.random.default_rng(SEMILLA_RNA_ALEATORIA)
    parametros_aleatorios = generador.uniform(
        -1.0,
        1.0,
        size=RedNeuronal.NUM_PARAMETROS
    )

    resultados = []

    for semilla in SEMILLAS_EVALUACION:
        print(f"Evaluando semilla {semilla}...")

        resultados.append(
            evaluar_rna(parametros_aleatorios, semilla, "aleatoria")
        )

        resultados.append(
            evaluar_rna(parametros_optimizados, semilla, "optimizada")
        )

    resumen = guardar_resultados(resultados)

    print("\nEVALUACIÓN FINALIZADA")
    print("=" * 45)

    for tipo, datos in resumen.items():
        print(f"\nRNA {tipo.upper()}")
        print(f"Aptitud promedio: {datos['aptitud_promedio']:.2f}")
        print(f"Fotogramas promedio: {datos['fotogramas_promedio']:.2f}")
        print(f"Tuberías promedio: {datos['tuberias_promedio']:.2f}")

    print("\nArchivos guardados en:", DIRECTORIO_RESULTADOS)


if __name__ == "__main__":
    main()
