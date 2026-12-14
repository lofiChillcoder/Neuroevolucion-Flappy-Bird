import csv
import json
from pathlib import Path

from algoritmo_genetico import AlgoritmoGenetico


# Configuración del entrenamiento
SEMILLAS_ENTRENAMIENTO = (101, 202, 303)
SEMILLA_ALEATORIA = 42
NUMERO_GENERACIONES = 30

DIRECTORIO_RESULTADOS = Path("resultados")

def guardar_historial_csv(historial):
    DIRECTORIO_RESULTADOS.mkdir(parents=True, exist_ok=True)

    ruta = DIRECTORIO_RESULTADOS / "historial_generaciones.csv"

    with open(ruta, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(
            archivo,
            fieldnames=[
                "generacion",
                "mejor_aptitud",
                "aptitud_promedio",
                "mejor_historica"
            ]
        )

        escritor.writeheader()

        numero_generaciones = len(historial["mejor_aptitud"])

        for generacion in range(numero_generaciones):
            escritor.writerow({
                "generacion": generacion,
                "mejor_aptitud": historial["mejor_aptitud"][generacion],
                "aptitud_promedio": historial["aptitud_promedio"][generacion],
                "mejor_historica": historial["mejor_historica"][generacion]
            })

def guardar_mejor_solucion(resultado):
    datos = {
        "parametros": resultado["mejor_solucion"].tolist(),
        "mejor_aptitud": resultado["mejor_aptitud"],
        "semillas_entrenamiento": list(SEMILLAS_ENTRENAMIENTO),
        "semilla_aleatoria": SEMILLA_ALEATORIA,
        "numero_generaciones": NUMERO_GENERACIONES
    }

    ruta = DIRECTORIO_RESULTADOS / "mejor_solucion.json"

    with open(ruta, "w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, indent=4, ensure_ascii=False)

def guardar_resumen(resultado):
    ruta = DIRECTORIO_RESULTADOS / "resumen_entrenamiento.txt"

    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write("RESUMEN DEL ENTRENAMIENTO\n")
        archivo.write("=========================\n\n")

        archivo.write(f"Generaciones: {NUMERO_GENERACIONES}\n")
        archivo.write(f"Tamaño de población: 30\n")
        archivo.write(f"Semillas de entrenamiento: {SEMILLAS_ENTRENAMIENTO}\n")
        archivo.write(f"Semilla aleatoria: {SEMILLA_ALEATORIA}\n\n")

        archivo.write(f"Mejor aptitud obtenida: {resultado['mejor_aptitud']:.2f}\n")
        archivo.write(
            f"Tiempo de ejecución: {resultado['tiempo_ejecucion']:.2f} segundos\n"
        )


def main():
    algoritmo = AlgoritmoGenetico(
        tamano_poblacion=30,
        semillas=SEMILLAS_ENTRENAMIENTO,
        semilla_aleatoria=SEMILLA_ALEATORIA
    )

    print("Iniciando entrenamiento del algoritmo genetico...")

    resultado = algoritmo.ejecutar(NUMERO_GENERACIONES)

    guardar_historial_csv(resultado["historial"])
    guardar_mejor_solucion(resultado)
    guardar_resumen(resultado)

    print("\nEntrenamiento finalizado.")
    print(f"Generaciones evolutivas: {NUMERO_GENERACIONES}")
    print(f"Registros: {len(resultado['historial']['mejor_aptitud'])}")
    print(f"Mejor aptitud: {resultado['mejor_aptitud']:.2f}")
    print(f"Tiempo de ejecucion: {resultado['tiempo_ejecucion']:.2f} segundos")
    print(f"Resultados guardados en: {DIRECTORIO_RESULTADOS}")


if __name__ == "__main__":
    main()
