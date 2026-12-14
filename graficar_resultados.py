
import csv
from pathlib import Path

import matplotlib.pyplot as plt


# Rutas de los archivos.
RUTA_CSV = Path("resultados/historial_generaciones.csv")
CARPETA_GRAFICAS = Path("resultados/graficas")


def cargar_historial():
    """Carga los resultados del entrenamiento desde el CSV."""
    with RUTA_CSV.open("r", newline="", encoding="utf-8") as archivo:
        lector = csv.DictReader(archivo)

        generaciones = []
        mejor_aptitud = []
        aptitud_promedio = []
        mejor_historica = []

        for fila in lector:
            generaciones.append(int(fila["generacion"]))
            mejor_aptitud.append(float(fila["mejor_aptitud"]))
            aptitud_promedio.append(float(fila["aptitud_promedio"]))
            mejor_historica.append(float(fila["mejor_historica"]))

    return generaciones, mejor_aptitud, aptitud_promedio, mejor_historica


def guardar_grafica(generaciones, valores, titulo, etiqueta, nombre_archivo):
    """Genera y guarda una gráfica."""
    plt.figure(figsize=(10, 5))

    plt.plot(generaciones, valores, marker="o", linewidth=2, label=etiqueta)

    plt.title(titulo)
    plt.xlabel("Generación")
    plt.ylabel("Aptitud")
    plt.xticks(generaciones)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.savefig(CARPETA_GRAFICAS / nombre_archivo, dpi=300)
    plt.close()


def main():
    if not RUTA_CSV.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {RUTA_CSV}"
        )

    CARPETA_GRAFICAS.mkdir(parents=True, exist_ok=True)

    generaciones, mejor, promedio, historica = cargar_historial()

    guardar_grafica(
        generaciones,
        mejor,
        "Mejor aptitud por generación",
        "Mejor aptitud",
        "mejor_aptitud.png"
    )

    guardar_grafica(
        generaciones,
        promedio,
        "Aptitud promedio por generación",
        "Aptitud promedio",
        "aptitud_promedio.png"
    )

    guardar_grafica(
        generaciones,
        historica,
        "Mejor aptitud histórica",
        "Mejor aptitud histórica",
        "mejor_historica.png"
    )

    print("Gráficas generadas correctamente.")
    print(f"Ubicación: {CARPETA_GRAFICAS.resolve()}")


if __name__ == "__main__":
    main()
