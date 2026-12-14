
import numpy as np
from time import perf_counter

from funcion_aptitud import evaluar_solucion
from red_neuronal import RedNeuronal


LIMITE_INFERIOR = -1.0
LIMITE_SUPERIOR = 1.0
TAMANO_TORNEO = 3
PROBABILIDAD_CRUCE = 0.8
PROBABILIDAD_MUTACION = 0.1
DESVIACION_ESTANDAR_MUTACION = 0.3
NUM_ELITISTAS = 1


class AlgoritmoGenetico:

    def __init__(
        self,
        tamano_poblacion=30,
        semillas=(101, 202, 303),
        semilla_aleatoria=42
    ):
        self.tamano_poblacion = tamano_poblacion
        self.semillas = tuple(semillas)

        if self.tamano_poblacion < TAMANO_TORNEO:
            raise ValueError(
                f"La poblacion debe tener al menos {TAMANO_TORNEO} individuos."
            )

        if not self.semillas:
            raise ValueError("Se necesita al menos una semilla.")

        self.generador = np.random.default_rng(semilla_aleatoria)

        self.poblacion = self.crear_poblacion_inicial()
        self.aptitudes = []
        self.historial = {
            "mejor_aptitud": [],
            "aptitud_promedio": [],
            "mejor_historica": []
        }

        self.mejor_solucion = None
        self.mejor_aptitud = float("-inf")

    def crear_poblacion_inicial(self):
        return self.generador.uniform(
            LIMITE_INFERIOR,
            LIMITE_SUPERIOR,
            size=(
                self.tamano_poblacion,
                RedNeuronal.NUM_PARAMETROS
            )
        )

    def evaluar_poblacion(self):
        self.aptitudes = []

        for cromosoma in self.poblacion:
            aptitud = evaluar_solucion(cromosoma, self.semillas)
            self.aptitudes.append(aptitud)

        self.aptitudes = np.asarray(self.aptitudes, dtype=float)

        return self.aptitudes

    def registrar_generacion(self):
        mejor_actual = float(np.max(self.aptitudes))
        promedio_actual = float(np.mean(self.aptitudes))

        if mejor_actual > self.mejor_aptitud:
            self.mejor_aptitud = mejor_actual
            self.mejor_solucion = self.obtener_mejor_individuo()

        self.historial["mejor_aptitud"].append(mejor_actual)
        self.historial["aptitud_promedio"].append(promedio_actual)
        self.historial["mejor_historica"].append(self.mejor_aptitud)


    def seleccionar_por_torneo(self):
        if len(self.aptitudes) != len(self.poblacion):
            raise RuntimeError(
                "Primero se debe evaluar la poblacion."
            )

        indices = self.generador.choice(
            self.tamano_poblacion,
            size=TAMANO_TORNEO,
            replace=False
        )

        indice_ganador = indices[
            np.argmax(self.aptitudes[indices])
        ]

        return self.poblacion[indice_ganador].copy()

    def cruzar(self, padre1, padre2):
        if self.generador.random() > PROBABILIDAD_CRUCE:
            return padre1.copy(), padre2.copy()

        alfa = self.generador.uniform(0, 1)

        hijo1 = alfa * padre1 + (1 - alfa) * padre2
        hijo2 = alfa * padre2 + (1 - alfa) * padre1

        return hijo1, hijo2

    def mutar(self, cromosoma):
        cromosoma_mutado = cromosoma.copy()

        mascara = (
            self.generador.random(cromosoma_mutado.shape)
            < PROBABILIDAD_MUTACION
        )

        perturbaciones = self.generador.normal(
            loc=0,
            scale=DESVIACION_ESTANDAR_MUTACION,
            size=cromosoma_mutado.shape
        )

        cromosoma_mutado[mascara] += perturbaciones[mascara]

        return cromosoma_mutado
    
    def obtener_mejor_individuo(self):
        if len(self.aptitudes) != len(self.poblacion):
            raise RuntimeError(
                "Primero se debe evaluar la poblacion."
            )

        indice_mejor = np.argmax(self.aptitudes)

        return self.poblacion[indice_mejor].copy()
    
    def crear_nueva_generacion(self):
        nueva_poblacion = np.empty_like(self.poblacion)

        nueva_poblacion[0] = self.obtener_mejor_individuo()

        indice = NUM_ELITISTAS

        while indice < self.tamano_poblacion:

            padre1 = self.seleccionar_por_torneo()
            padre2 = self.seleccionar_por_torneo()

            hijo1, hijo2 = self.cruzar(padre1, padre2)

            hijo1 = self.mutar(hijo1)
            hijo2 = self.mutar(hijo2)

            nueva_poblacion[indice] = hijo1
            indice += 1

            if indice < self.tamano_poblacion:
                nueva_poblacion[indice] = hijo2
                indice += 1

        self.poblacion = nueva_poblacion
        self.aptitudes = []


    def ejecutar(self, numero_generaciones=30, al_finalizar_generacion=None):
        if numero_generaciones < 30:
            raise ValueError(
                "Se necesitan al menos 30 generaciones."
            )

        tiempo_inicio = perf_counter()
        tiempo_visualizacion = 0.0

        self.evaluar_poblacion()
        self.registrar_generacion()

        if al_finalizar_generacion is not None:
            inicio_visualizacion = perf_counter()

            al_finalizar_generacion(
                0,
                self.mejor_solucion.copy(),
                self.mejor_aptitud,
                float(np.mean(self.aptitudes)),
                self.mejor_aptitud
            )

            tiempo_visualizacion += perf_counter() - inicio_visualizacion

        for generacion in range(1, numero_generaciones + 1):
            self.crear_nueva_generacion()
            self.evaluar_poblacion()
            self.registrar_generacion()

            if al_finalizar_generacion is not None:
                inicio_visualizacion = perf_counter()

                al_finalizar_generacion(
                    generacion,
                    self.mejor_solucion.copy(),
                    self.mejor_aptitud,
                    float(np.mean(self.aptitudes)),
                    self.mejor_aptitud
                )

                tiempo_visualizacion += perf_counter() - inicio_visualizacion

        tiempo_total = perf_counter() - tiempo_inicio - tiempo_visualizacion

        return {
            "mejor_solucion": self.mejor_solucion.copy(),
            "mejor_aptitud": self.mejor_aptitud,
            "historial": self.historial,
            "tiempo_ejecucion": tiempo_total
        }



