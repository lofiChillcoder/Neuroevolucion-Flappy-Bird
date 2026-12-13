import numpy as np


class RedNeuronal:

    NUM_ENTRADAS = 4
    NUM_NEURONAS_OCULTAS = 4
    NUM_SALIDAS = 1
    NUM_PARAMETROS = 25

    def __init__(self, parametros):
        parametros = np.asarray(parametros, dtype=float)

        if parametros.size != self.NUM_PARAMETROS:
            raise ValueError(
                f"La RNA necesita {self.NUM_PARAMETROS} parametros."
            )

        self.parametros = parametros

        self.pesos_entrada_oculta = parametros[:16].reshape(4, 4) 
        self.sesgos_ocultos = parametros[16:20] 
        self.pesos_oculta_salida = parametros[20:24]
        self.sesgo_salida = parametros[24]

    
    def predecir(self, entradas):
        entradas = np.asarray(entradas, dtype=float)

        if entradas.shape != (self.NUM_ENTRADAS,):
            raise ValueError("La RNA necesita exactamente 4 entradas.")

        z_ocultas = entradas @ self.pesos_entrada_oculta + self.sesgos_ocultos
        activaciones_ocultas = np.tanh(z_ocultas)

        z_salida = activaciones_ocultas @ self.pesos_oculta_salida + self.sesgo_salida
        salida = 1 / (1 + np.exp(-z_salida))

        return float(salida)

