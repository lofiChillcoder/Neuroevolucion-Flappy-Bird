#Entorno de Flappy bird sin gráficos (simulador)

import numpy as np

ANCHO = 480                   # ancho de la pantalla (unidades del juego)
ALTO = 480                    # alto; y=0 es el techo y y=ALTO es el suelo
PASOS_POR_SEGUNDO = 60        # 1 paso = 1 fotograma = 1/60 s simulados
LIMITE_PASOS = 5000           # evita partidas infinitas

PAJARO_X = 90                 # posicion horizontal fija del pajaro
SEMITAMANO_PAJARO = 12        # caja de colision de 24 x 24
GRAVEDAD = 0.45               # aumenta la velocidad de caida en cada paso
VELOCIDAD_ALETEO = -6.5       # negativa = hacia arriba (y crece hacia abajo)
VELOCIDAD_CAIDA_MAXIMA = 8.5  # el pajaro no cae mas rapido que esto

VELOCIDAD_TUBERIAS = 3.5      # desplazamiento horizontal por paso
ANCHO_TUBERIA = 60
ALTO_HUECO = 180              # espacio libre entre tuberia superior e inferior
SEPARACION_TUBERIAS = 220     # distancia entre bordes delanteros consecutivos
PRIMERA_TUBERIA_X = 300
CENTRO_HUECO_MIN = 140        # el centro del hueco se sortea en [140, 340)
CENTRO_HUECO_MAX = 340

ACCION_NADA = 0
ACCION_ALETEAR = 1

class Tuberia:

    def __init__(self, x, centro_hueco):
        self.x = x
        self.centro_hueco = centro_hueco
        self.superada = False

    def borde_derecho(self):
        return self.x + ANCHO_TUBERIA
    
    def limite_superior_hueco(self):
        return self.centro_hueco - ALTO_HUECO / 2

    def limite_inferior_hueco(self):
        return self.centro_hueco + ALTO_HUECO / 2

class EntornoFlappyBird:
    def __init__(self):
        self.reiniciar(0)

    #Deja el juego en su estado inicial con la misma semilla = misma partida
    def reiniciar(self, semilla):
        self.generador = np.random.default_rng(semilla)
        self.y = ALTO / 2
        self.velocidad = 0.0
        self.tuberias = [Tuberia(PRIMERA_TUBERIA_X, self._sortear_centro())]
        self._completar_tuberias()
        self.pasos_ejecutados = 0         # incluye el paso fatal
        self.fotogramas_sobrevividos = 0  # NO incluye el paso fatal
        self.tuberias_superadas = 0
        self.terminado = False
        self.motivo_terminacion = None

    #4 entradas de la RNA normalizadas
    def obtener_estado(self):
        siguiente = self._siguiente_tuberia()
        return np.array([
            self.y / ALTO,
            self.velocidad / VELOCIDAD_CAIDA_MAXIMA,
            (siguiente.x - PAJARO_X) / ANCHO,
            (self.y - siguiente.centro_hueco) / ALTO,
        ])

    def ejecutar_paso(self, accion):
        if accion not in (ACCION_NADA, ACCION_ALETEAR):
            raise ValueError("La accion debe ser 0 (nada) o 1 (aletear)")
        if self.terminado:
            return True

        #fisica del pajaro: 
        if accion == ACCION_ALETEAR:
            self.velocidad = VELOCIDAD_ALETEO
        self.velocidad = min(self.velocidad + GRAVEDAD, VELOCIDAD_CAIDA_MAXIMA)
        self.y = self.y + self.velocidad

        #dinamica de las tuberías
        for tuberia in self.tuberias:
            tuberia.x = tuberia.x - VELOCIDAD_TUBERIAS
        self.pasos_ejecutados = self.pasos_ejecutados + 1

        #el paso por colisión no cuenta como sobrevivido
        if self._hay_colision():
            self.terminado = True
            self.motivo_terminacion = "colision"
            return True

        self.fotogramas_sobrevividos = self.fotogramas_sobrevividos + 1
        for tuberia in self.tuberias:
            if (not tuberia.superada
                    and tuberia.borde_derecho() < PAJARO_X - SEMITAMANO_PAJARO):
                tuberia.superada = True
                self.tuberias_superadas = self.tuberias_superadas + 1

        self.tuberias = [t for t in self.tuberias if t.borde_derecho() > 0]
        self._completar_tuberias()

        if self.fotogramas_sobrevividos >= LIMITE_PASOS:
            self.terminado = True
            self.motivo_terminacion = "limite"
        return self.terminado

    def _sortear_centro(self):
        return self.generador.uniform(CENTRO_HUECO_MIN, CENTRO_HUECO_MAX)

    def _completar_tuberias(self):
        while self.tuberias[-1].x < ANCHO:
            x_nueva = self.tuberias[-1].x + SEPARACION_TUBERIAS
            self.tuberias.append(Tuberia(x_nueva, self._sortear_centro()))

    #próxima tubería que el pájaro debe superar
    def _siguiente_tuberia(self):
        for tuberia in self.tuberias:
            if not tuberia.superada:
                return tuberia
        return self.tuberias[-1]

    def _hay_colision(self):
        arriba = self.y - SEMITAMANO_PAJARO
        abajo = self.y + SEMITAMANO_PAJARO
        if arriba < 0 or abajo > ALTO:
            return True
        for tuberia in self.tuberias:
            se_cruzan_en_x = (tuberia.x < PAJARO_X + SEMITAMANO_PAJARO
                              and tuberia.borde_derecho() > PAJARO_X - SEMITAMANO_PAJARO)
            if se_cruzan_en_x:
                if (arriba < tuberia.limite_superior_hueco()
                        or abajo > tuberia.limite_inferior_hueco()):
                    return True
        return False