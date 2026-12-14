
import json
from pathlib import Path

import numpy as np
import pygame

from algoritmo_genetico import AlgoritmoGenetico
from entorno_flappy_bird import (
    EntornoFlappyBird,
    ANCHO,
    ALTO,
    PAJARO_X,
    SEMITAMANO_PAJARO,
    ANCHO_TUBERIA,
    ACCION_NADA,
    ACCION_ALETEAR
)
from red_neuronal import RedNeuronal


DIRECTORIO_PROYECTO = Path(__file__).resolve().parent
DIRECTORIO_IMAGENES = DIRECTORIO_PROYECTO / "recursos" / "imagenes"
DIRECTORIO_SPRITES = DIRECTORIO_PROYECTO / "recursos" / "sprites"
ARCHIVO_MEJOR_SOLUCION = (
    DIRECTORIO_PROYECTO / "resultados" / "mejor_solucion.json"
)

ANCHO_PANEL = 280
ALTO_PANEL = ALTO
ANCHO_VENTANA = ANCHO + ANCHO_PANEL
ALTO_VENTANA = ALTO

FPS = 60
PASOS_POR_REPRODUCCION = 12

SEMILLAS_ENTRENAMIENTO = (101, 202, 303)
SEMILLA_ALEATORIA = 42
SEMILLA_DEMOSTRACION = 101
NUMERO_GENERACIONES = 30

UMBRAL_ALETEO = 0.5

BLANCO = (255, 255, 255)
NEGRO = (20, 20, 20)
GRIS = (190, 190, 190)
VERDE = (30, 190, 70)
ROJO = (230, 50, 50)
AMARILLO = (255, 220, 50)
AZUL_CIELO = (100, 190, 235)
FONDO_PANEL = (30, 35, 45)

pygame.init()

pantalla = pygame.display.set_mode(
    (ANCHO_VENTANA, ALTO_VENTANA)
)
pygame.display.set_caption("Neuroevolución - Flappy Bird")

reloj = pygame.time.Clock()
fuente = pygame.font.Font(None, 25)
fuente_titulo = pygame.font.Font(None, 34)

mostrar_colisiones = False


def cargar_imagen(ruta, dimensiones, transparencia=True):
    try:
        imagen = pygame.image.load(str(ruta))

        imagen = (
            imagen.convert_alpha()
            if transparencia
            else imagen.convert()
        )

        return pygame.transform.smoothscale(
            imagen,
            dimensiones
        )

    except (pygame.error, FileNotFoundError):
        return None


def cargar_recursos():
    fondo = cargar_imagen(
        DIRECTORIO_IMAGENES / "bg.png",
        (ANCHO, ALTO),
        transparencia=False
    )

    tuberia = pygame.image.load(
        str(DIRECTORIO_IMAGENES / "pipe.png")
    ).convert_alpha()

    pajaro = [
        cargar_imagen(
            DIRECTORIO_SPRITES / f"bird{i}.png",
            (51, 36)
        )
        for i in range(1, 4)
    ]

    tuberia_superior = pygame.transform.flip(
        tuberia,
        False,
        True
    )

    return fondo, tuberia, tuberia_superior, pajaro


def dibujar_fondo(fondo):
    if fondo is None:
        pantalla.fill(AZUL_CIELO)
    else:
        pantalla.blit(fondo, (0, 0))


def dibujar_tuberias(entorno, tuberia, tuberia_superior):
    for obstaculo in entorno.tuberias:
        x = int(obstaculo.x)

        limite_superior = int(
            obstaculo.limite_superior_hueco()
        )

        limite_inferior = int(
            obstaculo.limite_inferior_hueco()
        )

        alto_superior = max(1, limite_superior)
        alto_inferior = max(1, ALTO - limite_inferior)

        if tuberia is None:
            pygame.draw.rect(
                pantalla,
                VERDE,
                (x, 0, ANCHO_TUBERIA, alto_superior)
            )

            pygame.draw.rect(
                pantalla,
                VERDE,
                (
                    x,
                    limite_inferior,
                    ANCHO_TUBERIA,
                    alto_inferior
                )
            )
        else:
            imagen_superior = pygame.transform.smoothscale(
                tuberia_superior,
                (ANCHO_TUBERIA, alto_superior)
            )

            imagen_inferior = pygame.transform.smoothscale(
                tuberia,
                (ANCHO_TUBERIA, alto_inferior)
            )

            pantalla.blit(imagen_superior, (x, 0))
            pantalla.blit(
                imagen_inferior,
                (x, limite_inferior)
            )

        if mostrar_colisiones:
            pygame.draw.rect(
                pantalla,
                ROJO,
                (x, 0, ANCHO_TUBERIA, alto_superior),
                2
            )

            pygame.draw.rect(
                pantalla,
                ROJO,
                (
                    x,
                    limite_inferior,
                    ANCHO_TUBERIA,
                    alto_inferior
                ),
                2
            )


def dibujar_pajaro(entorno, sprites):
    indice_sprite = (
        entorno.pasos_ejecutados // 5
    ) % len(sprites)

    sprite = sprites[indice_sprite]

    angulo = max(
        -25,
        min(20, -entorno.velocidad * 3)
    )

    if sprite is None:
        pygame.draw.circle(
            pantalla,
            AMARILLO,
            (PAJARO_X, int(entorno.y)),
            15
        )
    else:
        sprite_rotado = pygame.transform.rotate(
            sprite,
            angulo
        )

        rectangulo = sprite_rotado.get_rect(
            center=(PAJARO_X, int(entorno.y))
        )

        pantalla.blit(sprite_rotado, rectangulo)

    if mostrar_colisiones:
        rectangulo_colision = pygame.Rect(
            PAJARO_X - SEMITAMANO_PAJARO,
            int(entorno.y) - SEMITAMANO_PAJARO,
            SEMITAMANO_PAJARO * 2,
            SEMITAMANO_PAJARO * 2
        )

        pygame.draw.rect(
            pantalla,
            ROJO,
            rectangulo_colision,
            2
        )


def dibujar_panel(
    modo,
    entorno,
    generacion=None,
    mejor_aptitud=None,
    promedio=None,
    mejor_historica=None,
    salida=None
):
    panel = pygame.Rect(
        ANCHO,
        0,
        ANCHO_PANEL,
        ALTO_PANEL
    )

    pygame.draw.rect(
        pantalla,
        FONDO_PANEL,
        panel
    )

    textos = [
        "NEUROEVOLUCION",
        "",
        f"Modo: {modo}",
        f"Semilla: {SEMILLA_DEMOSTRACION}",
        f"Fotogramas: {entorno.fotogramas_sobrevividos}",
        f"Tuberias: {entorno.tuberias_superadas}",
    ]

    if generacion is not None:
        textos.extend([
            "",
            f"Generacion: {generacion}/{NUMERO_GENERACIONES}",
            f"Mejor aptitud: {mejor_aptitud:.2f}",
            f"Promedio: {promedio:.2f}",
            f"Mejor historica: {mejor_historica:.2f}"
        ])

    if salida is not None:
        textos.extend([
            "",
            f"Salida RNA: {salida:.4f}",
            f"Umbral: {UMBRAL_ALETEO}"
        ])

    textos.extend([
        "",
        "ESPACIO: saltar / omitir",
        "H: mostrar colisiones",
        "ESC: salir"
    ])

    y = 20

    for indice, texto in enumerate(textos):
        if indice == 0:
            imagen_texto = fuente_titulo.render(
                texto,
                True,
                AMARILLO
            )
        else:
            imagen_texto = fuente.render(
                texto,
                True,
                BLANCO
            )

        pantalla.blit(imagen_texto, (ANCHO + 15, y))
        y += 27


def dibujar_juego(
    fondo,
    tuberia,
    tuberia_superior,
    sprites,
    entorno,
    modo,
    generacion=None,
    mejor_aptitud=None,
    promedio=None,
    mejor_historica=None,
    salida=None
):
    dibujar_fondo(fondo)

    dibujar_tuberias(
        entorno,
        tuberia,
        tuberia_superior
    )

    dibujar_pajaro(entorno, sprites)

    pygame.draw.line(
        pantalla,
        NEGRO,
        (0, ALTO - 1),
        (ANCHO, ALTO - 1),
        2
    )

    dibujar_panel(
        modo,
        entorno,
        generacion,
        mejor_aptitud,
        promedio,
        mejor_historica,
        salida
    )

    pygame.display.flip()


def procesar_eventos(es_manual=False):
    global mostrar_colisiones

    accion_manual = ACCION_NADA
    omitir = False

    for evento in pygame.event.get():
        if evento.type == pygame.QUIT:
            raise SystemExit

        if evento.type == pygame.KEYDOWN:
            if evento.key == pygame.K_ESCAPE:
                raise SystemExit

            if evento.key == pygame.K_h:
                mostrar_colisiones = not mostrar_colisiones

            if evento.key == pygame.K_SPACE:
                if es_manual:
                    accion_manual = ACCION_ALETEAR
                else:
                    omitir = True

    return accion_manual, omitir


def esperar_confirmacion(entorno):
    capa = pygame.Surface(
        (ANCHO, ALTO),
        pygame.SRCALPHA
    )
    capa.fill((0, 0, 0, 175))

    estadisticas = [
        "PARTIDA FINALIZADA",
        "",
        f"Motivo: {entorno.motivo_terminacion}",
        f"Fotogramas: {entorno.fotogramas_sobrevividos}",
        f"Tiempo: {entorno.fotogramas_sobrevividos / FPS:.2f} s",
        f" Tubos superados: {entorno.tuberias_superadas}",
        f"Aptitud de partida: "
        f"{entorno.fotogramas_sobrevividos + 100 * entorno.tuberias_superadas}",
        "",
        "Presiona ENTER para continuar"
    ]

    while True:
        pantalla.blit(capa, (0, 0))

        y = 125

        for indice, texto in enumerate(estadisticas):
            imagen = fuente_titulo.render(
                texto,
                True,
                AMARILLO if indice in (0, 8) else BLANCO
            )

            rectangulo = imagen.get_rect(
                center=(ANCHO // 2, y)
            )

            pantalla.blit(imagen, rectangulo)
            y += 34

        pygame.display.flip()

        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                raise SystemExit

            if evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_ESCAPE:
                    raise SystemExit

                if evento.key == pygame.K_RETURN:
                    return

        reloj.tick(FPS)


def reproducir_partida(
    parametros,
    modo,
    generacion=None,
    mejor_aptitud=None,
    promedio=None,
    mejor_historica=None,
    manual=False
):
    entorno = EntornoFlappyBird()
    entorno.reiniciar(SEMILLA_DEMOSTRACION)

    red = (
        None
        if manual
        else RedNeuronal(parametros)
    )

    fondo, tuberia, tuberia_superior, sprites = cargar_recursos()

    salida = None

    omitir = False

    while not entorno.terminado:
        accion_manual, omitir = procesar_eventos(manual)

        if omitir:
            break

        pasos = 1 if manual else PASOS_POR_REPRODUCCION

        for _ in range(pasos):
            if entorno.terminado:
                break

            if manual:
                accion = accion_manual
                accion_manual = ACCION_NADA
            else:
                entradas = entorno.obtener_estado()
                salida = red.predecir(entradas)

                accion = (
                    ACCION_ALETEAR
                    if salida >= UMBRAL_ALETEO
                    else ACCION_NADA
                )

            entorno.ejecutar_paso(accion)

        dibujar_juego(
            fondo,
            tuberia,
            tuberia_superior,
            sprites,
            entorno,
            modo,
            generacion,
            mejor_aptitud,
            promedio,
            mejor_historica,
            salida
        )

        reloj.tick(FPS)

    if entorno.terminado:
        esperar_confirmacion(entorno)

    return entorno


def mostrar_menu():
    opciones = [
        "1 - Modo manual",
        "2 - Antes del entrenamiento",
        "3 - Despues del entrenamiento",
        "4 - Evolucion por generaciones",
        "",
        "ESC - Salir"
    ]

    while True:
        pantalla.fill(FONDO_PANEL)

        titulo = fuente_titulo.render(
            "FLAPPY BIRD - NEUROEVOLUCION",
            True,
            AMARILLO
        )

        pantalla.blit(titulo, (55, 90))

        y = 180

        for opcion in opciones:
            texto = fuente.render(
                opcion,
                True,
                BLANCO
            )

            pantalla.blit(texto, (100, y))
            y += 38

        pygame.display.flip()

        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                raise SystemExit

            if evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_ESCAPE:
                    raise SystemExit

                if evento.key in (
                    pygame.K_1,
                    pygame.K_2,
                    pygame.K_3,
                    pygame.K_4
                ):
                    return evento.key

        reloj.tick(FPS)


def cargar_mejor_solucion():
    with open(
        ARCHIVO_MEJOR_SOLUCION,
        "r",
        encoding="utf-8"
    ) as archivo:
        datos = json.load(archivo)

    parametros = np.asarray(
        datos["parametros"],
        dtype=float
    )

    if parametros.shape != (RedNeuronal.NUM_PARAMETROS,):
        raise ValueError(
            "El archivo no contiene los 25 parametros esperados."
        )

    return parametros


def ejecutar_modo_manual():
    reproducir_partida(
        parametros=None,
        modo="Manual",
        manual=True
    )


def ejecutar_modo_antes():
    generador = np.random.default_rng(SEMILLA_ALEATORIA)

    parametros = generador.uniform(
        -1.0,
        1.0,
        size=RedNeuronal.NUM_PARAMETROS
    )

    reproducir_partida(
        parametros,
        modo="Antes"
    )


def ejecutar_modo_despues():
    parametros = cargar_mejor_solucion()

    reproducir_partida(
        parametros,
        modo="Despues"
    )


def ejecutar_modo_evolucion():
    algoritmo = AlgoritmoGenetico(
        tamano_poblacion=30,
        semillas=SEMILLAS_ENTRENAMIENTO,
        semilla_aleatoria=SEMILLA_ALEATORIA
    )

    def mostrar_generacion(
        generacion,
        mejor_solucion,
        mejor_aptitud,
        promedio,
        mejor_historica
    ):
        reproducir_partida(
            mejor_solucion,
            modo="Evolucion",
            generacion=generacion,
            mejor_aptitud=mejor_aptitud,
            promedio=promedio,
            mejor_historica=mejor_historica
        )

    print("Iniciando evolucion desde una poblacion aleatoria...")

    resultado = algoritmo.ejecutar(
        NUMERO_GENERACIONES,
        al_finalizar_generacion=mostrar_generacion
    )

    print("\nEvolucion finalizada.")
    print(f"Mejor aptitud: {resultado['mejor_aptitud']:.2f}")
    print(
        f"Tiempo de optimizacion: "
        f"{resultado['tiempo_ejecucion']:.2f} segundos"
    )
    print(
        "La mejor solucion se conserva en memoria; "
        "no se modifica el archivo de resultados."
    )


def main():
    while True:
        opcion = mostrar_menu()

        if opcion == pygame.K_1:
            ejecutar_modo_manual()

        elif opcion == pygame.K_2:
            ejecutar_modo_antes()

        elif opcion == pygame.K_3:
            ejecutar_modo_despues()

        elif opcion == pygame.K_4:
            ejecutar_modo_evolucion()


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()
