import unittest

from entorno_flappy_bird import (
    ACCION_ALETEAR, ACCION_NADA, EntornoFlappyBird)


def jugar(semilla, decidir):
    """Juega una partida completa. 'decidir' recibe el entorno y da la accion."""
    entorno = EntornoFlappyBird()
    entorno.reiniciar(semilla)
    while not entorno.terminado:
        entorno.ejecutar_paso(decidir(entorno))
    return entorno


def controlador_diagnostico(entorno):
    """Regla manual SOLO para comprobar que el juego es posible.
    Aletea si el pajaro esta por debajo del centro del hueco.
    NUNCA se usa como agente: el agente sera la red neuronal."""
    siguiente = entorno._siguiente_tuberia()
    if entorno.y > siguiente.centro_hueco:
        return ACCION_ALETEAR
    return ACCION_NADA


class PruebasEntorno(unittest.TestCase):

    def test_misma_semilla_misma_partida(self):
        a = jugar(7, controlador_diagnostico)
        b = jugar(7, controlador_diagnostico)
        self.assertEqual(a.fotogramas_sobrevividos, b.fotogramas_sobrevividos)
        self.assertEqual(a.tuberias_superadas, b.tuberias_superadas)

    def test_sin_aletear_cae_al_suelo(self):
        entorno = jugar(1, lambda e: ACCION_NADA)
        self.assertEqual(entorno.motivo_terminacion, "colision")
        self.assertEqual(entorno.tuberias_superadas, 0)
        self.assertEqual(entorno.pasos_ejecutados,
                         entorno.fotogramas_sobrevividos + 1)

    def test_aletear_siempre_choca_con_el_techo(self):
        entorno = jugar(1, lambda e: ACCION_ALETEAR)
        self.assertEqual(entorno.motivo_terminacion, "colision")

    def test_el_juego_es_posible(self):
        entorno = jugar(101, controlador_diagnostico)
        self.assertGreater(entorno.tuberias_superadas, 5)

    def test_accion_invalida(self):
        entorno = EntornoFlappyBird()
        with self.assertRaises(ValueError):
            entorno.ejecutar_paso(2)


if __name__ == "__main__":
    unittest.main()