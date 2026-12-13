import unittest
import numpy as np

from funcion_aptitud import evaluar_solucion
from red_neuronal import RedNeuronal


class PruebasFuncionAptitud(unittest.TestCase):

    def test_evaluar_solucion_retorna_float(self):
        parametros = np.zeros(RedNeuronal.NUM_PARAMETROS)
        semillas = [101, 202, 303]

        aptitud = evaluar_solucion(parametros, semillas)

        self.assertIsInstance(aptitud, float)

    def test_evaluar_solucion_rechaza_parametros_incorrectos(self):
        parametros = np.zeros(24)
        semillas = [101]

        with self.assertRaises(ValueError):
            evaluar_solucion(parametros, semillas)

    def test_evaluar_solucion_rechaza_valores_no_finitos(self):
        parametros = np.zeros(RedNeuronal.NUM_PARAMETROS)
        parametros[0] = np.nan
        semillas = [101]

        with self.assertRaises(ValueError):
            evaluar_solucion(parametros, semillas)

    def test_evaluar_solucion_rechaza_semillas_vacias(self):
        parametros = np.zeros(RedNeuronal.NUM_PARAMETROS)
        semillas = []

        with self.assertRaises(ValueError):
            evaluar_solucion(parametros, semillas)

    def test_mismas_semillas_producen_misma_aptitud(self):
        parametros = np.zeros(RedNeuronal.NUM_PARAMETROS)
        semillas = [101, 202, 303]

        aptitud_a = evaluar_solucion(parametros, semillas)
        aptitud_b = evaluar_solucion(parametros, semillas)

        self.assertEqual(aptitud_a, aptitud_b)


if __name__ == "__main__":
    unittest.main()
