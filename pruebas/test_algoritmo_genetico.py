
import unittest
from unittest.mock import patch, Mock

import numpy as np

import algoritmo_genetico as ag_module
from algoritmo_genetico import AlgoritmoGenetico
from funcion_aptitud import evaluar_solucion
from red_neuronal import RedNeuronal


class TestAlgoritmoGenetico(unittest.TestCase):

    def crear_algoritmo(self, tamano=30, semilla=42):
        return AlgoritmoGenetico(
            tamano_poblacion=tamano,
            semillas=(101, 202, 303),
            semilla_aleatoria=semilla
        )

    # --------------------------------------------------
    # 1. Constructor e inicializacion de la poblacion
    # --------------------------------------------------

    def test_constructor_crea_poblacion_correctamente(self):
        algoritmo = self.crear_algoritmo()

        self.assertEqual(algoritmo.tamano_poblacion, 30)
        self.assertEqual(len(algoritmo.poblacion), 30)
        self.assertEqual(
            algoritmo.poblacion.shape,
            (30, RedNeuronal.NUM_PARAMETROS)
        )

    def test_poblacion_inicial_respeta_limites(self):
        algoritmo = self.crear_algoritmo()

        self.assertTrue(np.all(algoritmo.poblacion >= -1.0))
        self.assertTrue(np.all(algoritmo.poblacion <= 1.0))

    def test_misma_semilla_crea_poblaciones_iguales(self):
        algoritmo1 = self.crear_algoritmo(semilla=123)
        algoritmo2 = self.crear_algoritmo(semilla=123)

        np.testing.assert_array_equal(
            algoritmo1.poblacion,
            algoritmo2.poblacion
        )

    def test_distintas_semillas_crean_poblaciones_diferentes(self):
        algoritmo1 = self.crear_algoritmo(semilla=123)
        algoritmo2 = self.crear_algoritmo(semilla=456)

        self.assertFalse(
            np.array_equal(
                algoritmo1.poblacion,
                algoritmo2.poblacion
            )
        )

    def test_constructor_rechaza_poblacion_menor_al_torneo(self):
        with self.assertRaises(ValueError):
            self.crear_algoritmo(tamano=2)

    def test_constructor_rechaza_lista_de_semillas_vacia(self):
        with self.assertRaises(ValueError):
            AlgoritmoGenetico(semillas=())

    # --------------------------------------------------
    # 2. Evaluacion de la poblacion
    # --------------------------------------------------

    def test_evaluar_poblacion_evalua_todos_los_individuos(self):
        algoritmo = self.crear_algoritmo()

        with patch.object(
            ag_module,
            "evaluar_solucion",
            return_value=10.0
        ) as evaluador:

            aptitudes = algoritmo.evaluar_poblacion()

        self.assertEqual(evaluador.call_count, 30)
        self.assertEqual(len(aptitudes), 30)
        self.assertTrue(np.all(aptitudes == 10.0))

    def test_evaluar_poblacion_guarda_aptitudes(self):
        algoritmo = self.crear_algoritmo()

        with patch.object(
            ag_module,
            "evaluar_solucion",
            side_effect=range(30)
        ):
            algoritmo.evaluar_poblacion()

        self.assertEqual(len(algoritmo.aptitudes), 30)
        self.assertEqual(algoritmo.aptitudes[0], 0)
        self.assertEqual(algoritmo.aptitudes[-1], 29)

    # --------------------------------------------------
    # 3. Seleccion por torneo
    # --------------------------------------------------

    def test_seleccion_requiere_poblacion_evaluada(self):
        algoritmo = self.crear_algoritmo()

        with self.assertRaises(RuntimeError):
            algoritmo.seleccionar_por_torneo()

    def test_seleccion_elige_al_mejor_del_torneo(self):
        algoritmo = self.crear_algoritmo()
        algoritmo.aptitudes = np.arange(30, dtype=float)

        generador_falso = Mock()
        generador_falso.choice.return_value = np.array([2, 10, 20])

        with patch.object(algoritmo, "generador", generador_falso):
            seleccionado = algoritmo.seleccionar_por_torneo()

        np.testing.assert_array_equal(
            seleccionado,
            algoritmo.poblacion[20]
        )

    def test_seleccion_devuelve_una_copia(self):
        algoritmo = self.crear_algoritmo()
        algoritmo.aptitudes = np.arange(30, dtype=float)

        indices_torneo = np.array([2, 10, 20])

        generador_falso = Mock()
        generador_falso.choice.return_value = indices_torneo

        with patch.object(algoritmo, "generador", generador_falso):
            seleccionado = algoritmo.seleccionar_por_torneo()

        seleccionado[0] = 999

        self.assertNotEqual(
            algoritmo.poblacion[20][0],
            999
        )

    # --------------------------------------------------
    # 4. Cruza aritmetica
    # --------------------------------------------------

    def test_cruza_no_se_realiza_si_no_se_alcanza_probabilidad(self):
        algoritmo = self.crear_algoritmo()

        padre1 = np.ones(25)
        padre2 = np.zeros(25)

        generador_falso = Mock()
        generador_falso.random.return_value = 0.9

        with patch.object(algoritmo, "generador", generador_falso):
            hijo1, hijo2 = algoritmo.cruzar(padre1, padre2)

        np.testing.assert_array_equal(hijo1, padre1)
        np.testing.assert_array_equal(hijo2, padre2)

    def test_cruza_aritmetica_genera_hijos_correctamente(self):
        algoritmo = self.crear_algoritmo()

        padre1 = np.ones(25)
        padre2 = np.zeros(25)

        generador_falso = Mock()
        generador_falso.random.return_value = 0.1
        generador_falso.uniform.return_value = 0.25

        with patch.object(algoritmo, "generador", generador_falso):
            hijo1, hijo2 = algoritmo.cruzar(padre1, padre2)

        esperado1 = 0.25 * padre1 + 0.75 * padre2
        esperado2 = 0.25 * padre2 + 0.75 * padre1

        np.testing.assert_allclose(hijo1, esperado1)
        np.testing.assert_allclose(hijo2, esperado2)

    def test_cruza_no_modifica_a_los_padres(self):
        algoritmo = self.crear_algoritmo()

        padre1 = np.ones(25)
        padre2 = np.zeros(25)

        copia1 = padre1.copy()
        copia2 = padre2.copy()

        generador_falso = Mock()
        generador_falso.random.return_value = 0.9

        with patch.object(algoritmo, "generador", generador_falso):
            algoritmo.cruzar(padre1, padre2)

        np.testing.assert_array_equal(padre1, copia1)
        np.testing.assert_array_equal(padre2, copia2)

    # --------------------------------------------------
    # 5. Mutacion gaussiana
    # --------------------------------------------------

    def test_mutacion_no_modifica_genes_no_seleccionados(self):
        algoritmo = self.crear_algoritmo()

        cromosoma = np.zeros(25)

        mascara = np.zeros(25, dtype=bool)
        mascara[0] = True
        mascara[5] = True

        generador_falso = Mock()
        generador_falso.random.return_value = np.where(
            mascara, 0.01, 0.9
        )
        generador_falso.normal.return_value = np.ones(25)

        with patch.object(algoritmo, "generador", generador_falso):
            mutado = algoritmo.mutar(cromosoma)

        self.assertEqual(mutado[0], 1.0)
        self.assertEqual(mutado[5], 1.0)

        genes_no_mutados = np.delete(mutado, [0, 5])

        self.assertTrue(np.all(genes_no_mutados == 0.0))

    def test_mutacion_no_modifica_cromosoma_original(self):
        algoritmo = self.crear_algoritmo()

        cromosoma = np.zeros(25)

        generador_falso = Mock()
        generador_falso.random.return_value = np.zeros(25)
        generador_falso.normal.return_value = np.ones(25)

        with patch.object(algoritmo, "generador", generador_falso):
            mutado = algoritmo.mutar(cromosoma)

        self.assertFalse(np.shares_memory(cromosoma, mutado))
        self.assertTrue(np.all(cromosoma == 0.0))

    def test_mutacion_puede_generar_valores_fuera_de_limites_iniciales(self):
        algoritmo = self.crear_algoritmo()

        cromosoma = np.ones(25)

        generador_falso = Mock()
        generador_falso.random.return_value = np.zeros(25)
        generador_falso.normal.return_value = np.ones(25)

        with patch.object(algoritmo, "generador", generador_falso):
            mutado = algoritmo.mutar(cromosoma)

        self.assertTrue(np.all(mutado > 1.0))

    # --------------------------------------------------
    # 6. Obtencion del mejor individuo
    # --------------------------------------------------

    def test_obtener_mejor_individuo_requiere_evaluacion(self):
        algoritmo = self.crear_algoritmo()

        with self.assertRaises(RuntimeError):
            algoritmo.obtener_mejor_individuo()

    def test_obtener_mejor_individuo_devuelve_el_mas_apto(self):
        algoritmo = self.crear_algoritmo()
        algoritmo.aptitudes = np.arange(30, dtype=float)

        mejor = algoritmo.obtener_mejor_individuo()

        np.testing.assert_array_equal(
            mejor,
            algoritmo.poblacion[29]
        )

    def test_obtener_mejor_individuo_devuelve_una_copia(self):
        algoritmo = self.crear_algoritmo()
        algoritmo.aptitudes = np.arange(30, dtype=float)

        mejor = algoritmo.obtener_mejor_individuo()
        mejor[0] = 999

        self.assertNotEqual(
            algoritmo.poblacion[29][0],
            999
        )

    # --------------------------------------------------
    # 7. Registro de generaciones
    # --------------------------------------------------

    def test_registrar_generacion_guarda_metricas(self):
        algoritmo = self.crear_algoritmo()

        algoritmo.aptitudes = np.arange(30, dtype=float)

        algoritmo.registrar_generacion()

        self.assertEqual(
            algoritmo.historial["mejor_aptitud"],
            [29.0]
        )
        self.assertEqual(
            algoritmo.historial["aptitud_promedio"],
            [14.5]
        )
        self.assertEqual(
            algoritmo.historial["mejor_historica"],
            [29.0]
        )

    def test_mejor_historica_no_disminuye(self):
        algoritmo = self.crear_algoritmo()

        algoritmo.aptitudes = np.arange(30, dtype=float)
        algoritmo.registrar_generacion()

        algoritmo.aptitudes = np.arange(30, dtype=float) - 25
        algoritmo.registrar_generacion()

        algoritmo.aptitudes = np.arange(30, dtype=float) + 6
        algoritmo.registrar_generacion()

        historico = algoritmo.historial["mejor_historica"]

        self.assertEqual(historico, [29.0, 29.0, 35.0])

    def test_mejor_solucion_se_actualiza_con_nueva_mejor_aptitud(self):
        algoritmo = self.crear_algoritmo()

        algoritmo.aptitudes = np.arange(30, dtype=float)
        algoritmo.registrar_generacion()

        primera_solucion = algoritmo.mejor_solucion.copy()

        algoritmo.poblacion = algoritmo.poblacion + 1

        algoritmo.aptitudes = np.arange(30, dtype=float) + 100
        algoritmo.registrar_generacion()

        self.assertFalse(
            np.array_equal(
                primera_solucion,
                algoritmo.mejor_solucion
            )
        )
        self.assertEqual(algoritmo.mejor_aptitud, 129.0)

    # --------------------------------------------------
    # 8. Nueva generacion y elitismo
    # --------------------------------------------------

    def test_nueva_generacion_conserva_el_mejor_individuo(self):
        algoritmo = self.crear_algoritmo()

        algoritmo.aptitudes = np.arange(30, dtype=float)

        mejor = algoritmo.obtener_mejor_individuo()

        algoritmo.crear_nueva_generacion()

        np.testing.assert_array_equal(
            algoritmo.poblacion[0],
            mejor
        )

    def test_nueva_generacion_conserva_tamano_y_dimensiones(self):
        algoritmo = self.crear_algoritmo()

        algoritmo.aptitudes = np.arange(30, dtype=float)

        algoritmo.crear_nueva_generacion()

        self.assertEqual(
            algoritmo.poblacion.shape,
            (30, RedNeuronal.NUM_PARAMETROS)
        )

    def test_nueva_generacion_limpia_aptitudes_anteriores(self):
        algoritmo = self.crear_algoritmo()

        algoritmo.aptitudes = np.arange(30, dtype=float)

        algoritmo.crear_nueva_generacion()

        self.assertEqual(len(algoritmo.aptitudes), 0)

    def test_nueva_generacion_funciona_con_poblacion_impar(self):
        algoritmo = self.crear_algoritmo(tamano=5)

        algoritmo.aptitudes = np.arange(5, dtype=float)

        algoritmo.crear_nueva_generacion()

        self.assertEqual(
            algoritmo.poblacion.shape,
            (5, RedNeuronal.NUM_PARAMETROS)
        )

    # --------------------------------------------------
    # 9. Ejecucion completa del algoritmo
    # --------------------------------------------------

    def test_ejecutar_rechaza_menos_de_30_generaciones(self):
        algoritmo = self.crear_algoritmo()

        with self.assertRaises(ValueError):
            algoritmo.ejecutar(numero_generaciones=29)

    def test_ejecutar_registra_30_generaciones(self):
        algoritmo = self.crear_algoritmo()

        with patch.object(
            ag_module,
            "evaluar_solucion",
            side_effect=lambda cromosoma, semillas:
                float(np.sum(cromosoma ** 2))
        ):
            resultados = algoritmo.ejecutar(numero_generaciones=30)

        self.assertEqual(
            len(resultados["historial"]["mejor_aptitud"]),
            31
        )
        self.assertEqual(
            len(resultados["historial"]["aptitud_promedio"]),
            31
        )
        self.assertEqual(
            len(resultados["historial"]["mejor_historica"]),
            31
        )

    def test_ejecutar_devuelve_resultados_completos(self):
        algoritmo = self.crear_algoritmo()

        with patch.object(
            ag_module,
            "evaluar_solucion",
            return_value=10.0
        ):
            resultados = algoritmo.ejecutar(numero_generaciones=30)

        self.assertIn("mejor_solucion", resultados)
        self.assertIn("mejor_aptitud", resultados)
        self.assertIn("historial", resultados)
        self.assertIn("tiempo_ejecucion", resultados)

        self.assertEqual(
            resultados["mejor_solucion"].shape,
            (RedNeuronal.NUM_PARAMETROS,)
        )

        self.assertGreaterEqual(
            resultados["tiempo_ejecucion"],
            0
        )

    def test_ejecutar_mantiene_mejor_historica_no_decreciente(self):
        algoritmo = self.crear_algoritmo()

        with patch.object(
            ag_module,
            "evaluar_solucion",
            side_effect=lambda cromosoma, semillas:
                float(np.sum(cromosoma ** 2))
        ):
            resultados = algoritmo.ejecutar(numero_generaciones=30)

        historico = resultados["historial"]["mejor_historica"]

        for anterior, actual in zip(historico, historico[1:]):
            self.assertGreaterEqual(actual, anterior)

    def test_ejecuciones_independientes_son_reproducibles(self):
        algoritmo1 = self.crear_algoritmo(semilla=123)
        algoritmo2 = self.crear_algoritmo(semilla=123)

        evaluador = lambda cromosoma, semillas: float(
            np.sum(cromosoma ** 2)
        )

        with patch.object(
            ag_module,
            "evaluar_solucion",
            side_effect=evaluador
        ):
            resultados1 = algoritmo1.ejecutar(30)
            resultados2 = algoritmo2.ejecutar(30)

        self.assertEqual(
            resultados1["mejor_aptitud"],
            resultados2["mejor_aptitud"]
        )

        np.testing.assert_array_equal(
            resultados1["mejor_solucion"],
            resultados2["mejor_solucion"]
        )

        for metrica in (
            "mejor_aptitud",
            "aptitud_promedio",
            "mejor_historica"
        ):
            self.assertEqual(
                resultados1["historial"][metrica],
                resultados2["historial"][metrica]
            )


class TestIntegracionFuncionAptitud(unittest.TestCase):

    def test_evaluacion_real_devuelve_aptitud_valida(self):
        parametros = np.zeros(RedNeuronal.NUM_PARAMETROS)

        aptitud = evaluar_solucion(
            parametros,
            semillas=(101,)
        )

        self.assertIsInstance(aptitud, float)
        self.assertTrue(np.isfinite(aptitud))
        self.assertGreaterEqual(aptitud, 0.0)


if __name__ == "__main__":
    unittest.main()
