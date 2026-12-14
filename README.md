# Neuroevolución de Flappy Bird

Proyecto académico de neuroevolución que implementa un agente inteligente capaz de jugar **Flappy Bird** de manera autónoma. Los pesos y sesgos de una red neuronal artificial (RNA) se optimizan mediante un **algoritmo genético (GA)**, sin utilizar retropropagación del error (*backpropagation*).

El proyecto integra un entorno de simulación, una red neuronal, un algoritmo genético, funciones de evaluación y una demostración visual que permite observar el comportamiento del agente antes y después del entrenamiento.

## Objetivo

Desarrollar un agente que aprenda a atravesar las tuberías de Flappy Bird mediante la optimización evolutiva de los parámetros de una RNA. El desempeño de cada individuo se mide mediante una función de aptitud que considera el tiempo de supervivencia y la cantidad de tuberías superadas.

## Tecnologías utilizadas

- **Python:** lenguaje de programación.
- **NumPy:** operaciones matriciales, generación de números aleatorios y cálculos de la RNA.
- **Matplotlib:** generación de gráficas del proceso evolutivo.
- **Pygame CE:** representación gráfica y demostración interactiva del videojuego.
- **unittest:** ejecución de pruebas automatizadas.

Las versiones de las dependencias se encuentran especificadas en `requirements.txt`.

## Arquitectura del proyecto

La red neuronal implementada es un perceptrón multicapa (MLP) con arquitectura **4-4-1**:

| Capa | Neuronas | Función |
|---|---:|---|
| Entrada | 4 | Recibe el estado del videojuego. |
| Oculta | 4 | Procesa las entradas mediante tangente hiperbólica (`tanh`). |
| Salida | 1 | Produce una salida mediante función sigmoide. |

La red cuenta con **25 parámetros optimizables**:

- 16 pesos entre la capa de entrada y la capa oculta.
- 4 sesgos de la capa oculta.
- 4 pesos entre la capa oculta y la capa de salida.
- 1 sesgo de salida.

### Entradas de la red neuronal

El estado del videojuego se representa mediante cuatro valores normalizados:

1. Posición vertical del pájaro.
2. Velocidad vertical del pájaro.
3. Distancia horizontal hasta la siguiente tubería.
4. Diferencia vertical entre el pájaro y el centro del hueco de la siguiente tubería.

La salida de la RNA determina la acción del agente:

- Si la salida es mayor o igual a `0.5`, el pájaro aletea.
- Si la salida es menor que `0.5`, el pájaro no realiza ninguna acción.

## Algoritmo genético

Cada individuo de la población representa una posible configuración de los 25 parámetros de la RNA, mediante un cromosoma de valores reales.

La implementación utiliza los siguientes operadores y parámetros:

| Parámetro | Valor |
|---|---:|
| Tamaño de población | 30 individuos |
| Número de generaciones | 30 |
| Inicialización | Distribución uniforme entre -1 y 1 |
| Selección | Torneo de 3 individuos |
| Probabilidad de cruzamiento | 0.8 |
| Tipo de cruzamiento | Aritmético |
| Probabilidad de mutación por gen | 0.1 |
| Mutación | Perturbación gaussiana |
| Desviación estándar de mutación | 0.3 |
| Elitismo | 1 individuo |

El algoritmo busca maximizar la aptitud de los individuos y conserva la mejor solución encontrada durante el proceso evolutivo.

## Función de aptitud

La función objetivo busca maximizar el desempeño del agente mediante la siguiente expresión:

\[
f(\theta)=F+100T
\]

Donde:

- \(f(\theta)\): aptitud de la solución candidata.
- \(F\): cantidad de fotogramas sobrevividos.
- \(T\): cantidad de tuberías superadas.
- \(100\): bonificación asignada por cada tubería superada.

Cada partida tiene un límite de 5000 fotogramas sobrevividos para evitar evaluaciones indefinidas.

Durante el entrenamiento, cada individuo se evalúa utilizando tres semillas: `101`, `202` y `303`. La aptitud utilizada por el algoritmo genético corresponde al promedio de las partidas.

## Estructura del repositorio

```text
Neuroevolucion-Flappy-Bird/
│
├── algoritmo_genetico.py
├── demostracion_visual.py
├── entorno_flappy_bird.py
├── entrenar_agente.py
├── evaluar_agente.py
├── funcion_aptitud.py
├── graficar_resultados.py
├── red_neuronal.py
├── requirements.txt
│
├── pruebas/
│   ├── __init__.py
│   ├── test_algoritmo_genetico.py
│   ├── test_entorno.py
│   └── test_funcion_aptitud.py
│
├── recursos/
│   ├── ATRIBUCION.md
│   ├── imagenes/
│   │   ├── base.png
│   │   ├── bg.png
│   │   └── pipe.png
│   └── sprites/
│       ├── bird1.png
│       ├── bird2.png
│       └── bird3.png
│
├── resultados/
│   ├── evaluacion_comparativa.csv
│   ├── historial_generaciones.csv
│   ├── mejor_solucion.json
│   ├── resumen_entrenamiento.txt
│   ├── resumen_evaluacion.json
│   └── graficas/
│       ├── mejor_aptitud.png
│       ├── aptitud_promedio.png
│       └── mejor_historica.png
│
└── requisitos de la actividad/
    ├── Especificacion_Neuroevolucion.md
    ├── Especificacion_Neuroevolucion.pdf
    ├── springer_template.docx
    └── springer_template.md
```

## Requisitos previos

Para ejecutar el proyecto se necesita:

- Python instalado.
- `pip` para instalar las dependencias.
- Git, si se desea clonar el repositorio.

## Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/lofiChillcoder/Neuroevolucion-Flappy-Bird.git
```

### 2. Entrar al directorio del proyecto

```bash
cd Neuroevolucion-Flappy-Bird
```

### 3. Crear un entorno virtual

```bash
python -m venv .venv
```

### 4. Activar el entorno virtual

En Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

En Linux o macOS:

```bash
source .venv/bin/activate
```

### 5. Instalar las dependencias

```bash
python -m pip install -r requirements.txt
```

## Ejecución del proyecto

Los siguientes comandos deben ejecutarse desde el directorio raíz del repositorio y con el entorno virtual activado.

### 1. Entrenar al agente

```bash
python entrenar_agente.py
```

Este módulo ejecuta el algoritmo genético durante 30 generaciones con una población de 30 individuos.

Al finalizar, guarda los siguientes archivos en `resultados/`:

- `historial_generaciones.csv`: aptitud mejor, promedio y mejor histórica de cada generación.
- `mejor_solucion.json`: parámetros de la mejor RNA encontrada y configuración del entrenamiento.
- `resumen_entrenamiento.txt`: resumen del proceso y sus resultados.

**Importante:** ejecutar nuevamente el entrenamiento reemplaza los archivos de resultados correspondientes.

### 2. Evaluar al agente

```bash
python evaluar_agente.py
```

Realiza una evaluación comparativa entre una RNA con parámetros aleatorios y la RNA optimizada.

Se utilizan diez semillas de evaluación (`2001` a `2010`), diferentes de las empleadas durante el entrenamiento.

Los resultados se guardan en:

- `evaluacion_comparativa.csv`: métricas de cada partida.
- `resumen_evaluacion.json`: promedios y rangos de las métricas de cada RNA.

Este módulo requiere que previamente exista `resultados/mejor_solucion.json`, generado durante el entrenamiento.

### 3. Generar las gráficas

```bash
python graficar_resultados.py
```

Genera tres gráficas a partir del historial del entrenamiento:

- `mejor_aptitud.png`
- `aptitud_promedio.png`
- `mejor_historica.png`

Las imágenes se guardan en `resultados/graficas/`. Este módulo requiere que previamente exista `resultados/historial_generaciones.csv`.

### 4. Ejecutar la demostración visual

```bash
python demostracion_visual.py
```

Abre una ventana gráfica con un menú que permite seleccionar entre cuatro modos:

| Opción | Modo | Descripción |
|---|---|---|
| 1 | Manual | Permite controlar el pájaro manualmente. |
| 2 | Antes del entrenamiento | Muestra el comportamiento de una RNA con parámetros aleatorios. |
| 3 | Después del entrenamiento | Ejecuta la RNA optimizada almacenada en `mejor_solucion.json`. |
| 4 | Evolución por generaciones | Ejecuta nuevamente el algoritmo genético y muestra el mejor individuo de cada generación. |

**Controles de la demostración:**

- `1`, `2`, `3` o `4`: seleccionar un modo desde el menú.
- `ESPACIO`: aletear en el modo manual u omitir una reproducción en los demás modos.
- `H`: mostrar u ocultar las cajas de colisión.
- `ENTER`: continuar después de que finalice una partida.
- `ESC`: salir.

En el modo de evolución, el algoritmo genético se ejecuta nuevamente en memoria. La mejor solución obtenida en esa demostración no modifica los archivos de resultados existentes.

## Pruebas automatizadas

El proyecto incluye pruebas para comprobar el funcionamiento del entorno, la función de aptitud y el algoritmo genético.

Para ejecutarlas, utiliza:

```bash
python -m unittest discover -s pruebas -v
```

Las pruebas utilizan el módulo `unittest` de la biblioteca estándar de Python.

## Resultados obtenidos

En la ejecución de entrenamiento almacenada en el repositorio se utilizaron:

- 30 individuos por población.
- 30 generaciones evolutivas.
- Semillas de entrenamiento: `101`, `202` y `303`.
- Semilla aleatoria del algoritmo genético: `42`.

La mejor aptitud registrada fue de **12900.00**, con un tiempo de ejecución aproximado de **29.18 segundos**.

### Evaluación comparativa

En los resultados guardados, la evaluación se realizó sobre diez semillas independientes del entrenamiento.

| Métrica promedio | RNA aleatoria | RNA optimizada |
|---|---:|---:|
| Aptitud | 37 | 12900 |
| Fotogramas sobrevividos | 37 | 5000 |
| Tuberías superadas | 0 | 79 |

La RNA optimizada alcanzó el límite de 5000 fotogramas y superó 79 tuberías en cada una de las diez partidas registradas. Estos valores corresponden a la evaluación almacenada en el repositorio y no representan una garantía para futuras ejecuciones con otras configuraciones.

Los resultados detallados y las gráficas se encuentran en el directorio `resultados/`.

## Recursos gráficos

Los recursos gráficos utilizados en la demostración se encuentran en `recursos/`.

Los sprites e imágenes fueron tomados del repositorio [NEAT-Flappy-Bird de Tech With Tim](https://github.com/techwithtim/NEAT-Flappy-Bird).

La atribución correspondiente se encuentra en `recursos/ATRIBUCION.md`. La licencia de estos recursos no ha sido verificada, por lo que se recomienda revisar las condiciones de uso del repositorio original.

## Consideraciones

- El entrenamiento se realiza sin renderizado gráfico para reducir el tiempo de evaluación de los individuos.
- La demostración visual utiliza Pygame CE y carga los recursos gráficos desde el directorio `recursos/`.
- Para ejecutar la evaluación y el modo de demostración de la RNA optimizada, debe existir el archivo `resultados/mejor_solucion.json`.
- Para generar las gráficas, debe existir el historial de entrenamiento.
- Los archivos de resultados incluidos corresponden a una ejecución previamente realizada.
- El proyecto implementa un algoritmo genético como método de neuroevolución; no utiliza retropropagación ni una biblioteca externa que realice automáticamente la optimización.

## Autores

Proyecto académico desarrollado como parte de la actividad de Neuroevolución.

