# Guion del vídeo final · BiciMadness

**Duración orientativa:** 8 min 50 s. **Presentación:** `docs/video_practica_final.html` (15 diapositivas). **Demostración:** recorrer los datos, la selección, una ventana, el entrenamiento y la predicción de la RNA global en VS Code **en el Mac**, entre las diapositivas 9 y 10 (validación deslizante). La versión anterior con salida visual simulada sigue en `docs/archivo/video_practica_final_demo_visual.html`.

## Entrega del vídeo

Grabar una ejecución real de VS Code dentro del vídeo y subir el archivo final de **8–10 minutos a Kaltura en Aula Global antes del 27 de noviembre de 2026**. La versión funcional con código y recursos se entrega por separado. Antes de grabar, cerrar ventanas con claves, datos personales o información ajena al proyecto.

## Preparación en el Mac

1. Abrir la presentación a pantalla completa y VS Code en la raíz del proyecto. Aumentar el tamaño de letra del terminal.
2. Confirmar que existen `data/cache/estaciones_todas.csv`, `data/cache/salidas_todas.csv.gz` y `results/primera_ronda/error_por_estacion.csv`: permiten reconstruir la selección filtrada sin repetir el recuento de todos los viajes ni la primera ronda. Estos archivos se regeneran con preprocess.py y select_stations_filtered.py; se excluyen del ZIP, que incluye los CSV procesados y el modelo. Antes de grabar, conviene preparar la primera ronda para que la selección sea rápida. Confirmar que existe `modeloejemplo/rna/sel60_filtrada/modelo.joblib`, como respaldo por si se interrumpe el entrenamiento en cámara.
3. Dejar preparados estos comandos, en este orden:

   ```bash
   gzip -dc data/cache/salidas_todas.csv.gz | head -n 4
   .venv/bin/python src/bicimadness/preprocesamiento/select_stations_filtered.py
   head -n 4 data/processed/salidas_por_hora_sel60_filtrada.csv
   .venv/bin/python modeloejemplo/rna/mostrar_ventana.py --estacion 43 --fecha "2022-01-15 18:00"
   .venv/bin/python modeloejemplo/rna/ejemplo.py entrenar --datos sel60_filtrada
   .venv/bin/python modeloejemplo/rna/ejemplo.py predecir --datos sel60_filtrada --fecha "2022-01-15 18:00" --temperatura 4.8 --precipitacion 0
   ```

4. Dejar abiertas en VS Code las pestañas `src/bicimadness/preprocesamiento/preprocess.py` (viajes → recuentos), `src/bicimadness/preprocesamiento/select_stations_filtered.py` (genera la selección vigente), `src/bicimadness/comun/datos.py` (calendario, meteorología y ventanas) y `modeloejemplo/rna/ejemplo.py` (entrenar y predecir). Mostrar solo unas líneas clave, con letra grande.
5. Tener localizados `modeloejemplo/rna/sel60_filtrada/consultas/20220115_1800_20220115_1900/predicciones.csv` y `resumen.json` de esa misma carpeta para abrirlos **después** de la consulta. Plaza de la Cebada, Pedro Bosch y Quevedo son las estaciones **43, 82 y 208**.

## Orden y ritmo

| Apartado exigido | Pantalla | Tiempo |
|---|---|---:|
| 1. Problema y objetivos | Diapositivas 1–2 | 1:00 |
| 2. Solución y técnicas de IA | Diapositivas 3–8 | 2:00 |
| 3. Demostración funcional | Diapositiva 9 → VS Code | 2:50 |
| 4. Resultados y evaluación | Diapositivas 10–14 | 2:00 |
| 5. Conclusiones y mejoras | Diapositiva 15 | 1:00 |

## Texto para narrar

### 1 · Portada (15 s)

> «Somos el grupo 3, grupo 82. BiciMadness responde una pregunta: ¿cuántos viajes empezarán en cada estación durante la próxima hora?»

### 2 · Problema y objetivos (45 s)

> «La demanda cambia según la estación y la hora. Prever las salidas puede ayudar a anticipar dónde habrá más movimiento y, en el futuro, apoyar la redistribución. Nuestro objetivo concreto es estimar los viajes que **empiezan** en cada estación durante una hora. No calculamos las bicis disponibles ni rutas de reparto.»

### 3 · Datos y estaciones (15 s)

> «Usamos viajes de BiciMAD desde enero de 2021 hasta febrero de 2023, calendario y meteorología. Transformamos cada viaje en un recuento horario y seleccionamos 60 estaciones en seis grupos. Aquí están situadas mediante coordenadas reales.»

### 4 · Serie temporal (20 s)

> «Esta curva real muestra una semana de Plaza de la Cebada: cada punto cuenta salidas de una hora. Vemos picos y horas sin viajes. El orden importa; para pronosticar una hora solo utilizamos las anteriores.»

**Señalar un pico y un cero.** Son 168 recuentos reales consecutivos.

### 5 · Entrenar y usar el modelo (30 s)

> «Arriba, para entrenar, entran las 24 salidas anteriores de una estación, el calendario y el tiempo de la hora objetivo. Como es una hora histórica, conocemos la salida real y el modelo aprende de su error. Repetimos con muchas horas y estaciones. Abajo usamos la RNA ya entrenada: con las mismas entradas predice cinco salidas para Plaza de la Cebada a las 18:00. La realidad no se le da como entrada.»

**Las barras pequeñas son esquemáticas.** En el estudio, el tiempo de la hora objetivo es el observado: equivale a disponer de un pronóstico perfecto.

### 6 · RNA, Gradient Boosting y LSTM (20 s)

> «Probamos tres técnicas. La RNA combina variables mediante capas de neuronas. Gradient Boosting suma árboles que van corrigiendo errores. La LSTM recorre las horas en orden y retiene información de la secuencia. Las tres predicen salidas, pero procesan el historial de forma distinta.»

### 7 · Modo estación y global (20 s)

> «Con RNA y boosting podemos entrenar un modelo por estación o uno compartido. El primero conoce mejor sus ejemplos, pero tiene menos datos y exige mantener 60 modelos. El global aprende con ejemplos de todas, pero puede captar peor hábitos muy particulares. En nuestros resultados usamos ese modo, con una estación por ejemplo.»

### 8 · LSTM multivariante (15 s)

> «La LSTM recibe las 60 estaciones a la vez en cada hora de entrada y entrega 60 predicciones juntas. Puede aprovechar relaciones entre ellas, pero queda ligada a este conjunto y a su orden.»

### 9 · Presentar la demo (20 s)

> «Ahora recorreremos el proceso en VS Code: de los viajes a recuentos horarios, selección de 60 estaciones, ventanas, entrenamiento, predicción y resultados. Elegimos el 15 de enero de 2022 a las 18:00, una fecha posterior al entrenamiento cuya realidad histórica conocemos. Introducimos 4,8 grados y cero milímetros de lluvia, valores observados de esa hora.»

**Cambiar a VS Code en el Mac.**

### VS Code · Ejecución real (2 min 30 s)

| Tiempo | Mostrar en pantalla | Qué decir |
|---|---|---|
| 0:00–0:20 | `count_stations.py` y el comienzo de `data/cache/salidas_todas.csv.gz` | «Leemos los viajes originales, descartamos trayectos de menos de dos minutos y contamos las salidas por estación y hora. Este recuento completo ya está preparado porque procesar 26 meses tarda demasiado para el vídeo». |
| 0:20–0:45 | Ejecutar solo `select_stations_filtered.py`; enseñar su salida y las primeras filas de `salidas_por_hora_sel60_filtrada.csv` | «Este script genera nuestra selección vigente de 60 estaciones en seis grupos. Primero descarta las estaciones con cierres largos y después forma directamente los seis grupos de diez: demanda alta y baja, céntricas, afueras, fáciles y difíciles. El CSV guarda una fila por estación y hora, también con cero salidas». Tarda unos 7 s en este Mac. |
| 0:45–1:10 | `datos.py`, funciones `variables` y `ventana`; ejecutar `mostrar_ventana.py` | «Aquí se ve una entrada real: 24 salidas anteriores. La hora, el día y el mes salen de la fecha; el festivo, del calendario laboral; la temperatura y la lluvia, del CSV meteorológico. Las cuatro salidas reales de la hora objetivo quedan aparte como respuesta». |
| 1:10–1:45 | `ejemplo.py`, función `entrenar_ejemplo`; ejecutar `entrenar --datos sel60_filtrada` | «Con esas ventanas de las 60 estaciones entrenamos una RNA global. Usa 52 semanas anteriores: 51 para ajustar y una para elegir cuándo detenerse. Guarda el modelo y el escalado». Esperar la salida `Modelo y escalado guardados`. |
| 1:45–2:05 | Ejecutar `predecir --datos sel60_filtrada --fecha ... --temperatura 4.8 --precipitacion 0` | «Ahora damos una fecha fuera del entrenamiento y la meteorología de esa hora. El programa recupera las 24 salidas anteriores y genera 60 predicciones». Señalar `1 horas × 60 estaciones` y `MAE=0.9833`. |
| 2:05–2:25 | Abrir `predicciones.csv` y `resumen.json` en VS Code | Señalar `prediccion`, `real` y `error_absoluto` en el CSV; buscar las estaciones 43, 82 y 208. En el resumen, señalar `n_estaciones: 60` y `mae: 0.9833`. «Vemos aciertos y errores frente a la realidad porque esta fecha ya ocurrió». |
| 2:25–2:30 | Volver a la presentación, diapositiva 10 | «Esto es una consulta concreta; ahora veremos la evaluación completa en 29 bloques». |

**El vídeo ejecuta la selección filtrada, la construcción de una ventana, el entrenamiento, la consulta y la apertura de los resultados.** El recuento de viajes desde los archivos brutos y la primera ronda de selección ya están calculados; sus resultados intermedios forman parte del ZIP. Los viajes brutos completos no están incluidos. `entrenar` guarda el modelo sin lanzar una evaluación mensual adicional; esta solo se hace si se pide `--evaluar-mes`. El MAE de la consulta (0,9833, con salidas redondeadas) tampoco es el MAE de la comparación completa de 29 bloques (RNA: 0,9824, con predicciones continuas). Las diapositivas 10–14 muestran esa evaluación de los tres modelos.

**No cambiar `--datos sel60_filtrada` por `--datos sel60`:** ambos conjuntos tienen 60 estaciones, pero se diferencian en cuatro: la filtrada descarta las que tuvieron cierres largos. Solo `select_stations_filtered.py` genera los CSV vigentes; usa como entradas los recuentos y la primera ronda ya disponibles.

### 10 · Validación deslizante (20 s)

> «En cada bloque usamos 51 semanas para ajustar, una para validar y las dos siguientes para probar. Desplazamos el corte dos semanas y repetimos el proceso 29 veces. Así evaluamos siempre en fechas posteriores al entrenamiento.»

**Pulsar «Siguiente bloque» una vez.** Son 60 estaciones × 29 bloques = 1.740 pares por modelo. El ancho del dibujo es esquemático.

### 11 · Experimento de ventanas (20 s)

> «Probamos cuánto pasado ayuda. Con 24 horas de entrada, 52 semanas de entrenamiento dieron menor MAE que 4, 13 y 26. Al fijar 52 semanas, ampliar la entrada hasta siete días mejoró RNA y boosting; la LSTM apenas cambió. Son resultados exploratorios sobre los mismos bloques.»

### 12 · Métricas y comparación (35 s)

> «El MAE es la media de los errores absolutos: si predigo cinco y hubo cuatro, el error es uno. Con 52 semanas y 24 horas de entrada para todos, la LSTM logra 0,901; RNA 0,982; boosting 0,990; repetir la hora de ayer 1,239. También mostramos RMSE, que pesa más los errores grandes, y R² medio por estación y bloque. La LSTM recibe las 60 series juntas; su ventaja no se debe atribuir solo a la arquitectura.»

### 13 · Errores por grupo (25 s)

> «Cada grupo contiene diez estaciones y las tres barras comparan modelos, sin sumar sus errores. La LSTM tiene menor MAE en los seis grupos. Demanda alta muestra más error absoluto, pero también muchas más salidas por hora; la altura sola no demuestra peor calidad relativa.»

**Señalar demanda alta y baja.** Sus salidas medias son 3,455 y 0,441 por estación y hora. Los grupos fácil y difícil se definieron antes por R² de una primera RNA.

### 14 · Error por hora (20 s)

> «El error absoluto crece en las horas activas. A las 04:00 el MAE de la LSTM es 0,240; a las 18:00 llega a 1,438. También aumenta el volumen de salidas, así que esta curva no mide por sí sola la calidad relativa en cada hora.»

### 15 · Conclusiones y mejoras (1 min)

> «Hemos construido un sistema que predice las salidas de la próxima hora en 60 estaciones. Los tres modelos mejoran repetir la misma hora de ayer: entre un 20 y un 27 % menos de MAE con la configuración común. La LSTM logra el menor MAE con 24 horas de entrada. RNA y Gradient Boosting quedan algo por detrás, pero son modelos más simples: no trabajan con secuencias y no están ligados a estas 60 estaciones. Para usar el sistema en una fecha futura necesitaremos salidas recientes y pronósticos meteorológicos reales; la LSTM actual además está ligada a estas 60 estaciones. Después podremos ampliar el horizonte a 24 horas y usar las predicciones para planificar las rutas de los camiones que redistribuyen las bicicletas.»

## Controles de la presentación

- `F`: entrar o salir de pantalla completa.
- Flechas o espacio: cambiar de diapositiva. `N`: mostrar u ocultar las notas de orador.
- `E`: modo edición. Se hace clic en cualquier texto de una diapositiva y se escribe; los cambios se guardan solos en ese navegador. `Esc` sale del modo edición. `⌘S` (o el botón «Descargar HTML») descarga `video_practica_final.html` con los cambios: para que queden en el proyecto, sustituir con él `docs/video_practica_final.html`. «Restablecer» borra las ediciones. Antes de grabar, salir del modo edición.

## Precisiones para preguntas de defensa

- La selección filtrada se revisó tras resultados anteriores; conservó 56 estaciones y sustituyó cuatro. La evaluación es retrospectiva.
- `meteo=actual` significa meteorología **observada de la hora objetivo**, no un pronóstico archivado. En la demo esos valores se introducen a mano.
- Las curvas de ventanas exploran configuraciones sobre los mismos 29 bloques; el mínimo observado no es una evaluación independiente posterior a elegir la longitud.
- La LSTM usa pérdida L1 y entrada multivariante; RNA y boosting usan pérdida cuadrática y un ejemplo por estación. La comparación mide sistemas completos con información distinta.
- La demo produce 60 predicciones, pero requiere una fecha con salidas previas disponibles. Todavía no usa datos BiciMAD en vivo.
- Los datos por grupo y hora que sustentan las diapositivas 13 y 14 están en `docs/resultados_por_grupo_y_hora_26nov.csv`.

## Comando completo para ejecutar en el Mac

Copiar y pegar en el terminal. Hace toda la demo seguida, de la selección de estaciones a los resultados de la consulta, y se para si algún paso falla:

```bash
cd /Users/alfredofelices/PycharmProjects/PythonProject5 && set -e && \
gzip -dc data/cache/salidas_todas.csv.gz | head -n 4 && \
.venv/bin/python src/bicimadness/preprocesamiento/select_stations_filtered.py && \
head -n 4 data/processed/salidas_por_hora_sel60_filtrada.csv && \
.venv/bin/python modeloejemplo/rna/mostrar_ventana.py --estacion 43 --fecha "2022-01-15 18:00" && \
.venv/bin/python modeloejemplo/rna/ejemplo.py entrenar --datos sel60_filtrada && \
.venv/bin/python modeloejemplo/rna/ejemplo.py predecir --datos sel60_filtrada --fecha "2022-01-15 18:00" --temperatura 4.8 --precipitacion 0 && \
head -n 6 modeloejemplo/rna/sel60_filtrada/consultas/20220115_1800_20220115_1900/predicciones.csv && \
cat modeloejemplo/rna/sel60_filtrada/consultas/20220115_1800_20220115_1900/resumen.json; set +e
```
