# Guía completa para la defensa oral · BiciMadness

**Base de la defensa:** versión funcional del 27 de noviembre de 2026 y resultados de `sel60_filtrada` del 26–27 de noviembre. Esta guía sirve para estudiar y responder preguntas; no conviene recitarla literalmente. Comprobar antes de presentarse si el grupo oficial es **82** (enunciado actual) o **3** (`docs/propuesta.pdf`).

## 1. Explicación de un minuto

> «Nuestro problema es anticipar cuántas bicicletas saldrán de cada estación BiciMAD durante la próxima hora. Convertimos los viajes históricos de enero de 2021 a febrero de 2023 en series horarias, seleccionamos 60 estaciones diversas y combinamos las salidas recientes con calendario y meteorología. Comparamos una RNA, Gradient Boosting y una LSTM mediante 29 bloques cronológicos de prueba. Con 52 semanas de entrenamiento y 24 horas de historial, la LSTM obtiene MAE 0,9014 frente a 1,2390 de repetir la misma hora de ayer: un 27,2 % menos. También detectamos límites: la LSTM infrapredice en promedio y la meteorología usada es la observada en la hora que predecimos. Hoy tenemos una evaluación histórica y una consulta de demostración; para uso real harían falta datos recientes y pronósticos meteorológicos.»

## 2. Del problema a la entrada del modelo

**Problema real.** Una estación puede tener demanda futura superior a las bicicletas disponibles. Estimar salidas ayuda a priorizar posibles reposiciones. Nuestro objetivo es **demanda de salidas**, no bicicletas disponibles, llegadas, ocupación ni rutas de camiones. Una buena predicción es una entrada a esa decisión, no la decisión completa.

**Dato objetivo.** Para la estación `e` y hora `t`, `y(e,t)` es el número entero de viajes que empiezan allí durante esa hora. El modelo devuelve una predicción continua no negativa. Al medir MAE se conserva el valor continuo; en la demo puede mostrarse redondeado.

**Ventana.** Si N=24, las salidas de `t−24` a `t−1` forman el historial; se añaden características de `t`. El valor real `y(e,t)` queda fuera de la entrada. La LSTM multivariante ve una secuencia de 24 horas con 60 canales y predice 60 valores simultáneamente. RNA y Boosting globales reciben una estación por fila, sin ID de estación en la configuración vigente.

**Variables de calendario.** Hora, día de semana y mes se codifican como categorías one-hot (24, 7 y 12 columnas). Festivo es binaria. Es correcto conocerlas antes de la hora objetivo. La columna `dia_semana` del CSV se crea durante preparación; las variables finales se calculan de la fecha en `datos.py`.

**Meteorología.** Temperatura en °C y precipitación en mm/h de Madrid-Retiro. La configuración principal `meteo=actual` toma la observación de la hora objetivo, que en una predicción futura sería desconocida. Equivale a un pronóstico perfecto; es la limitación más importante al interpretar los errores operativos. `meteo=anterior` usa la hora previa y sí podría conocerse al instante de predicción, pero los resultados de esa modalidad que figuran en `results/` pertenecen al conjunto antiguo `sel60`.

## 3. Qué hicimos con los datos

1. Descargamos los históricos de viajes abiertos de EMT de 2021, 2022 y enero–febrero de 2023, más calendario laboral y meteorología horaria. Los viajes raw ocupan más de 2 GB y no forman parte del ZIP reducido; sí se incluyen los CSV procesados necesarios para entrenar.
2. `preprocess.py` interpreta los formatos JSON y CSV. En JSON convierte la hora UTC a Europe/Madrid; en CSV usa la hora local. Se descartan viajes de menos de 120 segundos y se cuentan desbloqueos por estación y hora.
3. Se completan con cero las horas sin salidas. La serie filtrada tiene **18.676 horas y 60 estaciones**: 1.120.560 filas estación-hora. No confundir una hora sin salidas con una estación cerrada: por ello existe un filtro adicional de actividad.
4. `select_stations_filtered.py` exige al menos 30 salidas en cada mes de los 26 observados y descarta estaciones con dos semanas completas consecutivas por debajo del 10 % de su mediana semanal; la semana de Filomena se excluye de ese filtro. Después selecciona seis grupos disjuntos de diez: más/menos demanda, cerca de lugares céntricos, lejos de Sol con separación mínima y fáciles/difíciles según R² de una primera ronda.
5. La primera ronda para dificultad se calculó con bloques anteriores a agosto de 2022. Su procedimiento de ajuste usó validación aleatoria y solo sirve para seleccionar grupos; las evaluaciones finales usan validación cronológica. La muestra seleccionada sigue siendo retrospectiva y no representa necesariamente toda la red BiciMAD.

**Si preguntan por qué seis grupos:** permite estudiar el error en estaciones con demanda, ubicación y dificultad diferentes y evita que una muestra formada solo por estaciones populares oculte las de baja actividad.

## 4. Modelos y decisiones técnicas

| Modelo | Entrada/salida | Cómo aprende | Razón para incluirlo |
|---|---|---|---|
| Referencia «ayer» | Valor de la misma estación 24 h antes | No entrena | Comprueba que IA aporta algo frente a una regla simple. |
| RNA/MLP global | Una estación por ejemplo; salida escalar | Capas densas 64–32, pérdida cuadrática, escalado y selección por validación | Captura relaciones no lineales sin una red por estación. |
| Gradient Boosting global | Una estación por ejemplo; salida escalar | Árboles sumados, pérdida cuadrática, número elegido en validación | Método no neuronal fuerte para datos tabulares. |
| LSTM multivariante | 60 series en la misma secuencia; salida de 60 valores | Memoria recurrente, 64 unidades, pérdida L1, AdamW | Puede aprender dependencias temporales y entre estaciones. |

**RNA:** `MLPRegressor` con dos capas ocultas. Cada bloque se escala con las filas de ajuste y reserva la última semana para elegir el mejor estado; no se usa el test para escalado ni parada. La red global reúne ejemplos de todas las estaciones y puede generalizar a otra estación con historial y variables compatibles; no se ha medido esa transferencia a estaciones nuevas.

**Boosting:** `HistGradientBoostingRegressor`. Ajusta hasta 300 árboles en la configuración principal y selecciona el número con menor error en la semana de validación. No necesita escalado de entrada. La profundidad no se fija explícitamente.

**LSTM:** secuencia de 24 pasos con 60 canales, salida de 60 valores. Una capa de 64 unidades, cabeza densa, AdamW, hasta 30 épocas y paciencia 5; la última semana es validación. El dropout configurado es 0,1 en la cabeza; PyTorch no aplica dropout interno de LSTM con una sola capa. Escala cada canal usando solo ajuste.

**Comparación importante:** no es una prueba aislada de MLP frente a LSTM. La LSTM recibe 60 historiales a la vez y minimiza pérdida L1; RNA y Boosting ven una estación por ejemplo y minimizan pérdida cuadrática. Las cifras comparan **sistemas completos** bajo el mismo periodo de prueba y variables, pero con distinta estructura de entrada y función de pérdida.

## 5. Cómo evaluamos

**Partición temporal deslizante.** Para cada bloque, se toman las 52 semanas anteriores: primeras 51 para ajustar y última semana para validación. Las dos semanas siguientes son test. El inicio de test avanza dos semanas y se repite 29 veces. Los modelos se vuelven a entrenar para cada bloque y se comparan sobre las mismas fechas. Cada ejecución produce 60 × 29 = **1.740 pares estación-bloque** y 60 × 29 × 336 = **584.640 predicciones**.

**Por qué no barajar datos:** se introduciría información del futuro en el entrenamiento. La validación cronológica se usa para elegir parada/árboles sin mirar el test. El estudio de ventanas, en cambio, comparó configuraciones mirando esos mismos 29 tests: sus mejores longitudes son exploratorias y requerirían una evaluación posterior independiente.

**Métricas.** `MAE = media(|real−predicho|)` en salidas por estación y hora; penaliza cada error linealmente. `RMSE = raíz(media((real−predicho)²))`; pesa más errores grandes. `R² = 1−SSE/SST`; puede ser negativo si se rinde peor que predecir la media del tramo. Los valores de la tabla principal promedian las métricas calculadas por estación y bloque; por eso no equivalen exactamente a métricas agrupadas de todas las filas. El R² de estaciones con casi todas las horas a cero es inestable y suele ser bajo.

**Referencia de ayer:** mismo valor de la estación 24 h antes. Es sencilla y reproducible; su R² medio negativo confirma que repetir ayer no explica suficientemente las variaciones locales. Su MAE es 1,2390 en la selección filtrada y configuración común.

## 6. Resultados que hay que saber explicar

### Comparación principal: 52 semanas + 24 horas

| Sistema | MAE | RMSE | R² medio | Reducción de MAE frente a ayer |
|---|---:|---:|---:|---:|
| Ayer | 1,2390 | 1,9058 | −0,3092 | — |
| RNA global | 0,9824 | 1,4079 | 0,2708 | 20,7 % |
| Boosting global | 0,9896 | 1,4065 | 0,2744 | 20,1 % |
| LSTM multivariante | **0,9014** | **1,3801** | **0,2903** | **27,2 %** |

Fuente: `docs/analisis_ventanas_26nov.md` y `docs/resultados_ventanas_26nov.csv`. Una unidad de MAE es una bicicleta de error absoluto medio por estación y hora, según la forma de promediar. La LSTM es la mejor por las tres métricas en la configuración común de 24 h.

**Contraste estadístico exploratorio.** Para evitar tratar 1.740 parejas estación-bloque como independientes, promediamos el MAE de las 60 estaciones dentro de cada uno de los 29 bloques temporales y aplicamos un t-test pareado sobre 29 diferencias. Tras ajustar con Holm las seis comparaciones entre RNA, Boosting, LSTM y referencia, todas tienen p < 0,05. Por ejemplo, LSTM − RNA = **−0,0811 MAE** (p ajustado 6,93·10⁻¹⁶); RNA − Boosting = **−0,0072** (p ajustado 0,00186), diferencia estadísticamente detectable pero pequeña en la práctica. Los periodos de entrenamiento se solapan y se han explorado configuraciones usando los mismos tests: los p-valores se interpretan con prudencia, no como prueba definitiva para datos futuros. Tabla y método en `docs/analisis_ttest_y_ablacion_01dic.md`.

### Semanas y longitud del historial

Con 24 h de entrada, **52 semanas** fue la mejor de 4, 13, 26 y 52 para los tres modelos. No se puede afirmar qué ocurriría con más de 52 semanas. Fijadas 52 semanas, RNA pasa de MAE **0,9824 a 0,9594** y Boosting de **0,9896 a 0,9594** al ampliar de 1 a 7 días. La LSTM permanece cerca de **0,901**; la diferencia entre 1 y 7 días es despreciable. «Cinco días es óptimo para LSTM» sería injustificado: su mínimo observado (0,9011) es solo 0,0003 menor que con un día.

Con siete días, Boosting tiene RMSE 1,3632 y R² 0,3200 frente a RMSE 1,3813 y R² 0,2891 de LSTM; **el mejor sistema depende de la métrica y de la longitud**. No unir esa comparación a la tabla de 24 h sin decir que se cambió la entrada.

### Grupos, horarios y sesgo

La LSTM tiene menor MAE que RNA y Boosting en los seis grupos de diez. En demanda alta: MAE 1,6132 y salidas reales medias 3,455; en demanda baja: MAE 0,4024 y salidas 0,441. Mayor error absoluto en estaciones populares no prueba peor precisión relativa. A las 04:00 el MAE de LSTM es 0,240; a las 18:00 es 1,438, coincidiendo con mucha más actividad.

El real medio es **1,506** salidas/estación/hora y la LSTM predice **1,275**: sesgo **−0,230** (aprox. −15 %). RNA predice 1,484 y Boosting 1,503. Minimizar L1 favorece una predicción cercana a la mediana condicional y puede contribuir a infrapredecir eventos altos, pero no hemos aislado esa causa. Para redistribución, subestimar salidas puede llevar a preparar menos bicicletas de las necesarias; conviene estudiar coste asimétrico y calibración.

El análisis de las predicciones completas explica mejor la comparación: **47,5 %** de las horas de test tienen cero salidas. Ahí LSTM logra MAE **0,3566** frente a **0,6167** de Boosting. Cuando el real es 1–2, Boosting obtiene **0,8056** frente a **0,8858** de LSTM; con 3 o más, **2,1091** frente a **2,1563**. La LSTM infrapredice **1,6216** salidas de media en este último grupo. La categoría basada en el real solo puede usarse para diagnóstico posterior, nunca para elegir modelo antes de predecir. Fuente: `docs/analisis_errores_condicionados_30nov.md`.

### Análisis nuevo de variables

En las 18.676 horas, la salida media es **2,8835** a las 19:00 y **0,1889** a las 04:00. En laborables ordinarios es 1,6467; en fines de semana 1,2519; en festivos laborables 0,9854. En horas lluviosas es 1,1720 frente a 1,5447 en secas. Tras comparar dentro del mismo mes × hora × tipo de día, 1,2394 frente a 1,8281 (−32,2 %); cubre 1.238 horas lluviosas con estratos suficientes. Es una **asociación**, no efecto causal de lluvia ni mejora de MAE por incluirla. Fuente: `docs/analisis_variables_30nov.md`.

### Ablación de calendario y meteorología · 1 de diciembre

Reentrenamos **la misma RNA global** en cuatro configuraciones. Las 24 salidas anteriores permanecen en todas; solo cambian las variables adicionales. En el mismo entorno local y los mismos 29 bloques, el MAE fue **1,0369** sin variables adicionales, **1,0348** con solo meteorología, **0,9866** con solo calendario y **0,9849** con ambos grupos. El calendario incluye hora, día, mes y festivo; la meteorología incluye temperatura y precipitación observadas de la hora objetivo.

El calendario reduce el MAE alrededor de **0,05** tanto si hay meteorología como si no; gana en los **29 bloques** de cada contraste y el p ajustado Holm es inferior a 0,05. Añadir meteorología al calendario reduce el MAE solo **0,0018**; el p ajustado es **1,0**. Añadir meteorología sin calendario reduce el MAE **0,0021**, también sin significación. Por tanto, en **esta RNA y este conjunto** el calendario explícito aporta una mejora consistente; no encontramos evidencia de una mejora adicional estable por la meteorología. La gran diferencia observada entre horas lluviosas y secas no contradice esto: describe la demanda, mientras la ablación mide información incremental para el modelo.

**No mezclar tablas:** el MAE de la RNA completa en la comparación histórica de tres modelos es **0,9824**; en la ablación repetida es **0,9849**. La ejecución antigua declara Python 3.12.10 y no registra la versión de scikit-learn; las nuevas usan Python 3.12.2 y scikit-learn 1.6.1. No sabemos qué explica exactamente la diferencia. Las cuatro cifras de la ablación son comparables entre sí porque comparten entorno, código y protocolo. Detalles, intervalos y figura en `docs/analisis_ttest_y_ablacion_01dic.md`.

## 7. Conclusiones defendibles

1. Los tres sistemas aprendidos superan la regla de ayer en MAE; con la configuración común la mayor reducción es la de LSTM, **27,2 %**.
2. Más semanas de entrenamiento ayudaron en el rango probado; más historial reciente ayudó a RNA y Boosting, pero apenas a LSTM.
3. El MAE absoluto aumenta en horas y estaciones de más uso. Hace falta compararlo con el volumen y con los errores grandes, no solo con el MAE global.
4. La LSTM obtiene menor MAE y, a la vez, presenta **infrapredicción media**. La elección operativa de modelo exige atender al coste de quedarse sin bicicletas.
5. Los resultados son históricos. La meteorología observada de la hora objetivo y la ausencia de datos BiciMAD en vivo limitan su uso futuro directo.

## 8. Preguntas probables y respuestas breves

**¿Por qué 60 estaciones y no todas?** Para tener diversidad controlada de demanda, ubicación y dificultad y un coste experimental manejable. El filtro excluye cierres prolongados. No afirmamos representatividad estadística de toda BiciMAD.

**¿Por qué descartar trayectos de menos de dos minutos?** Reducir desbloqueos fallidos o viajes anómalos que inflarían la salida útil. El umbral es una decisión de limpieza; debería estudiarse su sensibilidad si se quisiera estimar todo desbloqueo.

**¿Qué cambia entre RNA global y LSTM multivariante?** La primera aprende una relación compartida con una estación por ejemplo; la segunda observa simultáneamente el historial de las 60 y devuelve 60 salidas. No podemos atribuir toda la diferencia a la memoria LSTM.

**¿Por qué una semana de validación?** Permite seleccionar parada/árboles con datos posteriores al ajuste y anteriores al test. Se hace de nuevo en cada bloque.

**¿Hay fuga de datos?** La salida objetivo no entra en la ventana y el test queda cronológicamente posterior. Sí hay una condición optimista explícita: meteorología observada de la hora objetivo, equivalente a pronóstico perfecto. Además la exploración de ventanas usa el test para seleccionar configuración.

**¿Qué significa R² negativo en la referencia?** La referencia explica peor la variación del bloque que predecir su media. El R² medio no es el R² de todas las predicciones juntas.

**¿Son significativas las diferencias?** Sí en el t-test exploratorio sobre 29 medias por bloque, con ajuste de Holm; incluso RNA frente a Boosting tiene p ajustado 0,00186, aunque su diferencia de MAE es solo 0,0072. Un t-test con 1.740 pares como si fueran independientes sobrestimaría la evidencia. La evaluación en un periodo externo permitiría valorar mejor la generalización.

**¿Qué t-test hemos añadido?** Comparamos las 29 medias de MAE por bloque de test, con las mismas fechas y estaciones para cada par de modelos, y corregimos los p-valores con Holm. Las seis comparaciones principales quedan por debajo de 0,05. Sigue siendo un análisis exploratorio porque los entrenamientos se solapan.

**¿Por qué lluvia parece importante y mejora poco el modelo?** La demanda observada y la contribución predictiva son preguntas distintas. Ya hicimos la ablación final sobre `sel60_filtrada`: la meteorología observada reduce el MAE de la RNA solo 0,0018 cuando el calendario está presente, sin significación en el t-test por bloque. Calendario e historial pueden capturar parte del patrón; también puede haber confusión por época y hora. No extrapolamos el resultado a otros modelos.

**¿Podemos usarlo mañana?** Aún no: hay que obtener salidas recientes, pronóstico meteorológico real y comprobar cambio de distribución desde 2023. Para planificar bicicletas también faltan llegadas e inventario.

**¿Por qué la LSTM infrapredice si gana en MAE?** El MAE mide tamaño absoluto medio, no dirección. La pérdida L1 y los picos poco frecuentes son explicaciones posibles, no demostradas. Hay que mirar el sesgo y el coste de infraestimar.

**¿Por qué el experimento de siete días no prueba que sea mejor en producción?** Se escogió mirando los mismos 29 bloques. Hace falta un periodo nuevo o validación anidada para estimar rendimiento tras escoger longitud.

**¿Qué mejora posterior al 27 podemos documentar?** El análisis descriptivo de variables del 30 de noviembre y la ablación/t-tests del 1 de diciembre son mejoras verificables: scripts, CSV, figura y un ZIP con configuraciones, métricas por bloque y predicciones. Documentar fecha, motivo y conclusión en el registro de cambios.

## 9. Demostración y reparto de preparación

**Demo corta:** mostrar una fila de salidas procesadas, una ventana de 24 h, ejecutar la consulta histórica con un modelo guardado, abrir predicciones y comparar con el real. El guion exacto del vídeo está en `docs/guion_video_27nov.md`; para defensa basta una secuencia que pueda reproducirse sin descargar los viajes raw. Indicar que la consulta del 15 de enero de 2022 usa datos históricos y meteorología conocida de esa hora.

**Cada integrante debe poder dibujar** la ventana, explicar el corte temporal y las tres métricas, identificar por qué se eligió su técnica, leer la tabla principal, interpretar un error alto en demanda alta, y decir una limitación y una mejora. Repartir quién presenta cada sección, pero ensayar preguntas cruzadas.

**Antes de entregar:** confirmar que las cifras citadas pertenecen a `sel60_filtrada`; conservar el ZIP o copia identificable del 27; añadir en la memoria un registro de cambios posterior; comprobar el grupo oficial en portada y las referencias académicas completas. Las cifras antiguas de `results/sel60_*` o `docs/seguimiento_20nov.md` no deben mezclarse con la comparación principal.

**Evidencia localizada:** las 30 carpetas completas están en `/Users/alfredofelices/Downloads/results/estudio_ventanas_26nov/`. Para que las cifras sean auditables en la entrega final, adjuntarlas o empaquetarlas expresamente: están fuera del repositorio y `results/` está ignorado por Git. Se han verificado las tres configuraciones principales y el alineamiento de sus 584.640 predicciones por modelo.
