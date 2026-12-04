# Análisis adicional de las variables · selección filtrada

**Fecha:** 30 de noviembre de 2026. **Datos:** `data/processed/salidas_por_hora_sel60_filtrada.csv` (18.676 horas entre el 1 de enero de 2021 a las 01:00 y el 18 de febrero de 2023 a las 04:00; 60 estaciones por hora), grupos de `estaciones_seleccionadas_filtradas.csv` y meteorología de `data/raw/meteo_horario.csv`. Reproducir con `python docs/analizar_variables.py`; tabla completa en `docs/resultados_variables_30nov.csv`.

La magnitud es la **media de salidas por estación y hora**. Cada hora tiene el mismo peso. Este análisis describe la demanda observada; **no mide cuánto mejora un modelo al incluir una variable, ni demuestra causalidad**.

| Comparación | Resultado | Lectura prudente |
|---|---:|---|
| 19:00 frente a 04:00 | 2,8835 frente a 0,1889 | La actividad horaria cambia mucho; explica por qué conviene informar del error junto con el volumen. |
| Laborable ordinario / fin de semana / festivo laborable | 1,6467 / 1,2519 / 0,9854 | El calendario separa patrones de demanda distintos; los tres conjuntos tienen 12.744 / 5.333 / 599 horas. |
| Hora lluviosa / seca, sin ajuste | 1,1720 / 1,5447 | Asociación descriptiva en 1.602 / 17.074 horas; las horas lluviosas pueden ocurrir en otras épocas y horarios. |
| Lluvia / seco, mismo mes × hora × tipo de día | 1,2394 / 1,8281 | Diferencia de −0,5887 salidas (−32,2 % respecto a seco) en los estratos con al menos tres horas de cada tipo. Se pondera cada estrato por sus horas lluviosas (1.238 horas en total). |
| Temperatura <5 °C / ≥25 °C | 0,6732 / 2,3563 | Gran contraste descriptivo, mezclado con estación del año y otros factores. |

Por demanda, en la comparación de lluvia ajustada, las diez estaciones de demanda alta pasan de 4,0270 salidas en seco a 2,7217 con lluvia (−32,4 %); las diez de baja pasan de 0,5394 a 0,3580 (−33,6 %). Los porcentajes son parecidos, pero las diferencias absolutas difieren mucho. El ajuste controla **mes, hora y tipo de día**, no temperatura, eventos, cambios del servicio ni tendencias entre años.

## Cómo convertir esto en una sección de resultados

1. Gráfico de 24 horas con salidas medias y, en otro eje o panel, MAE por hora de los tres modelos. El MAE crece en horas activas y no debe interpretarse aislado del volumen.
2. Tabla de los tres tipos de día con tamaño de muestra. Evitar llamar «efecto del festivo» a la diferencia observada.
3. Tabla lluvia/seco ajustada con nota de estratos y cobertura (1.238 de 1.602 horas lluviosas). Puede citarse como indicio de que la precipitación contiene información útil, pero la **contribución predictiva** requiere una ablación en los mismos bloques.
4. Distribución por grupos y temperatura para proponer por qué ciertos errores son mayores. Una figura de dispersión temperatura-demanda debe llevar mes o época del año para mostrar el posible factor de confusión.

## Experimento de ablación que falta

Ejecutar sobre `sel60_filtrada` los mismos 29 bloques con tres configuraciones de un modelo: todas las variables, sin temperatura/precipitación y con meteorología anterior. Mantener arquitectura, ventana, semanas, semilla y validación. Comparar **MAE por bloque** y diferencias frente al modelo completo; conservar `config.json` y las predicciones. Para hora, día, mes y festivo se necesitan ejecuciones equivalentes cambiando cada grupo de variables. Como las opciones de variables están fijadas en la CLI vigente, esto requiere una ampliación controlada del script o un experimento separado; no se ha realizado aquí. Los experimentos viejos sobre `sel60` son otro conjunto de estaciones.
