# Análisis de las ventanas · selección filtrada, 26 nov 2026

Fuente compacta: [resultados_ventanas_26nov.csv](resultados_ventanas_26nov.csv), extraído de las 30 ejecuciones entregadas en `estudio_ventanas_26nov`. Se comprobaron los 30 `resumen.csv`, `config.json`, `resultados_folds.csv`, `error_por_hora.csv`, `errores_por_grupo.csv` y `predicciones.csv.gz`: todos contienen 60 estaciones y 29 bloques (1.740 pares estación–bloque), con meteorología observada en la hora objetivo. RNA y Gradient Boosting usan pérdida cuadrática; la LSTM multivariante mantiene pérdida L1. El dispositivo CUDA/CPU no consta en los archivos de configuración de las ejecuciones LSTM repetidas.

## Semanas de entrenamiento, con entrada de 24 horas

| Modelo · MAE | 4 semanas | 13 semanas | 26 semanas | 52 semanas |
|---|---:|---:|---:|---:|
| RNA global | 1,0563 | 1,0232 | 1,0018 | **0,9824** |
| Gradient Boosting global | 1,0416 | 1,0149 | 1,0060 | **0,9896** |
| LSTM multivariante | 1,0179 | 0,9329 | 0,9218 | **0,9014** |

Las 52 semanas dan el menor MAE de los cuatro tamaños probados en los tres modelos. Cuatro semanas incluyen una semana de validación y dejan tres para ajustar. Los resultados **no apoyan** afirmar que una duración intermedia sea mejor por evitar ruido o sobreajuste en este rango; eso era una hipótesis que se puso a prueba.

## Historial de entrada, con 52 semanas de entrenamiento

| Modelo · MAE | 1 día | 2 días | 3 días | 4 días | 5 días | 6 días | 7 días |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNA global | 0,9824 | 0,9760 | 0,9720 | 0,9675 | 0,9658 | 0,9608 | **0,9594** |
| Gradient Boosting global | 0,9896 | 0,9804 | 0,9762 | 0,9735 | 0,9702 | 0,9651 | **0,9594** |
| LSTM multivariante | 0,9014 | 0,9012 | 0,9013 | 0,9015 | **0,9011** | 0,9016 | 0,9015 |

RNA mejora 0,0230 MAE (2,3 %) entre 1 y 7 días y Gradient Boosting 0,0302 (3,1 %); sus mejoras aparecen en 23 y 26 de los 29 bloques, respectivamente. La diferencia de la LSTM entre 1 y 7 días es +0,0001 MAE tras redondeo de los resúmenes, despreciable frente a los cambios de los otros modelos. Cinco días es su menor valor observado, pero la ventaja de 0,0003 respecto a un día no justifica afirmar que cinco días sean óptimos; además, las ejecuciones LSTM no registran qué dispositivo se usó.

## Lectura de métricas y errores

Con la configuración común de **52 semanas + 1 día**, la LSTM tiene menor MAE (0,9014), menor RMSE (1,3801) y mayor R² medio (0,2903) que RNA (0,9824; 1,4079; 0,2708) y Gradient Boosting (0,9896; 1,4065; 0,2744). La referencia «misma hora de ayer» obtiene MAE 1,239, RMSE 1,9058 y R² medio −0,3092. Estos son promedios de métricas por estación y bloque, no métricas calculadas sobre todas las horas agrupadas.

Al permitir **7 días** de entrada en RNA y Gradient Boosting, ambos llegan a MAE 0,9594. En esa comparación exploratoria, Gradient Boosting presenta RMSE 1,3632 y R² medio 0,3200; RNA, 1,3658 y 0,3181. La LSTM de 7 días mantiene MAE 0,9015, pero RMSE 1,3813 y R² medio 0,2891. Por tanto, el «mejor» depende de la métrica y de la longitud de entrada; la diapositiva de comparación directa debe indicar claramente la configuración común de un día.

En los 29 bloques con 52 semanas + 1 día, la media real es **1,506 salidas** por estación y hora. La LSTM predice de media **1,275**, un sesgo de **−0,230 salidas** (aproximadamente −15 %). RNA predice 1,484 (−0,022) y Gradient Boosting 1,503 (−0,003). La ventaja de la LSTM en MAE convive con esa infrapredicción; no debe describirse como una predicción sin sesgo.

Los errores absolutos mayores aparecen en horas de más actividad: por ejemplo, a las 18:00 el MAE de la configuración común es 1,438 en LSTM, 1,501 en RNA y 1,501 en Gradient Boosting; a las 04:00 es 0,240, 0,292 y 0,316. Las estaciones de demanda alta tienen mayor MAE absoluto que las de demanda baja, pero también más salidas; este dato aislado no demuestra que el modelo las trate peor en términos relativos.

## Límites para la presentación

- El estudio de ventanas usa los mismos bloques de test para explorar longitudes. Los mejores valores observados son **exploratorios**; no constituyen una evaluación independiente tras seleccionar hiperparámetros.
- La LSTM recibe las 60 series a la vez, mientras RNA y Gradient Boosting globales reciben una estación por ejemplo. La diferencia no aísla solo el efecto de la arquitectura.
- `meteo=actual` usa observaciones de la hora objetivo, equivalente a un pronóstico perfecto. Los errores con pronósticos reales podrían ser distintos.
- Los datos muestran que 52 semanas son mejores entre las cuatro duraciones probadas y que 7 días son mejores para RNA y Gradient Boosting entre las siete ventanas probadas. No permiten afirmar qué ocurriría fuera de esos rangos.
