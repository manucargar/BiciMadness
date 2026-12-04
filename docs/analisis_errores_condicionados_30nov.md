# Errores condicionados · 60 estaciones filtradas

**Fuente recuperada:** `/Users/alfredofelices/Downloads/results/estudio_ventanas_26nov/{rna,gradient_boosting,lstm}/semanas_52/`. Cada carpeta contiene `config.json`, `resumen.csv`, `resultados_folds.csv` y `predicciones.csv.gz`. Se verificó que las tres usan `salidas_por_hora_sel60_filtrada.csv`, 52 semanas, 24 horas y 29 bloques. Cada una tiene **584.640 predicciones** con las mismas claves fecha-estación-bloque y los mismos valores reales. Reproducir con `python docs/analizar_errores_condicionados.py /Users/alfredofelices/Downloads/results`; tabla completa: `docs/resultados_errores_condicionados_30nov.csv`.

Las métricas de esta tabla se calculan **agrupando predicciones** dentro de cada categoría. El MAE global coincide con el resumen porque todos los pares estación-bloque tienen 336 horas. El RMSE agrupado de este CSV no debe confundirse con el RMSE medio por estación-bloque de la comparación principal.

| Condición | Casos | RNA: MAE / sesgo | Boosting: MAE / sesgo | LSTM: MAE / sesgo |
|---|---:|---:|---:|---:|
| Todas | 584.640 | 0,9824 / −0,0223 | 0,9896 / −0,0027 | **0,9014** / −0,2303 |
| Lluvia | 44.400 | 0,8738 / −0,0311 | 0,8700 / +0,0329 | **0,7612** / −0,1639 |
| Seco | 540.240 | 0,9913 / −0,0215 | 0,9994 / −0,0056 | **0,9129** / −0,2358 |
| 18:00–20:00 | 73.080 | 1,4527 / −0,0194 | 1,4506 / −0,0376 | **1,3930** / −0,2302 |
| 03:00–05:00 | 73.080 | 0,3424 / −0,0374 | 0,3595 / +0,0197 | **0,2787** / −0,1477 |

**Sesgo = predicción media − valor real medio.** En lluvia el MAE es menor, pero también lo es el volumen real (1,1026 salidas frente a 1,5389 en seco). Esto no demuestra que predecir con lluvia sea intrínsecamente más fácil. En hora punta el real medio es 2,7030; de madrugada, 0,2824.

## Dónde gana y dónde pierde la LSTM

| Salidas reales por estación-hora | Casos (% del total) | RNA MAE | Boosting MAE | LSTM MAE | Sesgo LSTM |
|---|---:|---:|---:|---:|---:|
| 0 | 277.535 (47,5 %) | 0,5797 | 0,6167 | **0,3566** | +0,3566 |
| 1–2 | 184.348 (31,5 %) | 0,8361 | **0,8056** | 0,8858 | −0,1874 |
| 3 o más | 122.757 (21,0 %) | 2,1127 | **2,1091** | 2,1563 | −1,6216 |

En el grupo 1–2, **Boosting** tiene el menor MAE (0,8056); en 3+, también Boosting (2,1091). La LSTM gana el MAE global en gran medida por su ventaja en las muchas horas con cero salidas. En horas con 3 o más salidas infrapredice de media **1,6216** bicicletas. Esto es relevante para el uso organizativo: una métrica global puede ocultar los errores cuando la demanda es alta. La categoría se conoce **después** de observar la hora, por lo que es un diagnóstico retrospectivo y no una regla para elegir modelo antes de predecir.

## Conclusión para la memoria y la defensa

La LSTM minimiza mejor el error absoluto global, pero RNA y Boosting calibran mejor la media global y presentan menor MAE cuando la salida real es positiva. Si el coste de quedarse sin bicicletas es alto, la elección del modelo debería evaluarse con una métrica de infrapredicción, demanda alta y, en una fase futura, inventario disponible y coste de reposición. No se ha hecho aquí una comparación de coste real ni un experimento causal sobre variables de entrada.

**Reproducibilidad:** la carpeta completa está fuera del repositorio, en Downloads. Para la entrega final hay que adjuntar al menos las ejecuciones principales y el estudio de ventanas, o indicar de forma inequívoca cómo obtenerlas. El repositorio ignora `results/` en `.gitignore`, así que copiarlas allí no las incluiría por sí solo en Git.
