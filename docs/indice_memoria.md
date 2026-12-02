# Índice de la memoria final · BiciMadness

**Entrega:** 13 de diciembre de 2026. **Referencia:** versión funcional del 27 de noviembre. Este índice usa la selección vigente `sel60_filtrada` y los resultados del 26–27 de noviembre. La propuesta PDF indica «Grupo 3», mientras el enunciado facilitado indica «Grupo 82»: comprobar la identificación oficial antes de cerrar la portada.

## Portada y resumen

Título, grupo, integrantes, asignatura y fecha. Resumen de 150–200 palabras: problema, datos, técnicas, evaluación, resultado principal y límite operativo.

## 1. Introducción y objetivos

1.1. BiciMAD y la necesidad de anticipar salidas. La previsión puede ayudar a planificar reposición, pero el sistema actual no optimiza rutas ni calcula disponibilidad.

1.2. Objetivo medible: predecir las salidas de la próxima hora en 60 estaciones seleccionadas. Unidad: estación × hora; horizonte: una hora.

1.3. Preguntas: ¿se supera la referencia de ayer?, ¿qué modelo tiene menor error?, ¿cuánto historial ayuda?, ¿dónde y cuándo falla?, ¿qué relación tienen calendario y meteorología con las salidas?

1.4. Alcance de la versión entregada el 27 de noviembre y mejoras posteriores.

## 2. Fundamentos y estado del arte

2.1. Predicción de demanda de bicicletas compartidas a nivel de estación. Distinguir demanda, disponibilidad y redistribución.

2.2. Series temporales, ventanas de observaciones, variables conocidas de la hora objetivo y fuga temporal.

2.3. Fundamentos y justificación de MLP/RNA, Gradient Boosting y LSTM; referencias de persistencia y otros modelos si aparecen en tablas.

2.4. Trabajos relacionados: para cada publicación, datos, horizonte, método, métricas y diferencia con este proyecto. Verificar las tres referencias de `docs/propuesta.pdf`, sin copiar datos bibliográficos incompletos.

## 3. Datos y preparación

3.1. Fuentes y licencias: viajes de EMT (enero de 2021 a febrero de 2023), calendario laboral y meteorología horaria de Madrid-Retiro. Añadir enlaces exactos, fecha de descarga y cobertura.

3.2. Limpieza: JSON/CSV, conversión UTC→Europe/Madrid cuando procede, viajes de al menos 120 segundos, conteo por estación y hora, horas sin viajes a cero. Documentar datos faltantes y cambios de horario.

3.3. Selección de 60 estaciones: al menos 30 salidas en cada uno de 26 meses, filtro de cierres largos y seis grupos disjuntos de diez (demanda alta/baja, céntrica/afueras, fácil/difícil). La dificultad procede de una primera ronda anterior a agosto de 2022.

3.4. Conjunto final: **18.676 horas × 60 estaciones = 1.120.560 observaciones estación-hora**. Tabla de variables, tipo, origen y disponibilidad en el momento de la predicción.

3.5. Exploración: salidas por hora, tipo de día, meses, demanda por grupo, lluvia y temperatura; mapa. Fuente reproducible: `docs/analizar_variables.py` y `docs/resultados_variables_30nov.csv`.

## 4. Metodología

4.1. Formulación: entrada = N horas de salidas anteriores y variables de la hora objetivo; salida = salidas de esa hora. La LSTM multivariante recibe las 60 series; RNA y Boosting globales usan una estación por ejemplo.

4.2. Variables: hora (24 indicadores), día de la semana (7), mes (12), festivo, temperatura y precipitación. Escalado calculado solo con entrenamiento; los modelos globales vigentes no usan identificador de estación.

4.3. Modelos: RNA MLP 64–32 con pérdida cuadrática; HistGradientBoostingRegressor con pérdida cuadrática y elección de árboles por validación; LSTM de 64 unidades, una capa, pérdida L1 y AdamW. Consultar los `config.json` de cada ejecución para los parámetros exactos.

4.4. Validación: 52 semanas anteriores por bloque, 51 para ajuste y última para validación; dos semanas futuras de prueba; salto de dos semanas; 29 bloques comunes. Son 1.740 pares estación-bloque y 584.640 predicciones por ejecución común.

4.5. MAE, RMSE y R²: incluir fórmula y explicación. Los resultados principales son **promedios de métricas por estación y bloque**, no métricas de todas las predicciones agrupadas.

4.6. Comparación principal con 52 semanas + 24 h; sensibilidad exploratoria de semanas (4, 13, 26, 52) y ventana (1–7 días). Separar experimentos antiguos sobre `sel60`.

4.7. Contrastes: calcular el MAE medio de las 60 estaciones en cada uno de 29 bloques de test y aplicar t-test pareado sobre esas 29 diferencias, con ajuste de Holm para las comparaciones de cada estudio. Los entrenamientos de bloques vecinos se solapan: interpretar p-valores como exploratorios y acompañarlos de diferencia absoluta e intervalo. La ablación de la RNA compara cuatro configuraciones de calendario y meteorología manteniendo la ventana de salidas.

## 5. Implementación y reproducibilidad

5.1. Flujo `raw → cache → selección → ventanas → entrenamiento/validación → predicciones → métricas` y responsabilidad de cada módulo.

5.2. Entorno, dependencias, comandos, semilla, hardware cuando conste, salidas y tiempo de cómputo. La consulta guardada usa solo el primer año; las métricas principales proceden de 29 modelos por algoritmo.

5.3. Datos y artefactos incluidos en la entrega; viajes raw descargables por separado. Identificar la copia del 27 de noviembre y el registro de cambios posterior.

5.4. Verificación de los resultados del 26 de noviembre: las **30 carpetas completas** están en `/Users/alfredofelices/Downloads/results/estudio_ventanas_26nov/` y contienen configuración, folds y predicciones. No están dentro del repositorio y `results/` se ignora en Git; adjuntarlas o empaquetarlas explícitamente con la entrega final. El análisis de errores condicionado se reproduce desde esa carpeta.

## 6. Resultados

6.1. Patrones de demanda y variables: hora, laborable/festivo, lluvia, temperatura; cantidades y tamaños de muestra. Lluvia ajustada por mes × hora × tipo de día. Son asociaciones observacionales, no importancia de variables del modelo.

6.2. Comparación principal: **`sel60_filtrada`, 52 semanas + 24 h**.

| Sistema | MAE | RMSE | R² medio |
|---|---:|---:|---:|
| Ayer a la misma hora | 1,2390 | 1,9058 | −0,3092 |
| RNA global | 0,9824 | 1,4079 | 0,2708 |
| Gradient Boosting global | 0,9896 | 1,4065 | 0,2744 |
| LSTM multivariante | **0,9014** | **1,3801** | **0,2903** |

Fuente: `docs/analisis_ventanas_26nov.md` y `docs/resultados_ventanas_26nov.csv`. Reducción de MAE frente a ayer: LSTM 27,2 %, RNA 20,7 % y Boosting 20,1 %.

6.3. Longitud de entrenamiento y entrada: 52 semanas fue la mejor de las cuatro duraciones probadas. Con siete días RNA y Boosting llegan a MAE 0,9594; LSTM apenas cambia (0,9014→0,9015). Son mínimos observados en un estudio exploratorio.

6.4. Error por grupo y hora: LSTM tiene MAE 1,6132 en demanda alta y 0,4024 en baja; 1,438 a las 18:00 y 0,240 a las 04:00. Acompañar con volumen medio de salidas.

6.5. Sesgo: demanda real media 1,506 salidas/estación/hora; LSTM predice 1,275 (−0,230; ~−15 %), RNA 1,484 y Boosting 1,503. Discutir la infrapredicción pese al mejor MAE.

6.6. Ejemplo de consulta histórica del 15 de enero de 2022 a las 18:00. Su MAE de una hora no sustituye a la evaluación completa.

6.7. Coste de entrenamiento y predicción solo si se recuperan tiempos de las **mismas ejecuciones y dispositivo**; no mezclar tiempos antiguos de `sel60`.

6.8. **Análisis nuevo de errores condicionados** (`docs/analisis_errores_condicionados_30nov.md`): 47,5 % de las horas de test tienen cero salidas. La LSTM tiene MAE 0,3566 en estas horas frente a 0,6167 de Boosting, pero Boosting tiene menor MAE cuando el valor real es 1–2 (0,8056 frente a 0,8858) o 3+ (2,1091 frente a 2,1563). Mostrar también sesgo en lluvia y horas punta. Estos grupos se conocen después de observar el real, así que son diagnóstico retrospectivo.

6.9. T-test de los modelos principales: tabla de diferencias de MAE, IC 95 % nominal y p ajustado Holm con 29 pares temporales. Fuente: `docs/analisis_ttest_y_ablacion_01dic.md` y `docs/ttest_modelos_01dic.csv`. Explicar que significación estadística y relevancia práctica no son lo mismo.

6.10. Ablación calendario × meteorología de la RNA global (`docs/resumen_ablacion_01dic.csv`, `docs/ttest_ablacion_01dic.csv`, `docs/ablacion_calendario_meteo_01dic.png`): con ambas variables MAE 0,9849; solo calendario 0,9866; solo meteorología 1,0348; ninguna 1,0369. El calendario explícito aporta aproximadamente 0,05 MAE en los 29 bloques; la mejora incremental por meteorología observada es pequeña y no significativa en este experimento. La ablación se ejecutó en un entorno distinto del estudio principal del 26 de noviembre y sus valores absolutos deben presentarse por separado.

## 7. Discusión

7.1. Responder a cada pregunta del apartado 1.3, separando observación, interpretación e hipótesis.

7.2. La LSTM ve las 60 series y optimiza L1; RNA y Boosting ven una estación por ejemplo y optimizan pérdida cuadrática. Su ventaja observada describe el sistema completo; no aísla el efecto de la arquitectura.

7.3. Para una decisión real de reposición también hacen falta inventario actual, llegadas, capacidad y costes. Analizar estaciones de baja demanda y periodos excepcionales sin generalizar más allá de los datos.

## 8. Limitaciones y mejoras

8.1. Meteorología **observada en la hora objetivo**, equivalente a un pronóstico perfecto. Repetir con meteorología anterior o pronósticos archivados si es posible.

8.2. La búsqueda de ventanas usa los mismos bloques de prueba; requiere evaluación externa o validación anidada para afirmar mejora generalizable. Los grupos se construyeron con datos históricos y su análisis es exploratorio.

8.3. Solo 26 meses, una estación meteorológica, horizonte de una hora, sin entradas en vivo. Un t-test sobre pares estación-bloque puede infravalorar incertidumbre por dependencia temporal.

8.4. Trabajo futuro: llegadas, pronósticos reales, eventos, horizonte multihora y optimización de redistribución. Señalar qué no está implementado.

## 9. Conclusiones, referencias y anexos

Redactar 3–5 conclusiones con cifra y fuente. Bibliografía homogénea con DOI/URL y fechas de consulta. Anexos: 60 estaciones, parámetros, resultados completos, ejemplo de entrada/salida, reproducción y **registro de cambios desde el 27 de noviembre** (modificación, motivo, evidencia).

## Análisis adicionales recomendados

1. **Ya calculado:** descriptivos para `sel60_filtrada` en `docs/resultados_variables_30nov.csv`.
2. **Ya calculado:** ablación de RNA sobre `sel60_filtrada` con las cuatro combinaciones de calendario y meteorología, los mismos 29 bloques y la misma arquitectura. Evidencia completa en `entrega/evidencia_ttest_ablacion_01dic.zip`.
3. **Ya calculado:** sesgo y error condicionado a lluvia, hora punta y volumen real desde las predicciones completas recuperadas en Downloads. Script y CSV en `docs/`.
4. **Opcional:** tiempos y memoria en el mismo equipo; incertidumbre por bloque, evitando tratar 1.740 pares dependientes como independientes.

**Orden de redacción:** cerrar tablas y figuras, después datos y método, y por último discusión, conclusiones, resumen y registro de cambios. Cada afirmación cuantitativa debe llevar al CSV o configuración que la respalda.
