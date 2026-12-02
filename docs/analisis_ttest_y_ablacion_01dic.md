# T-test y ablación de variables · 1 de diciembre de 2026

## Pregunta y diseño

Se evalúan dos cuestiones distintas:

1. **Comparación de sistemas:** RNA global, Gradient Boosting global, LSTM multivariante y referencia «misma hora de ayer», con 52 semanas de entrenamiento, 24 horas de historial y las mismas 60 estaciones filtradas. Las carpetas completas están en `/Users/alfredofelices/Downloads/results/estudio_ventanas_26nov/{rna,gradient_boosting,lstm}/semanas_52/`.
2. **Ablación de la RNA global:** cuatro combinaciones de variables adicionales: calendario + meteorología, solo calendario, solo meteorología y ninguna. Las 24 salidas anteriores permanecen en todas. Se conservan datos, arquitectura, semilla, ventana, 52 semanas y los 29 bloques de prueba. Las cuatro ejecuciones nuevas usan el mismo entorno local (Python 3.12.2, scikit-learn 1.6.1, NumPy 1.26.4), `--jobs 4` y código actual. La meteorología de este diseño es la **observada de la hora objetivo**, equivalente a un pronóstico perfecto.

En ambos análisis se calcula primero el **MAE medio de las 60 estaciones en cada bloque de dos semanas**. El t-test pareado contrasta la diferencia de MAE entre dos configuraciones en los mismos **29 bloques**. La diferencia se define como MAE(A) − MAE(B): un valor negativo favorece a A. Los p-valores se corrigen por Holm dentro de la familia de comparaciones de cada análisis; los intervalos de confianza del 95 % del CSV son nominales, sin corrección múltiple.

**Límite inferencial:** los bloques de test no se solapan, pero sus ventanas de entrenamiento sí, y existe continuidad temporal. Por ello, ni siquiera las 29 diferencias son estrictamente independientes. Estos p-valores son una comprobación exploratoria de consistencia temporal, **no una prueba definitiva de generalización**. Las 1.740 parejas estación-bloque no se tratan como observaciones independientes. Además, la elección de configuraciones después de mirar resultados de test produce sesgo de selección.

## Comparación principal ya calculada

Fuente reproducible: `docs/comparar_ttest.py` y `docs/ttest_modelos_01dic.csv`. Valores medios aproximados: referencia 1,2390; RNA 0,9824; Boosting 0,9896; LSTM 0,9014.

La evidencia completa de los dos estudios, incluidos configuración, métricas por bloque y predicciones, se ha empaquetado en `entrega/evidencia_ttest_ablacion_01dic.zip` (7 ejecuciones). La figura de la ablación es `docs/ablacion_calendario_meteo_01dic.png`.

| Contraste (A − B) | Diferencia MAE | IC 95 % nominal | p ajustado Holm | Lectura |
|---|---:|---:|---:|---|
| LSTM − referencia | −0,3377 | [−0,3706; −0,3048] | 5,51·10⁻¹⁸ | Menor error de LSTM en los 29 bloques. |
| LSTM − RNA | −0,0811 | [−0,0908; −0,0713] | 6,93·10⁻¹⁶ | Menor error de LSTM en los 29 bloques. |
| LSTM − Boosting | −0,0883 | [−0,0967; −0,0799] | 3,57·10⁻¹⁸ | Menor error de LSTM en los 29 bloques. |
| RNA − Boosting | −0,0072 | [−0,0115; −0,0029] | 0,00186 | RNA gana en 22/29 bloques, pero la diferencia práctica es pequeña. |

La LSTM y RNA/Boosting no reciben la misma estructura de entrada ni minimizan la misma función de pérdida. Estos contrastes comparan **sistemas completos**, no aíslan el efecto de la arquitectura. Los otros dos contrastes frente a la referencia también figuran en el CSV.

## Ablación de calendario y meteorología de la RNA

Fuentes: `docs/resumen_ablacion_01dic.csv`, `docs/ttest_ablacion_01dic.csv` y las cuatro carpetas de ejecución indicadas en el primero. Se repitió la configuración completa con el entorno de las nuevas ablaciones. Su MAE **0,9849** difiere del **0,9824** histórico del 26 de noviembre. La configuración antigua declara Python 3.12.10 y no registra la versión de scikit-learn; la nueva usa Python 3.12.2 y scikit-learn 1.6.1. No podemos atribuir la diferencia a una causa concreta; por eso **no se mezcla la referencia histórica con la ablación**. Ambos estudios permanecen separados.

| Variables añadidas al historial de 24 h | MAE | RMSE medio | R² medio |
|---|---:|---:|---:|
| Ninguna | 1,0369 | 1,4601 | 0,2259 |
| Solo meteorología | 1,0348 | 1,4567 | 0,2289 |
| Solo calendario | 0,9866 | 1,4094 | 0,2682 |
| Calendario + meteorología | **0,9849** | **1,4083** | **0,2694** |

Los cuatro modelos conservan la misma ventana de salidas. `calendario` = hora, día de semana, mes y festivo; `meteorología` = temperatura y precipitación observadas de la hora objetivo. Un modelo «sin calendario» aún puede inferir parte de la hora y la rutina diaria a partir de las 24 salidas anteriores: la ablación mide **información explícita adicional**, no la ausencia absoluta de patrones temporales.

| Contraste (A − B) | Diferencia MAE | IC 95 % nominal | p ajustado Holm | Bloques donde A gana |
|---|---:|---:|---:|---:|
| Completo − solo calendario | −0,0018 | [−0,0071; +0,0035] | 1,000 | 15/29 |
| Completo − solo meteorología | −0,0500 | [−0,0579; −0,0420] | 1,05·10⁻¹² | 29/29 |
| Calendario − ninguna | −0,0503 | [−0,0576; −0,0430] | 1,69·10⁻¹³ | 29/29 |
| Meteorología − ninguna | −0,0021 | [−0,0091; +0,0049] | 1,000 | 16/29 |

Las otras dos comparaciones entre las cuatro configuraciones están en `docs/ttest_ablacion_01dic.csv`; el ajuste Holm abarca las seis. **Conclusión:** el calendario explícito reduce el MAE alrededor de 0,05 salidas por estación y hora en este diseño y la mejora aparece en los 29 bloques. La meteorología observada reduce el MAE entre 0,0018 y 0,0021, según las otras variables disponibles; con 29 bloques, esos dos contrastes no alcanzan p ajustado < 0,05. Esto no demuestra que la meteorología sea inútil en otros modelos, estaciones, horizontes o condiciones meteorológicas extremas. Tampoco justifica usar en producción la observación de una hora futura.

![MAE de las cuatro configuraciones e intervalos de las diferencias pareadas](ablacion_calendario_meteo_01dic.png)

Estas configuraciones se han comparado en los mismos bloques de test utilizados para estudiar ventanas y modelos. La tabla describe el rendimiento retrospectivo en esta muestra; una estimación final tras elegir variables necesitaría un periodo de test nuevo. Para operación real, la meteorología observada de la hora objetivo debe sustituirse por pronóstico archivado o meteorología anterior y volver a evaluar.

## Reproducción del t-test principal

```bash
python docs/comparar_ttest.py --salida docs/ttest_modelos_01dic.csv --referencia \
  rna=/Users/alfredofelices/Downloads/results/estudio_ventanas_26nov/rna/semanas_52 \
  boosting=/Users/alfredofelices/Downloads/results/estudio_ventanas_26nov/gradient_boosting/semanas_52 \
  lstm=/Users/alfredofelices/Downloads/results/estudio_ventanas_26nov/lstm/semanas_52
```

Para reproducir **ambos** t-tests sin la carpeta Downloads, extraer `entrega/evidencia_ttest_ablacion_01dic.zip` en una carpeta temporal y ejecutar allí `docs/comparar_ttest.py` con estas rutas relativas:

```bash
python docs/comparar_ttest.py --salida ttest_modelos_recalculado.csv --referencia \
  rna=resultados/modelos_26nov/rna boosting=resultados/modelos_26nov/boosting \
  lstm=resultados/modelos_26nov/lstm
python docs/comparar_ttest.py --salida ttest_ablacion_recalculado.csv \
  completo=resultados/ablacion_01dic/completo calendario=resultados/ablacion_01dic/calendario \
  meteorologia=resultados/ablacion_01dic/meteorologia ninguna=resultados/ablacion_01dic/ninguna
```
