# BiciMadness · Entrega funcional del 27 de noviembre de 2026

El proyecto predice las salidas de bicicletas por estación y hora con RNA, Gradient Boosting y LSTM. La entrega contiene `requirements.txt`, `src/`, `data/` y este README. Incluye los CSV procesados de las 60 estaciones filtradas, calendario, meteorología y tres modelos entrenados. Los viajes raw de BiciMAD se obtienen por separado porque ocupan más de 2 GB.

## Instalación

Usar Python 3.10 o 3.11. Desde la carpeta que contiene este README:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

En Windows PowerShell, las dos primeras órdenes son `py -m venv .venv` y `.venv\Scripts\Activate.ps1`. Las dependencias son NumPy 2.2.6, scikit-learn 1.7.2, SciPy 1.15.3, Joblib 1.6.0, PyTorch >=2.2 y tzdata. No se necesitan credenciales ni GPU.

## Comprobar los modelos ya entrenados

Los modelos de `src/bicimadness/modelos_entrenados/` se pueden consultar sin descargar los viajes raw:

```bash
python src/bicimadness/modelos_entrenados/consultar.py rna "2022-01-15 18:00"
python src/bicimadness/modelos_entrenados/consultar.py gradient_boosting "2022-01-15 18:00"
python src/bicimadness/modelos_entrenados/consultar.py lstm "2022-01-15 18:00"
```

Cada orden muestra 60 predicciones con tres decimales y las salidas reales de esa hora. Además, guarda un informe Markdown en `results/consultas/<algoritmo>/<modo>_v<ventana>_s<semanas>/`. El informe contiene la configuración, la fecha consultada, las predicciones y los errores por estación, junto con el MAE y el RMSE de esa hora. Cada consulta crea un archivo nuevo y muestra su ruta al terminar. Con la configuración original se utilizan las 24 horas reales anteriores y la meteorología observada de la hora objetivo. Es una consulta histórica, sin conexión a BiciMAD en directo.

Los tres modelos se entrenaron con 52 semanas anteriores al primer bloque de prueba: desde el 8 de enero de 2021 a las 01:00 hasta el 7 de enero de 2022 a las 01:00 (fin excluido). Las primeras 51 semanas ajustan el modelo y la última sirve para validación. RNA y Gradient Boosting usan el modo global; LSTM usa el multivariante. Sus archivos `.joblib` y sus configuraciones `.json` están en la misma carpeta.

Para regenerar los tres modelos guardados desde los CSV procesados incluidos:

```bash
python src/bicimadness/modelos_entrenados/entrenar.py
```

También se puede entrenar un algoritmo concreto y elegir el modo, las horas anteriores y las semanas de entrenamiento:

```bash
python src/bicimadness/modelos_entrenados/entrenar.py rna --modo estacion --ventana 48 --semanas 26
python src/bicimadness/modelos_entrenados/entrenar.py gradient_boosting --modo global --ventana 72 --semanas 13
python src/bicimadness/modelos_entrenados/entrenar.py lstm --modo multivariante --ventana 48 --semanas 26
```

Omitir el algoritmo entrena los tres con las opciones indicadas; si se omite `--modo`, RNA y Gradient Boosting usan `global` y LSTM usa `multivariante`. Los modos `global` y `estacion` sirven para los tres algoritmos; `multivariante` solo para LSTM. `--ventana` admite de 1 a 168 horas y `--semanas` de 2 a 52 semanas, incluida la semana final de validación. Se pueden repetir estos comandos con distintas combinaciones: cada una se guarda en `src/bicimadness/modelos_entrenados/<algoritmo>/<modo>_v<ventana>_s<semanas>/` con `modelo.joblib` y `config.json`. La combinación original (24 horas, 52 semanas y modo predeterminado) conserva los archivos `<algoritmo>.joblib` y `<algoritmo>.json` y se sobrescribe si se vuelve a entrenar.

Para consultar una configuración nueva, usar las mismas opciones:

```bash
python src/bicimadness/modelos_entrenados/consultar.py rna "2022-01-15 18:00" --modo estacion --ventana 48 --semanas 26
```

La consulta requiere que la combinación ya esté entrenada. Los archivos `.joblib` deben cargarse con las dependencias indicadas y solo desde esta entrega de confianza.

## Entrenar y evaluar cada algoritmo

Los datos procesados incluidos permiten entrenar directamente, sin ejecutar el preprocesamiento. Indicar siempre `sel60_filtrada`:

```bash
python src/bicimadness/rna/entrenar.py sel60_filtrada --modo global --ventana 24 --semanas 52 --jobs 1
python src/bicimadness/gradient_boosting/entrenar.py sel60_filtrada --modo global --ventana 24 --semanas 52 --jobs 1
python src/bicimadness/lstm/entrenar.py sel60_filtrada --modo multivariante --ventana 24 --semanas 52 --jobs 1
```

El argumento de datos y las opciones `--modo`, `--ventana`, `--semanas`, `--jobs`, `--variables` y `--meteo` son las entradas de los scripts de entrenamiento. Por defecto se usan todas las variables y la meteorología observada de la hora objetivo. `--variables` acepta `todas`, `calendario` (hora, día, mes y festivo), `meteorologia` (temperatura y precipitación), `ninguna` o una lista separada por comas. `--meteo anterior` desplaza la meteorología a la hora previa, conocida al predecir; no tiene efecto cuando se excluyen las variables meteorológicas. Semilla 0 y validación cronológica de una semana quedan fijadas en el código. RNA y Gradient Boosting admiten `global` o `estacion`; LSTM admite además `multivariante`.

Cada orden entrena un modelo nuevo para cada uno de los 29 bloques de prueba y crea informes en `results/<algoritmo>/.../`. Consultar `resumen.csv`, `error_por_hora.csv` y `errores_por_grupo.csv`. Los MAE históricos de referencia con 52 semanas y 24 horas son aproximadamente 0,9824 (RNA), 0,9896 (Gradient Boosting) y 0,9014 (LSTM); pueden variar con versiones y hardware. Son promedios por estación y bloque con predicciones continuas. Los tres modelos guardados de la sección anterior corresponden solo al primer año de entrenamiento, no a los 29 bloques.

Para repetir el estudio de longitudes, probar `--semanas` 4, 13, 26 y 52 con `--ventana 24`. Después fijar `--semanas 52` y probar `--ventana` 24, 48, 72, 96, 120, 144 y 168. Las ejecuciones completas pueden tardar bastante. La meteorología observada en la hora objetivo equivale a disponer de un pronóstico perfecto; los resultados con pronósticos reales podrían ser diferentes.

## Ablación de calendario y meteorología

Con la misma selección filtrada, ventana y bloques de test, se pueden evaluar las cuatro combinaciones de variables exógenas con la RNA global:

```bash
python src/bicimadness/rna/entrenar.py sel60_filtrada --modo global --ventana 24 --semanas 52 --jobs 4 --variables todas
python src/bicimadness/rna/entrenar.py sel60_filtrada --modo global --ventana 24 --semanas 52 --jobs 4 --variables calendario
python src/bicimadness/rna/entrenar.py sel60_filtrada --modo global --ventana 24 --semanas 52 --jobs 4 --variables meteorologia
python src/bicimadness/rna/entrenar.py sel60_filtrada --modo global --ventana 24 --semanas 52 --jobs 4 --variables ninguna
```

`calendario` incluye hora, día de semana, mes y festivo; `meteorologia` incluye temperatura y precipitación observadas de la hora objetivo. El historial de salidas permanece en las cuatro configuraciones. Para una comparación más cercana a una predicción futura, repetir `--variables todas --meteo anterior`. Los informes registran la configuración exacta y los 29 bloques. `docs/comparar_ttest.py` compara dos o más carpetas de ejecución mediante t-test pareado sobre el MAE medio de cada bloque temporal y corrige los p-valores con Holm; sus resultados son exploratorios porque los periodos de entrenamiento de bloques vecinos se solapan.

Los resultados de la ablación del 1 de diciembre están en `docs/analisis_ttest_y_ablacion_01dic.md`, con tabla y figura. Las cuatro ejecuciones se hicieron en el mismo entorno local (Python 3.12.2, scikit-learn 1.6.1, NumPy 1.26.4). La comparación principal de modelos del 26 de noviembre declara Python 3.12.10 y no registra la versión de scikit-learn; se informa por separado. La evidencia completa de ambas comparaciones está en `entrega/evidencia_ttest_ablacion_01dic.zip`.

## Obtener los viajes raw y reconstruir los datos (opcional)

| Año | Enlace de descarga | Carpeta de destino |
|---|---|---|
| 2021 | [Históricos BiciMAD 2021](https://datos.emtmadrid.es/dataset/historicos-de-bicimad-2017_2023/resource/dacfe7f3-63f8-47da-b45c-c9b9a19a920a) | `data/raw/bicimad_2021/` |
| 2022 | [Históricos BiciMAD 2022](https://datos.emtmadrid.es/dataset/historicos-de-bicimad-2017_2023/resource/e8698669-6314-42ef-bf6e-ffd5bdd6cd53) | `data/raw/bicimad_2022/` |
| 2023 | [Históricos BiciMAD 2023](https://datos.emtmadrid.es/dataset/historicos-de-bicimad-2017_2023/resource/9dcda7f1-3c0d-4eea-a59f-9cdb8062a586) | `data/raw/bicimad_2023/` |

Crear esas tres carpetas si no existen. Descargar los meses desde enero de 2021 hasta febrero de 2023 y colocar cada archivo en la carpeta de su año. Para 2021, enero a mayo son `202101_movements.zip` hasta `202105_movements-json.zip`; de junio a diciembre son `trips_21_MM_Mes-csv.zip`. Para 2022 son los doce `trips_22_MM_Mes-csv.zip`; para 2023 solo enero y febrero, `trips_23_01_January-csv.zip` y `trips_23_02_February-csv.zip`. El script también acepta los CSV extraídos. Si están el CSV y el ZIP del mismo mes, usa solo el CSV. Los ZIP se leen directamente sin extraerlos a disco.

Con los 26 meses colocados, ejecutar en este orden:

```bash
python src/bicimadness/preprocesamiento/preprocess.py
python src/bicimadness/preprocesamiento/select_stations_filtered.py --jobs 1
```

`preprocess.py` crea `data/cache/estaciones_todas.csv`, `data/cache/salidas_todas.csv.gz` y `data/raw/meteo_horario.csv`. El calendario laboral y los archivos originales de meteorología ya vienen en la entrega. `select_stations_filtered.py` crea `data/processed/estaciones_seleccionadas_filtradas.csv` y `data/processed/salidas_por_hora_sel60_filtrada.csv`. Si falta la primera ronda de selección, la calcula automáticamente con una RNA por estación para unas 200 estaciones y 15 bloques; puede tardar bastante. Usa `--repetir` para recalcularla posteriormente. Después se pueden ejecutar los comandos de entrenamiento y consulta de las secciones anteriores.

La reconstrucción se comprobó con los raw originales: produjo las mismas 60 estaciones, los mismos grupos y el mismo CSV horario. No se incluyen las cachés ni los resultados de ejecuciones anteriores.

## Fuentes

Viajes: portal de datos abiertos del Ayuntamiento de Madrid. Consultar las condiciones de reutilización de cada descarga antes de compartirla. Meteorología: Meteostat/AEMET, estación Madrid-Retiro 08222, con la atribución y condiciones CC BY-NC 4.0 indicadas en `preprocess.py`.

## Uso de inteligencia artificial

Hemos utilizado herramientas de IA como apoyo para organizar el proyecto, redactar y revisar la documentación, simplificar partes del código y detectar posibles errores. El grupo ha decidido qué cambios incorporar y es responsable del funcionamiento y los resultados presentados.
