# Entrega funcional · 27 de noviembre de 2026

Las instrucciones vigentes están en [README.md](README.md).

El preprocesamiento se ejecuta en dos pasos:
```bash
python src/bicimadness/preprocesamiento/preprocess.py
python src/bicimadness/preprocesamiento/select_stations_filtered.py --jobs 1
```
La selección calcula automáticamente la primera ronda si no existe. No requiere scripts antiguos ni resultados copiados manualmente. La demostración utiliza sel60_filtrada, con los mismos criterios de selección y modelo del vídeo.
