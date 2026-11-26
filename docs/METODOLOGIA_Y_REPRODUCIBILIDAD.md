# Metodología experimental y reproducibilidad

## Caso y objetivo

Clasificar **aprobación (G3 ≥ 10)** frente a **reprobación (G3 < 10)**, comparando selección de características y modelo completo. Portugués es el caso principal; Matemáticas, la réplica contextual. Los dos archivos se evalúan por separado, sin fusionarlos.

## Variables

Cada CSV tiene 33 columnas. La variable objetivo es `G3`. El escenario A excluye `G1`, `G2` y `G3` del conjunto de entrada, por lo que quedan **30 características originales**. Las categóricas se seleccionan por variable original completa antes de codificarse.

## División y control de fuga

- Partición estratificada 80 % desarrollo / 20 % prueba; semilla 2026.
- Validación interna `StratifiedKFold(n_splits=3, shuffle=True, random_state=2026)` sobre desarrollo.
- Imputación numérica por mediana y categórica por moda y codificación *one-hot* ajustadas dentro de las particiones de entrenamiento.
- La prueba fija no interviene en la elección de los subconjuntos.

## Métodos

Se utilizó Random Forest (50 árboles, `min_samples_leaf=2`, ponderación balanceada por clase, semilla 2026) con todas las variables, SelectKBest (información mutua), RFE, algoritmo genético binario y búsqueda aleatoria como control. En SelectKBest y RFE se consideró `k ∈ {5, 10, 15, 20, 25}` dentro de los datos de desarrollo.

El algoritmo genético empleó 12 individuos, 10 generaciones, torneo de tamaño tres, cruce uniforme con probabilidad 0.8, mutación independiente por gen con probabilidad 1/30, dos élites y ocho semillas (2026–2033). Se compararon dos valores de λ: 0 y 0.05. La búsqueda aleatoria igualó el número de subconjuntos únicos evaluados por cada corrida genética.

La función de aptitud fue:

`aptitud(X) = F1-macro promedio de validación cruzada(X) - λ × (número de características elegidas / 30)`

No se evaluaron subconjuntos vacíos.

## Métricas y límites

Se registraron F1-macro, sensibilidad y precisión de reprobación, exactitud balanceada, número de características originales, reducción porcentual, tiempo de búsqueda, número de máscaras únicas y matrices de confusión. La estabilidad se midió con Jaccard medio entre pares de subconjuntos.

**Las ocho semillas no equivalen a ocho muestras independientes de estudiantes**. Los resultados dependen de una única partición externa por asignatura y no justifican pruebas de superioridad estadística ni inferencias causales.

## Verificación de integridad

Cada archivo `resultados_*/configuracion.json` incluye `sha256`, versión de Python, versión de scikit-learn, parámetros, partición y tamaños de muestra. Comprobar hashes si se reemplazan los CSV:

```powershell
Get-FileHash datos/student-por.csv -Algorithm SHA256
Get-FileHash datos/student-mat.csv -Algorithm SHA256
```

Los resultados son deterministas bajo las versiones, semillas y datos documentados; las **duraciones** dependen del procesador, del sistema operativo y de la carga del equipo.

## Reproducción sin sobrescribir resultados publicados

```powershell
python -u experimento_jmshh.py --dataset datos/student-por.csv --modo completo --salida reproduccion_portugues
python -u experimento_jmshh.py --dataset datos/student-mat.csv --modo completo --salida reproduccion_matematicas
```

Las carpetas de salida publicadas en el repositorio deben mantenerse sin cambios; los resultados nuevos van en rutas diferentes.
