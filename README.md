# Selección genética de características para predecir el rendimiento académico

Código y resultados reproducibles del estudio de caso sobre selección de características mediante algoritmos genéticos binarios para clasificar la aprobación académica.

**Autores:** E. Morales Hernández, K. I. Flores García y G. Islas Avila.  
**Afiliación:** Universidad Politécnica Metropolitana de Hidalgo, Maestría en Inteligencia Artificial, México.

> **Alcance:** experimento retrospectivo sobre educación secundaria portuguesa. Los resultados no demuestran causalidad ni validan un sistema de alerta temprana en instituciones mexicanas.

## Contenido

```text
.
├── experimento_jmshh.py          # Código fuente del experimento; incluye tqdm
├── requirements.txt              # Dependencias (incluida tqdm)
├── datos/
│   ├── student-por.csv           # Portugués (649 registros), UCI
│   ├── student-mat.csv           # Matemáticas (395 registros), UCI
│   └── student.txt               # Descripción original de columnas (UCI)
├── resultados_portugues_A/       # Resultados reales de Portugués
├── resultados_matematicas_A/     # Resultados reales de Matemáticas
├── docs/
│   ├── METODOLOGIA_Y_REPRODUCIBILIDAD.md
│   ├── DATOS_Y_LICENCIAS.md
│   └── ARCHIVOS_SELECCIONADOS.md
├── CITATION.cff                  # Cómo citar este repositorio
├── LICENSE                       # MIT solo para el código original
├── .gitignore
└── .gitattributes
```

Las carpetas `resultados_*` contienen `configuracion.json`, `metricas_prueba.csv`, `tabla_resumen.csv`, `mascaras.csv`, `estabilidad.csv`, `frecuencia_seleccion.csv`, `convergencia.csv`, `matrices_confusion.json` y las figuras `comparacion.png` y `convergencia.png`.

## Requisitos

- Python 3.11 recomendado. Las ejecuciones documentadas en los JSON utilizaron Python 3.11.15 y scikit-learn 1.8.0.
- Conexión a Internet **no** necesaria para reproducir las ejecuciones si se conservan los CSV incluidos.
- La GPU no es necesaria; el clasificador Random Forest se ejecuta en CPU.

## Instalación (Windows / PowerShell)

Desde la raíz del repositorio:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En Linux/macOS, utiliza `python3 -m venv .venv`, `source .venv/bin/activate` y los mismos comandos `python -m pip`.

## Ejecución

Primero ejecuta una prueba rápida en una **carpeta diferente** para no sobrescribir los resultados publicados:

```powershell
python -u experimento_jmshh.py --dataset datos/student-por.csv --modo rapido --escenario A --salida prueba_local_portugues
```

Reproducción completa de los experimentos del artículo:

```powershell
python -u experimento_jmshh.py --dataset datos/student-por.csv --modo completo --escenario A --salida reproduccion_portugues
python -u experimento_jmshh.py --dataset datos/student-mat.csv --modo completo --escenario A --salida reproduccion_matematicas
```

El código muestra barras de progreso con `tqdm`. Las carpetas `reproduccion_*` están excluidas de Git por defecto para evitar subir accidentalmente nuevas ejecuciones. La variación en tiempos entre equipos es esperable.

**Importante:** los parámetros completos realmente utilizados fueron **8 semillas (2026–2033), 12 individuos, 10 generaciones, 50 árboles y λ ∈ {0, 0.05}**, no la configuración más amplia propuesta antes del experimento. Se utiliza partición 80/20 con semilla 2026 y validación interna de tres particiones. Ver [metodología](docs/METODOLOGIA_Y_REPRODUCIBILIDAD.md).

## Resumen descriptivo publicado

Valores de F1-macro obtenidos con el conjunto de prueba fijo, redondeados a tres decimales:

| Método | Portugués | Matemáticas |
|---|---:|---:|
| Todas las variables | 0.662 | 0.540 |
| SelectKBest | 0.629 | 0.540 |
| RFE | 0.732 | 0.598 |
| AG, λ = 0 | 0.672 | 0.623 |
| AG, λ = 0.05 | 0.653 | 0.619 |
| Búsqueda aleatoria, λ = 0 | 0.664 | 0.560 |
| Búsqueda aleatoria, λ = 0.05 | 0.664 | 0.580 |

Las filas de AG y búsqueda aleatoria son promedios de ocho semillas; las otras son de una única evaluación sobre la partición fija. **No** deben interpretarse como pruebas de superioridad estadística. Los valores completos están en los CSV de cada asignatura.

## Origen y atribución de los datos

Los datos provienen de **Student Performance**, UCI Machine Learning Repository, de Paulo Cortez. DOI: [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T). Los archivos UCI se publican con licencia **CC BY 4.0**, distinta de la licencia MIT que se aplica al código original de este proyecto. Información y referencias: [docs/DATOS_Y_LICENCIAS.md](docs/DATOS_Y_LICENCIAS.md).

## Citación y publicación

El repositorio incluye `CITATION.cff` con los tres autores. No se asigna DOI ni URL al artículo hasta que exista una publicación verificable. Cuando el repositorio sea público, se puede fijar un *release* con la versión utilizada para el manuscrito y, opcionalmente, archivarlo en Zenodo para obtener un DOI permanente.

## Licencias y responsabilidades

El código original está disponible bajo la [licencia MIT](LICENSE), sujeta a aprobación de las personas autoras. Los **datos de UCI** conservan su propia licencia CC BY 4.0 y requieren atribución. Las salidas y figuras deben citarse como resultados de este estudio. No se incluyen datos personales de participantes reclutados directamente por los autores.

## Estado

Paquete preparado para revisión de las personas autoras antes de publicarse. Comprobar que las métricas y el texto del manuscrito correspondan a estos mismos archivos y que las personas autoras aprueben las licencias antes de hacer público el repositorio.
