# Selección de archivos a partir de `experimento_jmshh.zip`

Este registro explica qué se conservó y por qué, para evitar subir archivos innecesarios o confundir resultados experimentales con archivos auxiliares.

| Archivo original | Decisión | Motivo |
|---|---|---|
| `experimento_jmshh.py` | **Publicar** | Código que genera resultados; incluye barras `tqdm`. Se conserva sin cambios. |
| `requirements.txt` | **Publicar, corregido** | Se añadió `tqdm>=4.66,<5`, importado por el script pero ausente del original. |
| `datos/student-por.csv` | **Publicar con crédito** | Datos originales del caso principal, UCI CC BY 4.0. |
| `datos/student-mat.csv` | **Publicar con crédito** | Datos originales del caso complementario, UCI CC BY 4.0. |
| `datos/student.txt` | **Publicar con crédito** | Diccionario/explicación original de variables. |
| `datos/student-merge.R` | **Excluir** | Script externo para fusionar archivos; **no** se fusionaron los datasets en el estudio. |
| `resultados_portugues_A/*.csv`, `*.json`, `*.png` | **Publicar** | Evidencia experimental del caso principal y gráficos. |
| `resultados_matematicas_A/*.csv`, `*.json`, `*.png` | **Publicar** | Evidencia experimental de la réplica. |
| `resultados_*/AVISO_SOBRE_RESULTADOS.txt` | **Excluir** | Recordatorio operativo redundante; la documentación nueva recoge la procedencia y los controles. |

## Documentos nuevos

`README.md`, `LICENSE`, `CITATION.cff`, `.gitignore`, `.gitattributes`, `docs/METODOLOGIA_Y_REPRODUCIBILIDAD.md`, `docs/DATOS_Y_LICENCIAS.md` y este inventario.

No se incluyó el artículo Word ni una carpeta `.git` porque no formaban parte del ZIP fuente y el repositorio remoto todavía no ha sido creado. La carpeta `.git` se crea localmente con `git init`.
