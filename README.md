# Detección de daños superficiales en concreto con YOLO26n

Proyecto académico del Grupo 3, desarrollado en el curso de Tópicos de Estructuras de la Universidad Peruana de Ciencias Aplicadas (UPC).

Se utiliza Python y YOLO26n para localizar y clasificar manifestaciones visibles de daño en imágenes de elementos de concreto.

## Objetivo

Implementar y evaluar un detector de cuatro clases de daño, documentando su entrenamiento, su desempeño en un conjunto de prueba y su aplicación cualitativa a fotografías propias.

## Clases de detección

- `crack`: grietas.
- `spalling`: desprendimiento del recubrimiento.
- `exposed_rebar`: acero de refuerzo expuesto.
- `concrete_crushing`: aplastamiento del concreto.

Estas clases corresponden a las etiquetas utilizadas en el dataset.

## Datos utilizados

El conjunto final contiene 747 imágenes:

| Partición | Imágenes |
|---|---:|
| Entrenamiento | 582 |
| Validación | 109 |
| Prueba | 56 |
| Total | 747 |

El conjunto de prueba contiene 71 objetos etiquetados.

Adicionalmente, se procesaron 35 fotografías propias como prueba exploratoria externa. Estas fotografías no cuentan con una evaluación cuantitativa basada en anotaciones de referencia.

El dataset completo no está incluido en este repositorio. La documentación de sus fuentes, licencias y procedimiento de obtención está pendiente de incorporación.

## Entrenamiento final

- Modelo: YOLO26n.
- Inicialización: pesos del entrenamiento previo V2.
- Épocas: 60.
- Tamaño de entrada: 512 píxeles.
- Tamaño de lote: 4.
- Optimizador: AdamW.
- Tasa de aprendizaje inicial: 0.0001.
- GPU: NVIDIA GeForce GTX 1650 Ti de 4 GB.
- Tiempo de entrenamiento registrado: aproximadamente 35 minutos.

El modelo seleccionado para la evaluación fue `best.pt`, no necesariamente el correspondiente a la última época.

## Resultados en el conjunto de prueba

Evaluación del modelo final sobre 56 imágenes y 71 objetos etiquetados:

| Métrica | Resultado |
|---|---:|
| Precisión | 0.734 |
| Recall | 0.533 |
| mAP@50 | 0.662 |
| mAP@50–95 | 0.377 |

### Desempeño por clase

| Clase | AP@50 | AP@50–95 |
|---|---:|---:|
| crack | 0.551 | 0.329 |
| spalling | 0.412 | 0.267 |
| exposed_rebar | 0.822 | 0.500 |
| concrete_crushing | 0.865 | 0.410 |

Los valores de mAP no representan un porcentaje de imágenes correctamente clasificadas.

## Evolución del entrenamiento

La siguiente figura presenta las pérdidas de entrenamiento y validación, así como las métricas de validación a lo largo de las épocas.

![Evolución del entrenamiento](resultados_entrenamiento/results.png)

## Evaluación final

La siguiente curva corresponde al conjunto de prueba, separado del entrenamiento y la validación.

![Curva precisión-recall del conjunto de prueba](resultados_test/BoxPR_curve.png)

## Fotografías propias

La carpeta `ejemplos_fotografias_propias` contiene ejemplos de las predicciones obtenidas en fotografías tomadas por los autores.

Los ejemplos permiten examinar visualmente el comportamiento del detector. No constituyen, por sí solos, una medición de exactitud ni una validación de seguridad estructural.

## Contenido del repositorio

| Archivo o carpeta | Contenido |
|---|---|
| `01_crear_dataset_v2.py` | Script de preparación del dataset V2 |
| `02_entrenar_y_comparar_v2.py` | Script de entrenamiento y comparación de versiones previas |
| `03_preparar_dataset_v3.py` | Script de preparación del dataset V3 |
| `requirements.txt` | Dependencias registradas del entorno de trabajo |
| `INSTRUCCIONES.txt` | Instrucciones del proyecto |
| `resultados_entrenamiento/` | Historial del entrenamiento y gráficas de validación |
| `resultados_test/` | Curvas y matrices de la evaluación final en test |
| `ejemplos_fotografias_propias/` | Ejemplos cualitativos de inferencia externa |

## Estado de reproducibilidad

Este repositorio documenta el desarrollo y los resultados del proyecto.

Los scripts V2 corresponden a etapas anteriores y no reproducen por sí solos el entrenamiento final V3 optimizado. Está pendiente incorporar las instrucciones completas de ejecución, la configuración portable del dataset y la disponibilidad de los pesos finales.

## Limitaciones

- Conjunto de prueba pequeño y distribución desigual entre clases.
- Posibles falsos positivos, omisiones y confusiones entre tipos de daño.
- Sensibilidad a iluminación, distancia, resolución y condiciones de captura.
- Las fotografías externas no tienen anotaciones de referencia para calcular métricas.
- El detector identifica patrones visuales; no determina la causa del daño, su severidad ni la capacidad resistente de una estructura.
- No sustituye una inspección ni una evaluación realizada por profesionales competentes.

## Autoría

Proyecto académico colaborativo — Grupo 3, UPC, 2026.

Los nombres y las contribuciones de los integrantes se incorporarán con su conformidad.

## Derechos y uso

Las imágenes, los datos y las herramientas de terceros conservan sus respectivas condiciones de uso.

La publicación de este repositorio no implica que todos sus componentes tengan una licencia abierta de reutilización.
