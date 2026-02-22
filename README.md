# Sistema OCR en Python

Sistema de Reconocimiento Óptico de Caracteres (OCR) desarrollado para extraer texto de imágenes usando **EasyOCR** y preprocesamiento con ****.

## Instalación

1. Clonar el repositorio:
```bash
git clone <url-del-repositorio>
cd proyecto_ocr
```

2. Crear entorno virtual (recomendado):
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

**Nota**: La primera ejecución descargará automáticamente los modelos de EasyOCR (puede tardar varios minutos).

## Estructura del Proyecto

```
proyecto_ocr/
├── src/
│   ├── ocr_pipeline.py    # Clase principal para procesamiento OCR
│   ├── utils.py            # Funciones de preprocesamiento de imágenes
│   └── inferencia.py       # Script de línea de comandos
├── README.md
└── requirements.txt
```

## Uso

### Procesar una imagen individual

```bash
python src/inferencia.py --imagen data/pagina1.jpg
```

### Guardar resultado en archivo

```bash
python src/inferencia.py --imagen data/pagina1.jpg --salida resultado.txt
```

### Procesar carpeta completa

```bash
python src/inferencia.py --carpeta data/imagenes --salida_dir resultados/
```

### Opciones disponibles

| Argumento | Descripción | Requerido |
|-----------|-------------|-----------|
| `--imagen` | Ruta a una imagen individual | Sí* |
| `--carpeta` | Ruta a una carpeta con imágenes | Sí* |
| `--salida` | Archivo de salida (.txt) | No |
| `--salida_dir` | Directorio para guardar resultados | No |
| `--idiomas` | Idiomas para OCR (por defecto: es en) | No |
| `--gpu` | Usar GPU si está disponible | No |
| `--preprocesar` | Aplicar preprocesamiento a la imagen | No |

\* Se debe especificar `--imagen` o `--carpeta`, pero no ambos.

### Ejemplos

```bash
# Procesar con preprocesamiento para mejorar el reconocimiento (puede resultar mas lento)
python src/inferencia.py --imagen data/pagina1.jpg --preprocesar

# Especificar idiomas
python src/inferencia.py --imagen data/pagina1.jpg --idiomas es en fr

# Usar GPU (requiere tener CUDA instalado)
python src/inferencia.py --imagen data/pagina1.jpg --gpu
```

## Ejemplo de Salida

```
Inicializando pipeline de OCR...
Idiomas: es, en

Procesando imagen: data/pagina1.jpg

================================================================================
Texto extraído:
================================================================================
Capítulo 1: Introducción

El reconocimiento óptico de caracteres es una tecnología
que permite convertir imágenes de texto en texto editable.
...
================================================================================

Procesamiento completado.
```

## Uso Programático

```python
from src.ocr_pipeline import OCRPipeline

# Inicializar pipeline
pipeline = OCRPipeline(languages=['es', 'en'])

# Extraer texto
texto = pipeline.extract_text('imagen.jpg', preprocess=False)
print(texto)
```
