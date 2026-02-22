import argparse
import sys
from pathlib import Path
from typing import List, Optional

from ocr_pipeline import OCRPipeline


def process_single_image(image_path: str, pipeline: OCRPipeline, 
                         output_file: Optional[str] = None,
                         preprocess: bool = False) -> str:
    """
    Procesa una sola imagen y extrae su texto.
    
    Args:
        image_path: Ruta a la imagen
        pipeline: Instancia de OCRPipeline
        output_file: Ruta del archivo de salida (opcional)
        
    Returns:
        Texto extraído
    """
    try:
        print(f"Procesando imagen: {image_path}")
        text = pipeline.extract_text(image_path, preprocess)
        
        if output_file:
            save_text_to_file(text, output_file)
            print(f"Texto guardado en: {output_file}")
        else:
            print("\n" + "="*80)
            print("Texto extraído:")
            print("="*80)
            print(text)
            print("="*80 + "\n")

        return text
        
    except Exception as e:
        print(f"Error al procesar {image_path}: {str(e)}", file=sys.stderr)
        return ""


def process_folder(folder_path: str, pipeline: OCRPipeline, 
                   output_dir: Optional[str] = None,
                   preprocess: bool = False) -> List[str]:
    """
    Procesa todas las imágenes en una carpeta.
    
    Args:
        folder_path: Ruta a la carpeta con imágenes
        pipeline: Instancia de OCRPipeline
        output_dir: Directorio donde guardar los archivos de salida (opcional)
        
    Returns:
        Lista de textos extraídos
    """
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise ValueError(f"La carpeta no existe: {folder_path}")
    
    # Buscar todas las imágenes
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    image_files = [f for f in folder.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No se encontraron imágenes en: {folder_path}")
        return []
    
    print(f"Se encontraron {len(image_files)} imagen(es) para procesar.\n")
    
    results = []
    for i, image_file in enumerate(image_files, 1):
        print(f"[{i}/{len(image_files)}] Procesando: {image_file.name}")
        
        # Determinar archivo de salida
        output_file = None
        if output_dir:
            output_dir_path = Path(output_dir)
            output_dir_path.mkdir(parents=True, exist_ok=True)
            output_file = output_dir_path / f"{image_file.stem}.txt"
        
        text = process_single_image(
            str(image_file), 
            pipeline, 
            str(output_file) if output_file else None,
            preprocess,
        )
        results.append(text)
        print()
    
    return results


def save_text_to_file(text: str, output_path: str):
    """
    Guarda el texto extraído en un archivo.
    
    Args:
        text: Texto a guardar
        output_path: Ruta del archivo de salida
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(text)


def main():
    """Función principal del script."""
    parser = argparse.ArgumentParser(
        description='Sistema OCR para extraer texto de imágenes de páginas de libros',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python src/inferencia.py --imagen data/pagina1.jpg
  python src/inferencia.py --imagen data/pagina1.jpg --salida resultado.txt
  python src/inferencia.py --carpeta data/imagenes --salida_dir resultados/
  python src/inferencia.py --imagen data/pagina1.jpg --idiomas es en
        """
    )
    
    # Argumentos principales
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--imagen',
        type=str,
        help='Ruta a una imagen individual para procesar'
    )
    input_group.add_argument(
        '--carpeta',
        type=str,
        help='Ruta a una carpeta con imágenes para procesar'
    )
    
    # Argumentos opcionales
    parser.add_argument(
        '--salida',
        type=str,
        default=None,
        help='Ruta del archivo de salida (.txt) para guardar el texto extraído'
    )
    
    parser.add_argument(
        '--salida_dir',
        type=str,
        default=None,
        help='Directorio donde guardar los archivos de salida (para procesamiento por carpeta)'
    )
    
    parser.add_argument(
        '--idiomas',
        type=str,
        nargs='+',
        default=['es', 'en'],
        help='Idiomas para el reconocimiento OCR (por defecto: es en)'
    )
    
    parser.add_argument(
        '--gpu',
        action='store_true',
        help='Usar GPU si está disponible (más rápido pero requiere CUDA)'
    )
    
    parser.add_argument(
        '--preprocesar',
        action='store_true',
        help='Preprocesar la imagen antes de extraer el texto'
    )
    
    args = parser.parse_args()
    
    # Validar que la imagen o carpeta existe
    if args.imagen:
        image_path = Path(args.imagen)
        if not image_path.exists():
            print(f"Error: La imagen no existe: {args.imagen}", file=sys.stderr)
            sys.exit(1)
        if not image_path.is_file():
            print(f"Error: La ruta no es un archivo: {args.imagen}", file=sys.stderr)
            sys.exit(1)
    
    if args.carpeta:
        folder_path = Path(args.carpeta)
        if not folder_path.exists():
            print(f"Error: La carpeta no existe: {args.carpeta}", file=sys.stderr)
            sys.exit(1)
        if not folder_path.is_dir():
            print(f"Error: La ruta no es una carpeta: {args.carpeta}", file=sys.stderr)
            sys.exit(1)
    
    # Inicializar pipeline de OCR
    print("Inicializando pipeline de OCR...")
    print(f"Idiomas: {', '.join(args.idiomas)}")
    if args.gpu:
        print("Modo GPU: Activado")

    if args.preprocesar:
        print("Preprocesamiento: Activado")

    print()
    
    try:
        pipeline = OCRPipeline(languages=args.idiomas, gpu=args.gpu)
    except Exception as e:
        print(f"Error al inicializar el pipeline de OCR: {str(e)}", file=sys.stderr)
        sys.exit(1)
    
    # Procesar imagen o carpeta
    try:
        if args.imagen:
            process_single_image(
                args.imagen,
                pipeline,
                args.salida,
                args.preprocesar,
            )
        elif args.carpeta:
            process_folder(
                args.carpeta,
                pipeline,
                args.salida_dir,
                args.preprocesar,
            )
    except Exception as e:
        print(f"Error durante el procesamiento: {str(e)}", file=sys.stderr)
        sys.exit(1)
    
    print("Procesamiento completado.")


if __name__ == '__main__':
    main()

