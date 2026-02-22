import cv2
import numpy as np


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Preprocesa la imagen para mejorar los resultados del OCR.
    
    Args:
        image_path: Ruta a la imagen a preprocesar
        
    Returns:
        Imagen preprocesada como array de numpy
    """
    # Leer la imagen
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {image_path}")
    
    # Convertir a escala de grises
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Aplicar filtro para reducir ruido
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    
    # Convertir a BGR para mejor compatibilidad con EasyOCR
    processed_img = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
    
    return processed_img
