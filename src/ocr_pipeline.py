import easyocr
import cv2
import numpy as np
from typing import List

from utils import preprocess_image

class OCRPipeline:
    
    MIN_CONFIDENCE = 0.3

    def __init__(self, languages: List[str] = ['es', 'en'], gpu: bool = False):
        """
        Inicializa el pipeline de OCR.
        
        Args:
            languages: Lista de idiomas a reconocer. Por defecto ['es', 'en']
            gpu: Si True, utiliza GPU si está disponible. Por defecto False
        """
        self.languages = languages
        self.gpu = gpu
        self.reader = None
        self._initialize_reader()

    def _initialize_reader(self):
        """Inicializa el lector de EasyOCR."""
        try:
            self.reader = easyocr.Reader(self.languages, gpu=self.gpu)
        except Exception as e:
            raise RuntimeError(f"Error al inicializar EasyOCR: {str(e)}")

    def _load_image(self, image_path: str) -> np.ndarray:
        """
        Carga una imagen desde una ruta.
        
        Args:
            image_path: Ruta a la imagen
            
        Returns:
            Imagen como array numpy en formato BGR
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"No se pudo leer la imagen: {image_path}")
        if img.size == 0:
            raise ValueError(f"La imagen está vacía: {image_path}")
        return img

    def extract_text(self, image_path: str, preprocess: bool = False) -> str:
        """
        Extrae texto de una imagen.
        
        Args:
            image_path: Ruta a la imagen
            preprocess: Si True, aplica preprocesamiento a la imagen
            
        Returns:
            Texto extraído como cadena de caracteres
        """
        if self.reader is None:
            self._initialize_reader()
        
        try:
            if preprocess:
                processed_img = preprocess_image(image_path)
                results = self.reader.readtext(processed_img)
            else:
                img = self._load_image(image_path)
                results = self.reader.readtext(img)
            
            # Extraer texto y confianza
            extracted_text = []
            for (bbox, text, confidence) in results:
                if confidence > self.MIN_CONFIDENCE:
                    extracted_text.append(text)
            
            return "\n".join(extracted_text)
            
        except Exception as e:
            raise RuntimeError(f"Error al extraer texto de {image_path}: {str(e)}")
