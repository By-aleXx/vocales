"""
Módulo de preprocesamiento de imágenes para reconocimiento de vocales
Autor: Sistema de PLN y Visión Artificial
Descripción: Carga, valida y preprocesa imágenes de vocales para entrenamiento
"""

import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from typing import Tuple, List
import seaborn as sns

# Configuración global
IMG_SIZE = 64  # Tamaño estándar para todas las imágenes
VOWELS = ['A', 'E', 'I', 'O', 'U']
# Rutas de datasets disponibles
DATASET_ORIGINAL = r'dataset\vocales originales'
DATASET_SINTETICO = r'dataset\sintetico'
DATASET_AUMENTADO = r'dataset\aumentado'
# Por defecto usar el dataset aumentado (nuevo)
DATASET_PATHS = [DATASET_AUMENTADO]


def load_dataset(dataset_paths = None, img_size: int = IMG_SIZE) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Carga el dataset de imágenes de vocales desde uno o varios directorios.
    Las imágenes se redimensionan y normalizan durante la carga.
    
    Args:
        dataset_paths: Ruta(s) al directorio que contiene las carpetas de vocales.
                      Puede ser un string (una ruta) o lista de strings (múltiples rutas).
                      Si es None, usa DATASET_PATHS (ambos datasets por defecto).
        img_size: Tamaño objetivo para redimensionar (img_size x img_size)
        
    Returns:
        X: Array de imágenes cargadas y preprocesadas (n_samples, img_size, img_size)
        y: Array de etiquetas numéricas (0-4 para A-U)
        class_names: Lista de nombres de clases
    """
    # Manejar rutas por defecto
    if dataset_paths is None:
        dataset_paths = DATASET_PATHS
    
    # Convertir string a lista si es necesario
    if isinstance(dataset_paths, str):
        dataset_paths = [dataset_paths]
    
    images = []
    labels = []
    class_names = ['A', 'E', 'I', 'O', 'U']
    
    # Mapeo de nombres de carpetas a índices
    folder_mapping = {
        'VOCAL A': 0,
        'VOCAL E': 1,
        'VOCAL I': 2,
        'VOCAL O': 3,
        'VOCAL U': 4
    }
    
    print("=" * 60)
    print("CARGANDO DATASET DE VOCALES")
    print("=" * 60)
    print(f"Tamaño objetivo: {img_size}x{img_size} píxeles")
    print(f"Fuentes de datos: {len(dataset_paths)}")
    for path in dataset_paths:
        print(f"  - {path}")
    print("-" * 60)
    
    # Contadores por clase
    class_counts = {v: 0 for v in VOWELS}
    
    for dataset_path in dataset_paths:
        print(f"\n📂 Cargando desde: {dataset_path}")
        
        for folder_name, label_idx in folder_mapping.items():
            folder_path = os.path.join(dataset_path, folder_name)
            
            if not os.path.exists(folder_path):
                continue
            
            file_count = 0
            
            for filename in os.listdir(folder_path):
                file_path = os.path.join(folder_path, filename)
                
                # Validar que sea un archivo de imagen
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    try:
                        # Cargar imagen usando PIL para mayor compatibilidad
                        img = Image.open(file_path)
                        # Convertir a array numpy
                        img_array = np.array(img)
                        
                        # Convertir a escala de grises si es necesario
                        if len(img_array.shape) == 3:
                            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                        else:
                            gray = img_array
                        
                        # Redimensionar a tamaño estándar
                        resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
                        
                        # Normalizar valores de píxeles al rango [0, 1]
                        normalized = resized.astype('float32') / 255.0
                        
                        images.append(normalized)
                        labels.append(label_idx)
                        file_count += 1
                        class_counts[class_names[label_idx]] += 1
                        
                    except Exception as e:
                        print(f"⚠️  Error al cargar {filename}: {str(e)}")
            
            if file_count > 0:
                print(f"   ✓ {class_names[label_idx]}: {file_count} imágenes")
    
    print("\n" + "=" * 60)
    print("RESUMEN DEL DATASET COMBINADO")
    print("=" * 60)
    for vowel in VOWELS:
        bar = '█' * (class_counts[vowel] // 10)
        print(f"  {vowel}: {class_counts[vowel]:4d} imágenes {bar}")
    print("-" * 60)
    print(f"TOTAL: {len(images)} imágenes cargadas y preprocesadas")
    print(f"Forma del array: ({len(images)}, {img_size}, {img_size})")
    print("=" * 60)
    
    return np.array(images), np.array(labels), class_names


def smart_crop(image: np.ndarray) -> np.ndarray:
    """
    Recorta y centra el contenido de la imagen (la vocal) eliminando el espacio vacío.
    
    Args:
        image: Imagen en escala de grises o binaria
        
    Returns:
        Imagen recortada, centrada y redimensionada a IMG_SIZE x IMG_SIZE
    """
    # Asegurar que sea binaria para encontrar contornos
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    # Aplicar umbral para encontrar contenido (si no está ya binarizada)
    if np.max(gray) <= 1.0:  # Si está normalizada [0,1]
        _, thresh = cv2.threshold(gray, 0.1, 1.0, cv2.THRESH_BINARY)
        thresh = (thresh * 255).astype(np.uint8)
    else:
        # Binarización invertida (asumiendo fondo claro, letra oscura) o normal
        # Usamos Otsu para seguridad
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Verificar si necesitamos invertir (si hay más blanco que negro, es fondo blanco)
        if np.sum(thresh == 255) > np.sum(thresh == 0):
            thresh = cv2.bitwise_not(thresh)

    # Encontrar contornos
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    
    # Encontrar el bounding box más grande
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    
    # Agregar margen (padding)
    padding = 20
    
    # Crear imagen cuadrada centrada
    # Lado más largo + padding
    side = max(w, h) + padding
    
    # Coordenadas ajustadas para centrar
    center_x = x + w // 2
    center_y = y + h // 2
    
    start_x = max(0, center_x - side // 2)
    start_y = max(0, center_y - side // 2)
    end_x = start_x + side
    end_y = start_y + side
    
    # Si se sale de los bordes, ajustar
    # Crear lienzo negro cuadrado
    square_img = np.zeros((side, side), dtype=np.uint8)
    
    # Coordenadas de recorte en la imagen original
    orig_h, orig_w = transform_image = image.shape if len(image.shape) == 2 else image.shape[:2]
    
    crop_start_y = max(0, start_y)
    crop_end_y = min(orig_h, end_y)
    crop_start_x = max(0, start_x)
    crop_end_x = min(orig_w, end_x)
    
    # Coordenadas de pegado en el lienzo cuadrado
    paste_start_y = max(0, -start_y)
    paste_end_y = paste_start_y + (crop_end_y - crop_start_y)
    paste_start_x = max(0, -start_x)
    paste_end_x = paste_start_x + (crop_end_x - crop_start_x)
    
    try:
        if len(image.shape) == 3:
             # Si es color
             square_img = np.zeros((side, side, 3), dtype=np.uint8)
        
        crop = image[crop_start_y:crop_end_y, crop_start_x:crop_end_x]
        square_img[paste_start_y:paste_end_y, paste_start_x:paste_end_x] = crop
        
    except Exception as e:
        # Fallback si algo falla en el cálculo de coordenadas
        return cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        
    # Redimensionar al tamaño final
    final_img = cv2.resize(square_img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    
    return final_img


def preprocess_images(images: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    """
    Preprocesa las imágenes: redimensiona, convierte a escala de grises y normaliza.
    
    Args:
        images: Array de imágenes a preprocesar
        img_size: Tamaño objetivo (img_size x img_size)
        
    Returns:
        Array de imágenes preprocesadas y normalizadas
    """
    processed_images = []
    
    print("\nPREPROCESANDO IMÁGENES...")
    print(f"Dimensión objetivo: {img_size}x{img_size} píxeles en escala de grises")
    
    for idx, img in enumerate(images):
        try:
            # Convertir a escala de grises si es necesario
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            else:
                gray = img
            
            # --- NUEVO: Smart Crop (Centrado automático) ---
            # Binarizar primero para detectar bien el contorno
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            thresh = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
            
            cropped = smart_crop(thresh)
            
            # Normalizar valores de píxeles al rango [0, 1]
            normalized = cropped.astype('float32') / 255.0
            
            processed_images.append(normalized)
            
        except Exception as e:
            # En caso de error, fallback al resize simple
            resized = cv2.resize(gray, (img_size, img_size))
            normalized = resized.astype('float32') / 255.0
            processed_images.append(normalized)
        
        # Mostrar progreso cada 50 imágenes
        if (idx + 1) % 50 == 0:
            print(f"  Procesadas: {idx + 1}/{len(images)}")
    
    processed_array = np.array(processed_images)
    print(f"✓ Preprocesamiento completado: {processed_array.shape}")
    
    return processed_array


def split_dataset(X: np.ndarray, y: np.ndarray, 
                  train_size: float = 0.7,
                  val_size: float = 0.15,
                  test_size: float = 0.15,
                  random_state: int = 42) -> Tuple:
    """
    Divide el dataset en conjuntos de entrenamiento, validación y prueba.
    
    Args:
        X: Imágenes preprocesadas
        y: Etiquetas
        train_size: Proporción para entrenamiento (default: 70%)
        val_size: Proporción para validación (default: 15%)
        test_size: Proporción para prueba (default: 15%)
        random_state: Semilla para reproducibilidad
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    assert abs(train_size + val_size + test_size - 1.0) < 0.01, \
        "Las proporciones deben sumar 1.0"
    
    # Primera división: train vs (val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, 
        test_size=(1 - train_size),
        random_state=random_state,
        stratify=y  # Mantener distribución de clases
    )
    
    # Segunda división: val vs test
    val_ratio = val_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=(1 - val_ratio),
        random_state=random_state,
        stratify=y_temp
    )
    
    print("\n" + "=" * 60)
    print("DIVISIÓN DEL DATASET")
    print("=" * 60)
    print(f"Entrenamiento: {len(X_train)} imágenes ({train_size*100:.0f}%)")
    print(f"Validación:    {len(X_val)} imágenes ({val_size*100:.0f}%)")
    print(f"Prueba:        {len(X_test)} imágenes ({test_size*100:.0f}%)")
    print("=" * 60)
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def visualize_samples(X: np.ndarray, y: np.ndarray, class_names: List[str], 
                      samples_per_class: int = 5, save_path: str = None):
    """
    Visualiza muestras aleatorias de cada clase del dataset.
    
    Args:
        X: Imágenes preprocesadas
        y: Etiquetas
        class_names: Nombres de las clases
        samples_per_class: Número de muestras a mostrar por clase
        save_path: Ruta para guardar la visualización (opcional)
    """
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, samples_per_class, 
                             figsize=(samples_per_class * 2, n_classes * 2))
    
    fig.suptitle('Muestras del Dataset de Vocales', fontsize=16, fontweight='bold')
    
    for class_idx in range(n_classes):
        # Obtener índices de esta clase
        class_indices = np.where(y == class_idx)[0]
        # Seleccionar muestras aleatorias
        selected_indices = np.random.choice(class_indices, 
                                           size=min(samples_per_class, len(class_indices)),
                                           replace=False)
        
        for sample_idx in range(samples_per_class):
            ax = axes[class_idx, sample_idx] if n_classes > 1 else axes[sample_idx]
            
            if sample_idx < len(selected_indices):
                img_idx = selected_indices[sample_idx]
                ax.imshow(X[img_idx], cmap='gray')
                ax.axis('off')
                
                if sample_idx == 0:
                    ax.set_title(f'Vocal {class_names[class_idx]}', 
                               fontweight='bold', fontsize=12)
            else:
                ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualización guardada en: {save_path}")
    
    plt.show()


def get_class_distribution(y: np.ndarray, class_names: List[str]):
    """
    Muestra la distribución de clases en el dataset.
    
    Args:
        y: Etiquetas
        class_names: Nombres de las clases
    """
    unique, counts = np.unique(y, return_counts=True)
    
    print("\n" + "=" * 60)
    print("DISTRIBUCIÓN DE CLASES")
    print("=" * 60)
    
    for idx, count in zip(unique, counts):
        percentage = (count / len(y)) * 100
        bar = '█' * int(percentage / 2)
        print(f"{class_names[idx]}: {count:3d} ({percentage:5.2f}%) {bar}")
    
    print("=" * 60)
    
    # Visualización gráfica
    plt.figure(figsize=(10, 6))
    sns.barplot(x=class_names, y=counts, palette='viridis')
    plt.title('Distribución de Vocales en el Dataset', fontsize=14, fontweight='bold')
    plt.xlabel('Vocal', fontsize=12)
    plt.ylabel('Número de Imágenes', fontsize=12)
    plt.ylim(0, max(counts) * 1.1)
    
    # Añadir valores sobre las barras
    for i, count in enumerate(counts):
        plt.text(i, count + 1, str(count), ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/class_distribution.png', dpi=150, bbox_inches='tight')
    print("✓ Gráfica guardada en: results/class_distribution.png")
    plt.show()


if __name__ == "__main__":
    """
    Ejemplo de uso del módulo de preprocesamiento
    """
    # Cargar dataset
    X_raw, y, class_names = load_dataset()
    
    # Mostrar distribución
    get_class_distribution(y, class_names)
    
    # Preprocesar imágenes
    X_processed = preprocess_images(X_raw)
    
    # Dividir dataset
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X_processed, y)
    
    # Visualizar muestras
    visualize_samples(X_train, y_train, class_names, samples_per_class=5)
    
    print("\n✓ Preprocesamiento completado exitosamente!")
    print(f"Datos listos para entrenamiento: X_train.shape = {X_train.shape}")
