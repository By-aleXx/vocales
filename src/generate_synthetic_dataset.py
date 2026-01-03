"""
Generador de Dataset Sintético de Vocales Escritas
Autor: Sistema de PLN y Visión Artificial
Descripción: Genera imágenes sintéticas de vocales con variaciones de fuente,
             tamaño, rotación, ruido y otros efectos para aumentar el dataset.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import random
import cv2
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuración
VOWELS = ['A', 'E', 'I', 'O', 'U']
IMG_SIZE = 128  # Tamaño de imagen generada (se redimensionará después si es necesario)
OUTPUT_DIR = 'dataset/sintetico'
IMAGES_PER_VOWEL = 200  # Número de imágenes a generar por vocal

# Lista de fuentes del sistema Windows (se usarán las disponibles)
FONTS_TO_TRY = [
    'arial.ttf',
    'arialbd.ttf',  # Arial Bold
    'ariali.ttf',   # Arial Italic
    'times.ttf',
    'timesbd.ttf',  # Times Bold
    'georgia.ttf',
    'georgiab.ttf', # Georgia Bold
    'verdana.ttf',
    'verdanab.ttf', # Verdana Bold
    'tahoma.ttf',
    'tahomabd.ttf', # Tahoma Bold
    'comic.ttf',
    'comicbd.ttf',  # Comic Sans Bold
    'calibri.ttf',
    'calibrib.ttf', # Calibri Bold
    'consola.ttf',  # Consolas
    'cour.ttf',     # Courier
    'courbd.ttf',   # Courier Bold
    'trebuc.ttf',   # Trebuchet
    'trebucbd.ttf', # Trebuchet Bold
    'impact.ttf',
    'segoeui.ttf',
    'segoeuib.ttf', # Segoe UI Bold
    'cambria.ttf',
    'cambriab.ttf', # Cambria Bold
    'arial.ttf',
]


def get_available_fonts():
    """
    Detecta las fuentes disponibles en el sistema.
    
    Returns:
        Lista de rutas a fuentes disponibles
    """
    available = []
    
    # Directorios típicos de fuentes en Windows
    font_dirs = [
        'C:/Windows/Fonts/',
        os.path.expanduser('~/AppData/Local/Microsoft/Windows/Fonts/')
    ]
    
    for font_dir in font_dirs:
        for font_name in FONTS_TO_TRY:
            font_path = os.path.join(font_dir, font_name)
            if os.path.exists(font_path):
                available.append(font_path)
    
    # Si no se encontraron fuentes, usar la fuente por defecto de PIL
    if not available:
        print("⚠️  No se encontraron fuentes del sistema, usando fuente por defecto")
        available = [None]  # PIL usará la fuente por defecto
    
    # Eliminar duplicados
    available = list(set(available))
    print(f"✓ {len(available)} fuentes disponibles detectadas")
    
    return available


def create_vowel_image(vowel: str, font_path: str = None, 
                       font_size: int = 80, rotation: float = 0,
                       noise_level: float = 0, blur: float = 0,
                       thickness_variation: float = 0,
                       position_offset: tuple = (0, 0),
                       invert: bool = False) -> Image.Image:
    """
    Genera una imagen de una vocal con las transformaciones especificadas.
    
    Args:
        vowel: La vocal a dibujar ('A', 'E', 'I', 'O', 'U')
        font_path: Ruta a la fuente a usar
        font_size: Tamaño de la fuente
        rotation: Ángulo de rotación en grados
        noise_level: Nivel de ruido gaussiano (0-1)
        blur: Radio de desenfoque
        thickness_variation: Variación del grosor del trazo
        position_offset: Desplazamiento (x, y) del centro
        invert: Si True, invierte los colores (texto blanco sobre negro)
        
    Returns:
        Imagen PIL con la vocal
    """
    # Crear imagen base con fondo blanco
    img = Image.new('L', (IMG_SIZE, IMG_SIZE), color=255)
    draw = ImageDraw.Draw(img)
    
    # Cargar fuente
    try:
        if font_path:
            font = ImageFont.truetype(font_path, font_size)
        else:
            font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    
    # Calcular posición centrada con offset
    bbox = draw.textbbox((0, 0), vowel, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = (IMG_SIZE - text_width) // 2 + position_offset[0]
    y = (IMG_SIZE - text_height) // 2 + position_offset[1] - bbox[1]
    
    # Dibujar la vocal (negro sobre blanco)
    draw.text((x, y), vowel, fill=0, font=font)
    
    # Aplicar rotación si se especifica
    if rotation != 0:
        img = img.rotate(rotation, resample=Image.BICUBIC, fillcolor=255, expand=False)
    
    # Aplicar inversión de colores
    if invert:
        img = Image.fromarray(255 - np.array(img))
    
    # Aplicar desenfoque
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    
    # Aplicar variación de grosor (erosión/dilatación)
    if thickness_variation != 0:
        img_array = np.array(img)
        kernel = np.ones((2, 2), np.uint8)
        if thickness_variation > 0:
            # Dilatación (texto más grueso)
            img_array = cv2.dilate(255 - img_array, kernel, iterations=abs(int(thickness_variation)))
            img_array = 255 - img_array
        else:
            # Erosión (texto más delgado)
            img_array = cv2.erode(255 - img_array, kernel, iterations=abs(int(thickness_variation)))
            img_array = 255 - img_array
        img = Image.fromarray(img_array)
    
    # Aplicar ruido gaussiano
    if noise_level > 0:
        img_array = np.array(img).astype(float)
        noise = np.random.normal(0, noise_level * 50, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
    
    return img


def apply_random_augmentation(img: Image.Image) -> Image.Image:
    """
    Aplica augmentación aleatoria adicional a una imagen.
    
    Args:
        img: Imagen PIL de entrada
        
    Returns:
        Imagen aumentada
    """
    # Variación de contraste
    if random.random() > 0.5:
        factor = random.uniform(0.7, 1.3)
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(factor)
    
    # Variación de brillo
    if random.random() > 0.5:
        factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(factor)
    
    # Variación de nitidez
    if random.random() > 0.3:
        factor = random.uniform(0.5, 2.0)
        enhancer = ImageEnhance.Sharpness(img)
        img = enhancer.enhance(factor)
    
    return img


def generate_handwritten_style(vowel: str, font_path: str = None) -> Image.Image:
    """
    Genera una imagen con estilo más parecido a escritura a mano.
    
    Args:
        vowel: La vocal a generar
        font_path: Ruta a la fuente
        
    Returns:
        Imagen con estilo manuscrito
    """
    # Parámetros aleatorios para simular escritura a mano
    font_size = random.randint(50, 100)
    rotation = random.uniform(-25, 25)
    noise = random.uniform(0, 0.3)
    blur = random.uniform(0, 1.0)
    thickness = random.choice([-1, 0, 0, 1, 1, 2])
    offset_x = random.randint(-15, 15)
    offset_y = random.randint(-15, 15)
    invert = random.choice([True, False, False, False])  # 25% de probabilidad
    
    img = create_vowel_image(
        vowel=vowel,
        font_path=font_path,
        font_size=font_size,
        rotation=rotation,
        noise_level=noise,
        blur=blur,
        thickness_variation=thickness,
        position_offset=(offset_x, offset_y),
        invert=invert
    )
    
    # Aplicar augmentación adicional
    img = apply_random_augmentation(img)
    
    return img


def generate_dataset(output_dir: str = OUTPUT_DIR, 
                    images_per_vowel: int = IMAGES_PER_VOWEL,
                    target_size: int = 64):
    """
    Genera el dataset completo de vocales sintéticas.
    
    Args:
        output_dir: Directorio de salida
        images_per_vowel: Número de imágenes por vocal
        target_size: Tamaño final de las imágenes
    """
    print("\n" + "=" * 70)
    print("GENERADOR DE DATASET SINTÉTICO DE VOCALES")
    print("=" * 70)
    print(f"Imágenes por vocal: {images_per_vowel}")
    print(f"Total de imágenes: {len(VOWELS) * images_per_vowel}")
    print(f"Tamaño objetivo: {target_size}x{target_size} píxeles")
    print("=" * 70)
    
    # Obtener fuentes disponibles
    fonts = get_available_fonts()
    
    # Crear directorios de salida
    for vowel in VOWELS:
        folder_path = os.path.join(output_dir, f'VOCAL {vowel}')
        os.makedirs(folder_path, exist_ok=True)
    
    total_generated = 0
    
    for vowel in VOWELS:
        folder_path = os.path.join(output_dir, f'VOCAL {vowel}')
        print(f"\n🔤 Generando imágenes para vocal '{vowel}'...")
        
        for i in range(images_per_vowel):
            # Seleccionar fuente aleatoria
            font_path = random.choice(fonts)
            
            # Generar imagen con estilo manuscrito
            img = generate_handwritten_style(vowel, font_path)
            
            # Redimensionar al tamaño objetivo
            img = img.resize((target_size, target_size), Image.LANCZOS)
            
            # Guardar imagen
            filename = f'{vowel.lower()}_synthetic_{i+1:04d}.png'
            filepath = os.path.join(folder_path, filename)
            img.save(filepath)
            
            total_generated += 1
            
            # Mostrar progreso
            if (i + 1) % 50 == 0:
                print(f"   {i + 1}/{images_per_vowel} imágenes generadas")
        
        print(f"   ✓ {images_per_vowel} imágenes de '{vowel}' guardadas")
    
    print("\n" + "=" * 70)
    print("GENERACIÓN COMPLETADA")
    print("=" * 70)
    print(f"✓ Total de imágenes generadas: {total_generated}")
    print(f"✓ Ubicación: {os.path.abspath(output_dir)}")
    print("=" * 70)
    
    # Mostrar muestra de la distribución
    print("\n📊 Distribución del dataset sintético:")
    for vowel in VOWELS:
        folder_path = os.path.join(output_dir, f'VOCAL {vowel}')
        count = len([f for f in os.listdir(folder_path) if f.endswith('.png')])
        bar = '█' * (count // 10)
        print(f"   {vowel}: {count:4d} imágenes {bar}")
    
    return total_generated


def preview_samples(output_dir: str = OUTPUT_DIR, samples_per_vowel: int = 5):
    """
    Muestra una vista previa de las imágenes generadas.
    
    Args:
        output_dir: Directorio del dataset
        samples_per_vowel: Número de muestras a mostrar por vocal
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(len(VOWELS), samples_per_vowel, 
                             figsize=(samples_per_vowel * 2, len(VOWELS) * 2))
    
    fig.suptitle('Muestras del Dataset Sintético de Vocales', fontsize=16, fontweight='bold')
    
    for row, vowel in enumerate(VOWELS):
        folder_path = os.path.join(output_dir, f'VOCAL {vowel}')
        files = [f for f in os.listdir(folder_path) if f.endswith('.png')]
        samples = random.sample(files, min(samples_per_vowel, len(files)))
        
        for col, filename in enumerate(samples):
            filepath = os.path.join(folder_path, filename)
            img = Image.open(filepath)
            
            ax = axes[row, col] if len(VOWELS) > 1 else axes[col]
            ax.imshow(img, cmap='gray')
            ax.axis('off')
            
            if col == 0:
                ax.set_title(f'Vocal {vowel}', fontweight='bold')
    
    plt.tight_layout()
    
    # Guardar la vista previa
    preview_path = os.path.join(output_dir, 'preview_samples.png')
    plt.savefig(preview_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Vista previa guardada en: {preview_path}")
    
    plt.show()


if __name__ == "__main__":
    print("\n" + "✏️" * 35)
    print("SISTEMA DE GENERACIÓN DE DATASET SINTÉTICO")
    print("✏️" * 35)
    
    # Generar el dataset
    total = generate_dataset(
        output_dir=OUTPUT_DIR,
        images_per_vowel=IMAGES_PER_VOWEL,
        target_size=64
    )
    
    # Mostrar vista previa
    print("\n📷 Generando vista previa de muestras...")
    try:
        preview_samples(OUTPUT_DIR, samples_per_vowel=5)
    except Exception as e:
        print(f"⚠️  No se pudo generar vista previa: {e}")
    
    print("\n" + "✅" * 35)
    print("¡GENERACIÓN DE DATASET SINTÉTICO COMPLETADA!")
    print("✅" * 35)
    print(f"\n📌 Siguiente paso: Combinar con el dataset original para mejorar el entrenamiento")
    print("📌 Usa preprocessing.py con la ruta 'dataset/sintetico' para cargar estos datos")
    print("\n")
