"""
Script de Reentrenamiento con Correcciones
Autor: Sistema de PLN y Visión Artificial
Descripción: Reentrena el modelo SVM incluyendo las correcciones del usuario
"""

import os
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import cv2
import cv2
from PIL import Image
import sys
import io

# Configurar salida para soportar caracteres UTF-8 en Windows
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# Configuración
IMG_SIZE = 64
VOWELS = ['A', 'E', 'I', 'O', 'U']
RANDOM_STATE = 42

# Rutas
DATASET_AUMENTADO = r'dataset\aumentado'
DATASET_CORRECCIONES = r'dataset\correcciones'
MODEL_PATH = 'models/svm_model.pkl'
SCALER_PATH = 'models/svm_model_scaler.pkl'


def load_images_from_dir(base_path):
    """Carga imágenes desde un directorio organizado por vocales"""
    images = []
    labels = []
    
    folder_mapping = {
        'VOCAL A': 0,
        'VOCAL E': 1,
        'VOCAL I': 2,
        'VOCAL O': 3,
        'VOCAL U': 4
    }
    
    if not os.path.exists(base_path):
        return np.array([]), np.array([])
    
    for folder_name, label_idx in folder_mapping.items():
        folder_path = os.path.join(base_path, folder_name)
        
        if not os.path.exists(folder_path):
            continue
        
        file_count = 0
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                try:
                    file_path = os.path.join(folder_path, filename)
                    img = Image.open(file_path)
                    img_array = np.array(img)
                    
                    # Convertir a escala de grises
                    if len(img_array.shape) == 3:
                        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                    else:
                        gray = img_array
                    
                    # --- UNIFICAR PREPROCESAMIENTO CON DETECTOR ---
                    # 1. Aplicar desenfoque para reducir ruido
                    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                    
                    # 2. Umbralización adaptativa (útil para iluminación variable)
                    thresh = cv2.adaptiveThreshold(
                        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                        cv2.THRESH_BINARY_INV, 11, 2
                    )
                    
                    # Redimensionar
                    resized = cv2.resize(thresh, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                    
                    # Normalizar
                    normalized = resized.astype('float32') / 255.0
                    
                    images.append(normalized)
                    labels.append(label_idx)
                    file_count += 1
                    
                except Exception as e:
                    print(f"Error cargando {filename}: {e}")
        
        if file_count > 0:
            print(f"   ✓ {VOWELS[label_idx]}: {file_count} imágenes")
    
    return np.array(images), np.array(labels)


def main():
    print("\n" + "=" * 60)
    print("REENTRENAMIENTO CON CORRECCIONES")
    print("=" * 60)
    
    # 1. Cargar dataset aumentado
    print("\n📂 Cargando dataset aumentado...")
    X_aug, y_aug = load_images_from_dir(DATASET_AUMENTADO)
    print(f"   Total dataset aumentado: {len(X_aug)} imágenes")
    
    # 2. Cargar correcciones
    print("\n📂 Cargando correcciones del usuario...")
    X_corr, y_corr = load_images_from_dir(DATASET_CORRECCIONES)
    print(f"   Total correcciones: {len(X_corr)} imágenes")
    
    # 3. Combinar datasets
    print("\n🔗 Combinando datasets...")
    if len(X_corr) > 0:
        X_combined = np.concatenate([X_aug, X_corr], axis=0)
        y_combined = np.concatenate([y_aug, y_corr], axis=0)
    else:
        X_combined = X_aug
        y_combined = y_aug
    
    print(f"   Total combinado: {len(X_combined)} imágenes")
    
    # Mostrar distribución
    print("\n📊 Distribución del dataset combinado:")
    for i, vowel in enumerate(VOWELS):
        count = np.sum(y_combined == i)
        bar = '█' * (count // 20)
        print(f"   {vowel}: {count:4d} imágenes {bar}")
    
    # 4. Aplanar imágenes
    print("\n📏 Preparando datos para SVM...")
    n_samples = X_combined.shape[0]
    X_flat = X_combined.reshape(n_samples, -1)
    
    # 5. Dividir dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X_flat, y_combined, 
        test_size=0.15, 
        random_state=RANDOM_STATE,
        stratify=y_combined
    )
    
    print(f"   Entrenamiento: {len(X_train)} imágenes")
    print(f"   Prueba: {len(X_test)} imágenes")
    
    # 6. Escalar datos
    print("\n⚖️  Normalizando datos...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 7. Entrenar modelo
    print("\n🚀 Entrenando modelo SVM...")
    model = SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        random_state=RANDOM_STATE,
        probability=True
    )
    
    model.fit(X_train_scaled, y_train)
    
    # 8. Evaluar
    print("\n📊 Evaluando modelo...")
    train_acc = model.score(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)
    
    print(f"   Exactitud en entrenamiento: {train_acc:.4f} ({train_acc*100:.2f}%)")
    print(f"   Exactitud en prueba: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # 9. Guardar modelo
    print("\n💾 Guardando modelo actualizado...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    
    print(f"   ✓ Modelo guardado: {MODEL_PATH}")
    print(f"   ✓ Scaler guardado: {SCALER_PATH}")
    
    print("\n" + "=" * 60)
    print("✅ REENTRENAMIENTO COMPLETADO")
    print("=" * 60)
    print(f"Exactitud final: {test_acc*100:.2f}%")
    print(f"Total imágenes usadas: {len(X_combined)}")
    print(f"  - Dataset aumentado: {len(X_aug)}")
    print(f"  - Correcciones: {len(X_corr)}")
    print("=" * 60)
    
    return test_acc


if __name__ == "__main__":
    main()
