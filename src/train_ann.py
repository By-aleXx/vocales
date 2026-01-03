"""
Entrenamiento de Red Neuronal Artificial (RNA) para reconocimiento de vocales
Autor: Sistema de PLN y Visión Artificial
Descripción: Implementación y entrenamiento de RNA con TensorFlow/Keras
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reducir mensajes de TensorFlow
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import tensorflow as tf
import keras
from keras import layers, models
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.utils import to_categorical
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

# Importar módulos propios
from preprocessing import load_dataset, split_dataset
from utils import (plot_confusion_matrix, calculate_metrics, print_metrics,
                   plot_training_history, save_model_results)

# Configuración
IMG_SIZE = 64
NUM_CLASSES = 5
RANDOM_STATE = 42

# Establecer semillas para reproducibilidad
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


def create_ann_model(input_shape: tuple, num_classes: int = NUM_CLASSES) -> keras.Model:
    """
    Crea la arquitectura de la Red Neuronal Convolucional (CNN).
    
    Arquitectura mejorada:
        - Input: 64x64x1 (Imagen en escala de grises/binaria)
        - Conv2D (32 filtros, 3x3) + ReLU + MaxPooling (2x2)
        - Conv2D (64 filtros, 3x3) + ReLU + MaxPooling (2x2)
        - Conv2D (128 filtros, 3x3) + ReLU + MaxPooling (2x2)
        - Flatten
        - Dense (128) + ReLU + Dropout(0.5)
        - Output (5) + Softmax
    
    Args:
        input_shape: Forma de la entrada (altura, anchura, canales)
        num_classes: Número de clases de salida (5 vocales)
        
    Returns:
        Modelo de Keras compilado
    """
    model = models.Sequential([
        # Primera capa convolucional
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        
        # Segunda capa convolucional
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Tercera capa convolucional
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Aplanar para capas densas
        layers.Flatten(),
        
        # Capas densas (fully connected)
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),  # Dropout más agresivo para evitar overfitting
        
        # Capa de salida
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def compile_model(model: keras.Model, learning_rate: float = 0.001):
    """
    Compila el modelo con optimizador, función de pérdida y métricas.
    
    Args:
        model: Modelo de Keras a compilar
        learning_rate: Tasa de aprendizaje para el optimizador Adam
    """
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_model(model: keras.Model, X_train, y_train, X_val, y_val,
                epochs: int = 50, batch_size: int = 32, verbose: int = 1):
    """
    Entrena el modelo con callbacks para optimización.
    
    Args:
        model: Modelo a entrenar
        X_train: Datos de entrenamiento
        y_train: Etiquetas de entrenamiento
        X_val: Datos de validación
        y_val: Etiquetas de validación
        epochs: Número máximo de épocas
        batch_size: Tamaño del batch
        verbose: Nivel de verbosidad
        
    Returns:
        Objeto History con el historial de entrenamiento
    """
    # Configurar callbacks
    callbacks = [
        # Detener si no hay mejora en val_loss por 10 épocas
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Guardar el mejor modelo
        ModelCheckpoint(
            'models/ann_best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        
        # Reducir learning rate si no hay mejora
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    print("\n" + "=" * 70)
    print("INICIANDO ENTRENAMIENTO DE LA RED NEURONAL ARTIFICIAL")
    print("=" * 70)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose
    )
    
    print("\n✓ Entrenamiento completado!")
    
    return history


def cross_validate_model(X, y, k_folds: int = 5, epochs: int = 30):
    """
    Realiza validación cruzada K-Fold para evaluar el modelo.
    
    Args:
        X: Datos de entrada
        y: Etiquetas
        k_folds: Número de folds para validación cruzada
        epochs: Número de épocas por fold
        
    Returns:
        Lista de historiales y scores de cada fold
    """
    print("\n" + "=" * 70)
    print(f"VALIDACIÓN CRUZADA K-FOLD (k={k_folds})")
    print("=" * 70)
    
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=RANDOM_STATE)
    fold_scores = []
    fold_histories = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y), 1):
        print(f"\n📊 Entrenando Fold {fold}/{k_folds}...")
        
        # Dividir datos
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # Convertir a one-hot encoding
        y_train_cat = to_categorical(y_train_fold, NUM_CLASSES)
        y_val_cat = to_categorical(y_val_fold, NUM_CLASSES)
        
        # Crear y compilar modelo
        model = create_ann_model(input_shape=(IMG_SIZE, IMG_SIZE))
        model = compile_model(model)
        
        # Entrenar sin callbacks para validación cruzada
        history = model.fit(
            X_train_fold, y_train_cat,
            validation_data=(X_val_fold, y_val_cat),
            epochs=epochs,
            batch_size=32,
            verbose=0
        )
        
        # Evaluar
        score = model.evaluate(X_val_fold, y_val_cat, verbose=0)
        fold_scores.append(score[1])  # Accuracy
        fold_histories.append(history)
        
        print(f"  Accuracy: {score[1]:.4f}")
    
    print("\n" + "=" * 70)
    print("RESULTADOS DE VALIDACIÓN CRUZADA")
    print("=" * 70)
    print(f"Accuracy por fold: {[f'{score:.4f}' for score in fold_scores]}")
    print(f"Accuracy promedio: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    print("=" * 70)
    
    return fold_histories, fold_scores


def main():
    """
    Función principal para entrenar la Red Neuronal Artificial
    """
    print("\n" + "🧠" * 35)
    print("SISTEMA DE RECONOCIMIENTO DE VOCALES - RED NEURONAL ARTIFICIAL")
    print("🧠" * 35)
    
    # 1. Cargar y preprocesar datos
    print("\n📂 Paso 1: Cargando y preprocesando dataset (con Smart Cropping)...")
    # Nota: load_dataset llama internamente a preprocess_images que ahora tiene smart_crop
    X_processed, y, class_names = load_dataset()
    
    # Asegurar dimensión de canal para CNN (N, 64, 64, 1)
    if len(X_processed.shape) == 3:
        X_processed = X_processed.reshape(X_processed.shape[0], IMG_SIZE, IMG_SIZE, 1)
    
    print(f"Dimensiones de entrada: {X_processed.shape}")
    
    # 2. Dividir dataset
    print("\n✂️  Paso 2: Dividiendo dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X_processed, y,
        train_size=0.7,
        val_size=0.15,
        test_size=0.15
    )
    
    # Convertir etiquetas a one-hot encoding
    y_train_cat = to_categorical(y_train, NUM_CLASSES)
    y_val_cat = to_categorical(y_val, NUM_CLASSES)
    y_test_cat = to_categorical(y_test, NUM_CLASSES)
    
    # 3. Crear y compilar modelo
    print("\n🏗️  Paso 3: Creando arquitectura CNN...")
    model = create_ann_model(input_shape=(IMG_SIZE, IMG_SIZE, 1))
    model = compile_model(model, learning_rate=0.001)
    
    # Mostrar resumen del modelo
    print("\n" + "=" * 70)
    model.summary()
    print("=" * 70)
    
    # 4. Entrenar modelo
    print("\n🎯 Paso 4: Entrenando modelo...")
    history = train_model(
        model, X_train, y_train_cat, X_val, y_val_cat,
        epochs=50,
        batch_size=32
    )
    
    # 5. Visualizar curvas de aprendizaje
    print("\n📈 Paso 5: Generando curvas de aprendizaje...")
    plot_training_history(history, model_name="RNA", 
                         save_path="results/ann_training_history.png")
    
    # 6. Evaluar en conjunto de prueba
    print("\n🔍 Paso 6: Evaluando en conjunto de prueba...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Pérdida en Test: {test_loss:.4f}")
    print(f"Exactitud en Test: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # 7. Generar predicciones
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # 8. Calcular y mostrar métricas
    print("\n📊 Paso 7: Calculando métricas detalladas...")
    metrics = calculate_metrics(y_test, y_pred, class_names)
    print_metrics(metrics, model_name="Red Neuronal Artificial")
    
    # 9. Matriz de confusión
    print("\n🎨 Paso 8: Generando matriz de confusión...")
    plot_confusion_matrix(y_test, y_pred, class_names,
                         model_name="Red Neuronal Artificial",
                         save_path="results/ann_confusion_matrix.png")
    
    # 10. Guardar modelo final
    print("\n💾 Paso 9: Guardando modelo...")
    os.makedirs('models', exist_ok=True)
    model.save('models/ann_model.h5')
    model.save('models/ann_model.keras')
    print("✓ Modelo guardado en:")
    print("  - models/ann_model.h5")
    print("  - models/ann_model.keras")
    
    # 11. Guardar resultados
    additional_info = {
        'architecture': {
            'input_shape': (IMG_SIZE, IMG_SIZE),
            'hidden_layers': [128, 64],
            'dropout': 0.3,
            'output_classes': NUM_CLASSES
        },
        'hyperparameters': {
            'learning_rate': 0.001,
            'optimizer': 'Adam',
            'loss': 'categorical_crossentropy',
            'batch_size': 32,
            'epochs_trained': len(history.history['loss'])
        },
        'test_loss': float(test_loss),
        'test_accuracy': float(test_accuracy)
    }
    
    save_model_results("Red_Neuronal_Artificial", metrics, additional_info)
    
    # Nota: Validación cruzada disponible mediante la función cross_validate_model()
    
    print("\n" + "✅" * 35)
    print("¡ENTRENAMIENTO DE RNA COMPLETADO EXITOSAMENTE!")
    print("✅" * 35)
    print(f"\n📌 Exactitud final en Test: {test_accuracy*100:.2f}%")
    print("📌 Archivos generados:")
    print("   - models/ann_model.h5")
    print("   - models/ann_model.keras")
    print("   - results/ann_training_history.png")
    print("   - results/ann_confusion_matrix.png")
    print("   - results/red_neuronal_artificial_results.json")
    print("\n")


if __name__ == "__main__":
    main()
