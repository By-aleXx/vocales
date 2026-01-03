"""
Entrenamiento de Máquina de Vectores de Soporte (SVM) para reconocimiento de vocales
Autor: Sistema de PLN y Visión Artificial
Descripción: Implementación y entrenamiento de SVM con scikit-learn
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
import joblib
import os
import time

# Importar módulos propios
from preprocessing import load_dataset, split_dataset
from utils import (plot_confusion_matrix, calculate_metrics, print_metrics,
                   save_sklearn_model, save_model_results)

# Configuración
RANDOM_STATE = 42


def flatten_images(X):
    """
    Aplana las imágenes de 2D a 1D para SVM.
    
    Args:
        X: Array de imágenes (n_samples, height, width)
        
    Returns:
        Array aplanado (n_samples, height * width)
    """
    n_samples = X.shape[0]
    return X.reshape(n_samples, -1)


def create_svm_model(kernel='rbf', C=1.0, gamma='scale'):
    """
    Crea un modelo SVM con los parámetros especificados.
    
    Args:
        kernel: Tipo de kernel ('linear', 'rbf', 'poly', 'sigmoid')
        C: Parámetro de regularización
        gamma: Coeficiente del kernel
        
    Returns:
        Modelo SVM configurado
    """
    model = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        random_state=RANDOM_STATE,
        probability=True,  # Para obtener probabilidades en predicciones
        verbose=False
    )
    
    return model


def perform_grid_search(X_train, y_train):
    """
    Realiza Grid Search para encontrar los mejores hiperparámetros.
    
    Args:
        X_train: Datos de entrenamiento
        y_train: Etiquetas de entrenamiento
        
    Returns:
        Mejor modelo encontrado y mejores parámetros
    """
    print("\n" + "=" * 70)
    print("GRID SEARCH - BÚSQUEDA DE HIPERPARÁMETROS ÓPTIMOS")
    print("=" * 70)
    
    # Definir grid de parámetros a explorar
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
        'kernel': ['rbf', 'linear']
    }
    
    print("\nParámetros a explorar:")
    for param, values in param_grid.items():
        print(f"  {param}: {values}")
    
    # Crear modelo base
    svm = SVC(random_state=RANDOM_STATE, probability=True)
    
    # Configurar Grid Search con validación cruzada
    grid_search = GridSearchCV(
        svm,
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,  # Usar todos los procesadores
        verbose=2
    )
    
    print("\n🔍 Ejecutando Grid Search (esto puede tomar varios minutos)...")
    start_time = time.time()
    
    grid_search.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("RESULTADOS DEL GRID SEARCH")
    print("=" * 70)
    print(f"Tiempo transcurrido: {elapsed_time:.2f} segundos")
    print(f"\nMejores parámetros encontrados:")
    for param, value in grid_search.best_params_.items():
        print(f"  {param}: {value}")
    print(f"\nMejor score (accuracy): {grid_search.best_score_:.4f}")
    print("=" * 70)
    
    return grid_search.best_estimator_, grid_search.best_params_


def cross_validate_svm(X, y, model, k_folds=5):
    """
    Realiza validación cruzada K-Fold para evaluar el modelo SVM.
    
    Args:
        X: Datos de entrada
        y: Etiquetas
        model: Modelo SVM a evaluar
        k_folds: Número de folds
        
    Returns:
        Scores de cada fold
    """
    print("\n" + "=" * 70)
    print(f"VALIDACIÓN CRUZADA K-FOLD (k={k_folds})")
    print("=" * 70)
    
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=RANDOM_STATE)
    
    scores = cross_val_score(
        model, X, y,
        cv=kfold,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )
    
    print(f"\nAccuracy por fold:")
    for i, score in enumerate(scores, 1):
        print(f"  Fold {i}: {score:.4f}")
    
    print(f"\n{'─' * 70}")
    print(f"Accuracy promedio: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"{'─' * 70}")
    
    return scores


def main():
    """
    Función principal para entrenar el modelo SVM
    """
    print("\n" + "🎯" * 35)
    print("SISTEMA DE RECONOCIMIENTO DE VOCALES - SVM")
    print("🎯" * 35)
    
    # 1. Cargar y preprocesar datos (ahora integrado en load_dataset)
    print("\n📂 Paso 1: Cargando y preprocesando dataset...")
    X_processed, y, class_names = load_dataset()
    
    # 2. Dividir dataset
    print("\n✂️  Paso 2: Dividiendo dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X_processed, y,
        train_size=0.7,
        val_size=0.15,
        test_size=0.15
    )
    
    # 3. Aplanar imágenes para SVM
    print("\n📏 Paso 3: Aplanando imágenes para SVM...")
    X_train_flat = flatten_images(X_train)
    X_val_flat = flatten_images(X_val)
    X_test_flat = flatten_images(X_test)
    print(f"Forma de datos de entrenamiento: {X_train_flat.shape}")
    
    # 4. Normalizar datos (importante para SVM)
    print("\n⚖️  Paso 4: Normalizando datos con StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_val_scaled = scaler.transform(X_val_flat)
    X_test_scaled = scaler.transform(X_test_flat)
    
    # 5. Crear y entrenar modelo SVM con parámetros predefinidos
    print("\n🎯 Paso 5: Creando modelo SVM con parámetros predefinidos...")
    print("Parámetros: kernel='rbf', C=1.0, gamma='scale'")
    print("\nJustificación del kernel RBF:")
    print("  - Las imágenes de vocales tienen patrones no lineales")
    print("  - RBF permite capturar relaciones complejas en el espacio de características")
    print("  - Es más flexible que un kernel lineal para este tipo de datos")
    
    model = create_svm_model(kernel='rbf', C=1.0, gamma='scale')
    best_params = {'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale'}
    
    print("\n🚀 Paso 6: Entrenando modelo SVM...")
    start_time = time.time()
    model.fit(X_train_scaled, y_train)
    elapsed_time = time.time() - start_time
    print(f"✓ Entrenamiento completado en {elapsed_time:.2f} segundos")
    
    # 6. Evaluar en conjunto de validación
    print("\n📊 Paso 7: Evaluando en conjunto de validación...")
    val_accuracy = model.score(X_val_scaled, y_val)
    print(f"Exactitud en Validación: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    
    # 7. Evaluar en conjunto de prueba
    print("\n🔍 Paso 8: Evaluando en conjunto de prueba...")
    test_accuracy = model.score(X_test_scaled, y_test)
    print(f"Exactitud en Test: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # 8. Generar predicciones
    y_pred = model.predict(X_test_scaled)
    
    # 9. Calcular y mostrar métricas
    print("\n📈 Paso 9: Calculando métricas detalladas...")
    metrics = calculate_metrics(y_test, y_pred, class_names)
    print_metrics(metrics, model_name="Support Vector Machine (SVM)")
    
    # 10. Matriz de confusión
    print("\n🎨 Paso 10: Generando matriz de confusión...")
    plot_confusion_matrix(y_test, y_pred, class_names,
                         model_name="Support Vector Machine (SVM)",
                         save_path="results/svm_confusion_matrix.png")
    
    # 11. Validación cruzada
    print("\n🔄 Paso 11: Realizando validación cruzada...")
    # Combinar train y val para validación cruzada
    X_combined = np.vstack([X_train_scaled, X_val_scaled])
    y_combined = np.hstack([y_train, y_val])
    
    cv_scores = cross_validate_svm(X_combined, y_combined, model, k_folds=5)
    
    # 12. Guardar modelo
    print("\n💾 Paso 12: Guardando modelo y scaler...")
    os.makedirs('models', exist_ok=True)
    save_sklearn_model(model, 'svm_model', scaler=scaler)
    
    # 13. Guardar resultados
    additional_info = {
        'hyperparameters': best_params,
        'scaler': 'StandardScaler',
        'feature_dimension': X_train_flat.shape[1],
        'validation_accuracy': float(val_accuracy),
        'test_accuracy': float(test_accuracy),
        'cross_validation_mean': float(cv_scores.mean()),
        'cross_validation_std': float(cv_scores.std())
    }
    
    save_model_results("Support_Vector_Machine", metrics, additional_info)
    
    print("\n" + "✅" * 35)
    print("¡ENTRENAMIENTO DE SVM COMPLETADO EXITOSAMENTE!")
    print("✅" * 35)
    print(f"\n📌 Exactitud final en Test: {test_accuracy*100:.2f}%")
    print(f"📌 Validación cruzada: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print("📌 Archivos generados:")
    print("   - models/svm_model.pkl")
    print("   - models/svm_model_scaler.pkl")
    print("   - results/svm_confusion_matrix.png")
    print("   - results/support_vector_machine_results.json")
    print("\n")


if __name__ == "__main__":
    main()
