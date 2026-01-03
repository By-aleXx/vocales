"""
Módulo de utilidades para el proyecto de reconocimiento de vocales
Autor: Sistema de PLN y Visión Artificial
Descripción: Funciones auxiliares para métricas, visualización y guardado de modelos
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report, 
                             accuracy_score, precision_recall_fscore_support)
import joblib
import json
from datetime import datetime
from typing import Dict, Any, List
import os


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         class_names: List[str], 
                         model_name: str = "Modelo",
                         save_path: str = None):
    """
    Genera y visualiza la matriz de confusión.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Etiquetas predichas
        class_names: Nombres de las clases
        model_name: Nombre del modelo para el título
        save_path: Ruta para guardar la figura
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Calcular porcentajes
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Crear figura con dos subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Matriz de confusión (valores absolutos)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Cantidad'}, ax=ax1)
    ax1.set_title(f'Matriz de Confusión - {model_name}\n(Valores Absolutos)', 
                  fontsize=12, fontweight='bold')
    ax1.set_ylabel('Etiqueta Verdadera', fontsize=11)
    ax1.set_xlabel('Etiqueta Predicha', fontsize=11)
    
    # Matriz de confusión (porcentajes)
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Porcentaje (%)'}, ax=ax2)
    ax2.set_title(f'Matriz de Confusión - {model_name}\n(Porcentajes)', 
                  fontsize=12, fontweight='bold')
    ax2.set_ylabel('Etiqueta Verdadera', fontsize=11)
    ax2.set_xlabel('Etiqueta Predicha', fontsize=11)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Matriz de confusión guardada en: {save_path}")
    
    plt.show()


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                     class_names: List[str]) -> Dict[str, Any]:
    """
    Calcula métricas de evaluación detalladas.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Etiquetas predichas
        class_names: Nombres de las clases
        
    Returns:
        Diccionario con todas las métricas calculadas
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=range(len(class_names))
    )
    
    # Métricas promedio
    precision_avg, recall_avg, f1_avg, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )
    
    metrics = {
        'accuracy': accuracy,
        'precision_weighted': precision_avg,
        'recall_weighted': recall_avg,
        'f1_weighted': f1_avg,
        'per_class': {}
    }
    
    for i, class_name in enumerate(class_names):
        metrics['per_class'][class_name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i]),
            'support': int(support[i])
        }
    
    return metrics


def print_metrics(metrics: Dict[str, Any], model_name: str = "Modelo"):
    """
    Imprime las métricas de forma organizada y legible.
    
    Args:
        metrics: Diccionario de métricas
        model_name: Nombre del modelo
    """
    print("\n" + "=" * 70)
    print(f"MÉTRICAS DE EVALUACIÓN - {model_name}")
    print("=" * 70)
    
    print(f"\n📊 MÉTRICAS GENERALES:")
    print(f"  Exactitud (Accuracy):      {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precisión (Weighted):      {metrics['precision_weighted']:.4f}")
    print(f"  Recall (Weighted):         {metrics['recall_weighted']:.4f}")
    print(f"  F1-Score (Weighted):       {metrics['f1_weighted']:.4f}")
    
    print(f"\n📈 MÉTRICAS POR CLASE:")
    print(f"{'Vocal':<8} {'Precisión':<12} {'Recall':<12} {'F1-Score':<12} {'Soporte':<10}")
    print("-" * 70)
    
    for class_name, class_metrics in metrics['per_class'].items():
        print(f"{class_name:<8} "
              f"{class_metrics['precision']:<12.4f} "
              f"{class_metrics['recall']:<12.4f} "
              f"{class_metrics['f1_score']:<12.4f} "
              f"{class_metrics['support']:<10}")
    
    print("=" * 70)


def plot_training_history(history, model_name: str = "Modelo", save_path: str = None):
    """
    Visualiza las curvas de aprendizaje del entrenamiento.
    
    Args:
        history: Objeto History de Keras con el historial de entrenamiento
        model_name: Nombre del modelo
        save_path: Ruta para guardar la figura
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Gráfica de exactitud
    ax1.plot(history.history['accuracy'], label='Entrenamiento', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validación', linewidth=2)
    ax1.set_title(f'Exactitud del Modelo - {model_name}', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Época', fontsize=11)
    ax1.set_ylabel('Exactitud', fontsize=11)
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    
    # Gráfica de pérdida
    ax2.plot(history.history['loss'], label='Entrenamiento', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validación', linewidth=2)
    ax2.set_title(f'Pérdida del Modelo - {model_name}', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Época', fontsize=11)
    ax2.set_ylabel('Pérdida', fontsize=11)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Curvas de aprendizaje guardadas en: {save_path}")
    
    plt.show()


def save_model_results(model_name: str, metrics: Dict[str, Any], 
                      additional_info: Dict[str, Any] = None):
    """
    Guarda los resultados del modelo en un archivo JSON.
    
    Args:
        model_name: Nombre del modelo
        metrics: Métricas calculadas
        additional_info: Información adicional (hiperparámetros, etc.)
    """
    results = {
        'model_name': model_name,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'metrics': metrics
    }
    
    if additional_info:
        results['additional_info'] = additional_info
    
    filename = f"results/{model_name.lower().replace(' ', '_')}_results.json"
    os.makedirs('results', exist_ok=True)
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    print(f"✓ Resultados guardados en: {filename}")


def save_sklearn_model(model, model_name: str, scaler=None):
    """
    Guarda un modelo de scikit-learn usando joblib.
    
    Args:
        model: Modelo entrenado
        model_name: Nombre para el archivo
        scaler: Scaler opcional para guardar junto con el modelo
    """
    os.makedirs('models', exist_ok=True)
    
    model_path = f"models/{model_name}.pkl"
    joblib.dump(model, model_path)
    print(f"✓ Modelo guardado en: {model_path}")
    
    if scaler is not None:
        scaler_path = f"models/{model_name}_scaler.pkl"
        joblib.dump(scaler, scaler_path)
        print(f"✓ Scaler guardado en: {scaler_path}")


def load_sklearn_model(model_name: str):
    """
    Carga un modelo de scikit-learn.
    
    Args:
        model_name: Nombre del modelo a cargar
        
    Returns:
        Modelo cargado
    """
    model_path = f"models/{model_name}.pkl"
    model = joblib.load(model_path)
    print(f"✓ Modelo cargado desde: {model_path}")
    return model


def compare_models(results_dict: Dict[str, Dict[str, Any]]):
    """
    Compara múltiples modelos y muestra una tabla comparativa.
    
    Args:
        results_dict: Diccionario con resultados de múltiples modelos
                     {model_name: metrics_dict}
    """
    print("\n" + "=" * 80)
    print("COMPARACIÓN DE MODELOS")
    print("=" * 80)
    
    print(f"\n{'Modelo':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 80)
    
    for model_name, metrics in results_dict.items():
        print(f"{model_name:<20} "
              f"{metrics['accuracy']:<12.4f} "
              f"{metrics['precision_weighted']:<12.4f} "
              f"{metrics['recall_weighted']:<12.4f} "
              f"{metrics['f1_weighted']:<12.4f}")
    
    print("=" * 80)
    
    # Gráfica comparativa
    model_names = list(results_dict.keys())
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(model_names))
    width = 0.2
    
    for i, metric_key in enumerate(['accuracy', 'precision_weighted', 
                                     'recall_weighted', 'f1_weighted']):
        values = [results_dict[model][metric_key] for model in model_names]
        ax.bar(x + i * width, values, width, label=metrics_names[i])
    
    ax.set_xlabel('Modelo', fontsize=12, fontweight='bold')
    ax.set_ylabel('Valor de Métrica', fontsize=12, fontweight='bold')
    ax.set_title('Comparación de Modelos', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig('results/model_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Gráfica comparativa guardada en: results/model_comparison.png")
    plt.show()


if __name__ == "__main__":
    """
    Ejemplo de uso del módulo de utilidades
    """
    # Ejemplo de métricas
    class_names = ['A', 'E', 'I', 'O', 'U']
    
    # Simulación de predicciones
    y_true = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    y_pred = np.array([0, 1, 2, 3, 4, 0, 1, 3, 3, 4])
    
    # Calcular y mostrar métricas
    metrics = calculate_metrics(y_true, y_pred, class_names)
    print_metrics(metrics, "Ejemplo")
    
    # Visualizar matriz de confusión
    plot_confusion_matrix(y_true, y_pred, class_names, "Ejemplo")
