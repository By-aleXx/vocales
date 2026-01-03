"""
Sistema de Detección de Vocales en Tiempo Real con Aprendizaje Reforzado
Autor: Sistema de PLN y Visión Artificial
Descripción: Detecta vocales usando webcam con capacidad de corrección y 
             aprendizaje continuo para mejorar el modelo
"""

import os
import sys
import cv2
import numpy as np
import joblib
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
from datetime import datetime

# Configuración
IMG_SIZE = 64
VOWELS = ['A', 'E', 'I', 'O', 'U']
MODEL_PATH = 'models/svm_model.pkl'
SCALER_PATH = 'models/svm_model_scaler.pkl'
CORRECTIONS_DIR = 'dataset/correcciones'

# Colores para la interfaz
COLORS = {
    'bg': '#1a1a2e',
    'secondary': '#16213e',
    'accent': '#0f3460',
    'text': '#e94560',
    'success': '#00d9ff',
    'white': '#ffffff',
    'green': '#00ff88',
    'orange': '#ff9f43',
    'red': '#ff6b6b'
}

# Colores vibrantes para cada vocal
VOWEL_COLORS = {
    'A': '#ff6b6b',  # Rojo
    'E': '#4ecdc4',  # Turquesa
    'I': '#ffe66d',  # Amarillo
    'O': '#95e1d3',  # Verde menta
    'U': '#a29bfe'   # Morado
}


class VowelDetector:
    """Clase para cargar el modelo y realizar predicciones"""
    
    def __init__(self):
        self.model = None
        # self.scaler = None # Ya no se necesita scaler para CNN
        self.load_model()
    
    def load_model(self):
        """Carga el modelo CNN (Keras)"""
        try:
            print("Cargando modelo CNN (Red Neuronal)...")
            from keras.models import load_model
            self.model = load_model('models/ann_model.h5')
            print("✓ Modelo CNN cargado exitosamente!")
            return True
        except Exception as e:
            print(f"Error al cargar el modelo: {e}")
            return False
    
    def reload_model(self):
        """Recarga el modelo (después de reentrenar)"""
        return self.load_model()
    
    def preprocess_image(self, image):
        """Preprocesa una imagen para el modelo"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Mejorar contraste y binarizar para eliminar ruido de fondo
        # 1. Aplicar desenfoque para reducir ruido
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 2. Umbralización adaptativa (útil para iluminación variable)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # --- SMART CROP (Centrado Automático) ---
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        final_img = None
        
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            
            if w > 10 and h > 10:
                padding = 20
                side = max(w, h) + padding
                
                center_x = x + w // 2
                center_y = y + h // 2
                start_x = max(0, center_x - side // 2)
                start_y = max(0, center_y - side // 2)
                end_x = start_x + side
                end_y = start_y + side
                
                square_img = np.zeros((side, side), dtype=np.uint8)
                
                orig_h, orig_w = thresh.shape
                crop_start_y = max(0, start_y)
                crop_end_y = min(orig_h, end_y)
                crop_start_x = max(0, start_x)
                crop_end_x = min(orig_w, end_x)
                
                paste_start_y = max(0, -start_y)
                paste_end_y = paste_start_y + (crop_end_y - crop_start_y)
                paste_start_x = max(0, -start_x)
                paste_end_x = paste_start_x + (crop_end_x - crop_start_x)
                
                try:
                    crop = thresh[crop_start_y:crop_end_y, crop_start_x:crop_end_x]
                    square_img[paste_start_y:paste_end_y, paste_start_x:paste_end_x] = crop
                    final_img = cv2.resize(square_img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                except:
                    final_img = cv2.resize(thresh, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            else:
                 final_img = cv2.resize(thresh, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        else:
            final_img = cv2.resize(thresh, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        
        # Normalizar
        normalized = final_img.astype('float32') / 255.0
        
        # Preparar para CNN: (1, 64, 64, 1)
        cnn_input = normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)
        
        return cnn_input, normalized
    
    def predict(self, image):
        """Realiza una predicción sobre la imagen"""
        if self.model is None:
            return None, 0, None, None
        
        try:
            processed, normalized = self.preprocess_image(image)
            
            # Predicción con Keras (retorna probabilidades directas con Softmax)
            predictions = self.model.predict(processed, verbose=0)[0]
            
            prediction_idx = np.argmax(predictions)
            vowel = VOWELS[prediction_idx]
            confidence = predictions[prediction_idx] * 100
            
            return vowel, confidence, predictions, normalized
        except Exception as e:
            print(f"Error en predicción: {e}")
            return None, 0, None, None


class ReinforcedLearningGUI:
    """Interfaz gráfica con aprendizaje reforzado"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🔤 Reconocimiento de Vocales - Aprendizaje Reforzado")
        self.root.configure(bg=COLORS['bg'])
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        
        # Variables
        self.detector = VowelDetector()
        self.cap = None
        self.running = False
        self.current_vowel = tk.StringVar(value="-")
        self.current_confidence = tk.StringVar(value="0%")
        self.frame_count = 0
        self.fps = 0
        self.last_time = time.time()
        
        # Variables para aprendizaje reforzado
        self.last_captured_image = None
        self.last_roi = None
        self.corrections_count = {v: 0 for v in VOWELS}
        self.total_predictions = 0
        self.correct_predictions = 0
        
        # ROI
        self.roi_size = 200
        self.roi_x = 220
        self.roi_y = 140
        
        # Crear directorios para correcciones
        self.setup_correction_dirs()
        
        self.setup_ui()
        
    def setup_correction_dirs(self):
        """Crea los directorios para guardar las correcciones"""
        for vowel in VOWELS:
            dir_path = os.path.join(CORRECTIONS_DIR, f'VOCAL {vowel}')
            os.makedirs(dir_path, exist_ok=True)
        print(f"✓ Directorio de correcciones: {os.path.abspath(CORRECTIONS_DIR)}")
    
    def setup_ui(self):
        """Configura la interfaz de usuario"""
        # Frame principal
        main_frame = tk.Frame(self.root, bg=COLORS['bg'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        title_frame = tk.Frame(main_frame, bg=COLORS['bg'])
        title_frame.pack(fill=tk.X)
        
        title = tk.Label(
            title_frame, 
            text="🔤 Reconocimiento de Vocales con Aprendizaje Reforzado",
            font=('Segoe UI', 22, 'bold'),
            fg=COLORS['success'],
            bg=COLORS['bg']
        )
        title.pack(pady=(0, 5))
        
        subtitle = tk.Label(
            title_frame, 
            text="Corrige las predicciones para mejorar el modelo",
            font=('Segoe UI', 11),
            fg=COLORS['white'],
            bg=COLORS['bg']
        )
        subtitle.pack(pady=(0, 15))
        
        # Frame de contenido
        content_frame = tk.Frame(main_frame, bg=COLORS['bg'])
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # ===== COLUMNA IZQUIERDA - VIDEO =====
        video_frame = tk.Frame(content_frame, bg=COLORS['secondary'], relief=tk.RAISED, bd=2)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        tk.Label(
            video_frame,
            text="📷 Cámara en Vivo",
            font=('Segoe UI', 14, 'bold'),
            fg=COLORS['white'],
            bg=COLORS['secondary']
        ).pack(pady=10)
        
        self.video_label = tk.Label(video_frame, bg=COLORS['accent'])
        self.video_label.pack(padx=10, pady=10)
        
        instructions = tk.Label(
            video_frame,
            text="📝 Muestra una vocal escrita en el recuadro verde",
            font=('Segoe UI', 11),
            fg=COLORS['success'],
            bg=COLORS['secondary']
        )
        instructions.pack(pady=5)
        
        # ===== COLUMNA CENTRAL - RESULTADOS =====
        results_frame = tk.Frame(content_frame, bg=COLORS['secondary'], relief=tk.RAISED, bd=2)
        results_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10)
        results_frame.configure(width=280)
        
        tk.Label(
            results_frame,
            text="📊 Predicción",
            font=('Segoe UI', 14, 'bold'),
            fg=COLORS['white'],
            bg=COLORS['secondary']
        ).pack(pady=10)
        
        # Vocal detectada
        vowel_display = tk.Label(
            results_frame,
            textvariable=self.current_vowel,
            font=('Segoe UI', 100, 'bold'),
            fg=COLORS['text'],
            bg=COLORS['accent'],
            width=3,
            height=1
        )
        vowel_display.pack(pady=15, padx=15)
        
        # Confianza
        tk.Label(
            results_frame,
            text="Confianza:",
            font=('Segoe UI', 12),
            fg=COLORS['white'],
            bg=COLORS['secondary']
        ).pack()
        
        confidence_display = tk.Label(
            results_frame,
            textvariable=self.current_confidence,
            font=('Segoe UI', 24, 'bold'),
            fg=COLORS['success'],
            bg=COLORS['secondary']
        )
        confidence_display.pack(pady=5)
        
        # --- NUEVO: Vista de lo que ve el modelo ---
        tk.Label(
            results_frame,
            text="👁️ Ojo del Modelo",
            font=('Segoe UI', 10),
            fg='gray',
            bg=COLORS['secondary']
        ).pack(pady=(15, 5))
        
        # Marco para la imagen del modelo
        self.model_view_frame = tk.Frame(
            results_frame, 
            bg='black', 
            width=154, 
            height=154,
            highlightbackground='#333333',
            highlightthickness=2
        )
        self.model_view_frame.pack()
        self.model_view_frame.pack_propagate(False)
        
        self.model_input_label = tk.Label(self.model_view_frame, bg='black')
        self.model_input_label.pack(expand=True, fill=tk.BOTH)
        # -------------------------------------------
        
        # Barras de probabilidad
        probs_frame = tk.Frame(results_frame, bg=COLORS['secondary'])
        probs_frame.pack(pady=15, padx=15, fill=tk.X)
        
        self.prob_bars = {}
        self.prob_labels = {}
        
        for vowel in VOWELS:
            row = tk.Frame(probs_frame, bg=COLORS['secondary'])
            row.pack(fill=tk.X, pady=2)
            
            tk.Label(
                row, text=f"{vowel}:", font=('Segoe UI', 10, 'bold'),
                fg=VOWEL_COLORS[vowel], bg=COLORS['secondary'], width=2
            ).pack(side=tk.LEFT)
            
            bar_bg = tk.Frame(row, bg=COLORS['accent'], height=16)
            bar_bg.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
            
            bar = tk.Frame(bar_bg, bg=VOWEL_COLORS[vowel], height=16)
            bar.place(relwidth=0, relheight=1)
            self.prob_bars[vowel] = bar
            
            lbl = tk.Label(row, text="0%", font=('Segoe UI', 9),
                          fg=COLORS['white'], bg=COLORS['secondary'], width=5)
            lbl.pack(side=tk.RIGHT)
            self.prob_labels[vowel] = lbl
        
        # ===== COLUMNA DERECHA - CORRECCIONES =====
        correction_frame = tk.Frame(content_frame, bg=COLORS['secondary'], relief=tk.RAISED, bd=2)
        correction_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        correction_frame.configure(width=280)
        
        tk.Label(
            correction_frame,
            text="✏️ Corrección Manual",
            font=('Segoe UI', 14, 'bold'),
            fg=COLORS['orange'],
            bg=COLORS['secondary']
        ).pack(pady=10)
        
        tk.Label(
            correction_frame,
            text="¿El modelo se equivocó?\nHaz clic en la vocal correcta:",
            font=('Segoe UI', 10),
            fg=COLORS['white'],
            bg=COLORS['secondary'],
            justify='center'
        ).pack(pady=5)
        
        # Botones de corrección para cada vocal
        buttons_frame = tk.Frame(correction_frame, bg=COLORS['secondary'])
        buttons_frame.pack(pady=15, padx=10)
        
        self.correction_buttons = {}
        
        for i, vowel in enumerate(VOWELS):
            btn = tk.Button(
                buttons_frame,
                text=vowel,
                font=('Segoe UI', 28, 'bold'),
                fg=COLORS['white'],
                bg=VOWEL_COLORS[vowel],
                activebackground=COLORS['accent'],
                width=3,
                height=1,
                cursor='hand2',
                command=lambda v=vowel: self.correct_prediction(v)
            )
            row = i // 3
            col = i % 3
            btn.grid(row=row, column=col, padx=5, pady=5)
            self.correction_buttons[vowel] = btn
        
        # Estadísticas de aprendizaje
        stats_frame = tk.Frame(correction_frame, bg=COLORS['accent'])
        stats_frame.pack(pady=15, padx=10, fill=tk.X)
        
        tk.Label(
            stats_frame,
            text="📈 Estadísticas de Correcciones",
            font=('Segoe UI', 11, 'bold'),
            fg=COLORS['success'],
            bg=COLORS['accent']
        ).pack(pady=5)
        
        self.stats_labels = {}
        for vowel in VOWELS:
            row = tk.Frame(stats_frame, bg=COLORS['accent'])
            row.pack(fill=tk.X, padx=10, pady=1)
            
            tk.Label(
                row, text=f"{vowel}:", font=('Segoe UI', 10),
                fg=VOWEL_COLORS[vowel], bg=COLORS['accent'], width=3
            ).pack(side=tk.LEFT)
            
            lbl = tk.Label(row, text="0 correcciones", font=('Segoe UI', 10),
                          fg=COLORS['white'], bg=COLORS['accent'])
            lbl.pack(side=tk.LEFT)
            self.stats_labels[vowel] = lbl
        
        # Total de correcciones
        self.total_corrections_label = tk.Label(
            stats_frame,
            text="Total: 0 correcciones guardadas",
            font=('Segoe UI', 10, 'bold'),
            fg=COLORS['green'],
            bg=COLORS['accent']
        )
        self.total_corrections_label.pack(pady=5)
        
        # Botón para reentrenar
        self.retrain_btn = tk.Button(
            correction_frame,
            text="🔄 Reentrenar Modelo",
            font=('Segoe UI', 11, 'bold'),
            fg=COLORS['white'],
            bg=COLORS['green'],
            activebackground=COLORS['accent'],
            command=self.retrain_model,
            padx=15,
            pady=8,
            cursor='hand2'
        )
        self.retrain_btn.pack(pady=10)
        
        # ===== CONTROLES =====
        controls_frame = tk.Frame(main_frame, bg=COLORS['bg'])
        controls_frame.pack(fill=tk.X, pady=15)
        
        self.start_btn = tk.Button(
            controls_frame,
            text="▶️ Iniciar Cámara",
            font=('Segoe UI', 12, 'bold'),
            fg=COLORS['white'],
            bg=COLORS['success'],
            activebackground=COLORS['accent'],
            command=self.toggle_camera,
            padx=20,
            pady=8,
            cursor='hand2'
        )
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.capture_btn = tk.Button(
            controls_frame,
            text="📸 Capturar y Analizar",
            font=('Segoe UI', 12, 'bold'),
            fg=COLORS['white'],
            bg=COLORS['accent'],
            activebackground=COLORS['secondary'],
            command=self.capture_and_analyze,
            padx=20,
            pady=8,
            cursor='hand2',
            state=tk.DISABLED
        )
        self.capture_btn.pack(side=tk.LEFT, padx=5)
        
        # Botón de modo automático
        self.auto_var = tk.BooleanVar(value=False)
        self.auto_check = tk.Checkbutton(
            controls_frame,
            text="📹 Detección Automática",
            font=('Segoe UI', 11),
            fg=COLORS['white'],
            bg=COLORS['bg'],
            activebackground=COLORS['bg'],
            selectcolor=COLORS['accent'],
            variable=self.auto_var
        )
        self.auto_check.pack(side=tk.LEFT, padx=15)
        
        self.fps_label = tk.Label(
            controls_frame,
            text="FPS: 0",
            font=('Segoe UI', 10),
            fg=COLORS['white'],
            bg=COLORS['bg']
        )
        self.fps_label.pack(side=tk.RIGHT, padx=10)
        
        # Status bar
        self.status_var = tk.StringVar(value="Estado: Listo - Presiona 'Iniciar Cámara' para comenzar")
        status_bar = tk.Label(
            main_frame,
            textvariable=self.status_var,
            font=('Segoe UI', 10),
            fg=COLORS['white'],
            bg=COLORS['accent'],
            anchor='w',
            padx=10,
            pady=5
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        
        # Cargar estadísticas existentes
        self.load_existing_stats()
    
    def load_existing_stats(self):
        """Carga las estadísticas de correcciones existentes"""
        for vowel in VOWELS:
            dir_path = os.path.join(CORRECTIONS_DIR, f'VOCAL {vowel}')
            if os.path.exists(dir_path):
                count = len([f for f in os.listdir(dir_path) if f.endswith('.png')])
                self.corrections_count[vowel] = count
                self.stats_labels[vowel].configure(text=f"{count} correcciones")
        
        total = sum(self.corrections_count.values())
        self.total_corrections_label.configure(text=f"Total: {total} correcciones guardadas")
    
    def correct_prediction(self, correct_vowel):
        """Guarda la imagen capturada con la etiqueta correcta"""
        if self.last_captured_image is None:
            messagebox.showwarning(
                "Sin imagen",
                "Primero debes capturar una imagen.\nHaz clic en 'Capturar y Analizar'."
            )
            return
        
        # Guardar la imagen en el directorio de correcciones
        dir_path = os.path.join(CORRECTIONS_DIR, f'VOCAL {correct_vowel}')
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f'{correct_vowel.lower()}_correccion_{timestamp}.png'
        filepath = os.path.join(dir_path, filename)
        
        try:
            # Guardar imagen normalizada (64x64)
            img_to_save = (self.last_captured_image * 255).astype(np.uint8)
            cv2.imwrite(filepath, img_to_save)
            
            # Actualizar estadísticas
            self.corrections_count[correct_vowel] += 1
            self.stats_labels[correct_vowel].configure(
                text=f"{self.corrections_count[correct_vowel]} correcciones"
            )
            
            total = sum(self.corrections_count.values())
            self.total_corrections_label.configure(
                text=f"Total: {total} correcciones guardadas"
            )
            
            self.status_var.set(
                f"✓ Imagen guardada como vocal '{correct_vowel}' - "
                f"Total correcciones: {total}"
            )
            
            # Feedback visual
            self.flash_button(correct_vowel)
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo guardar la imagen: {e}")
    
    def flash_button(self, vowel):
        """Efecto visual al guardar corrección"""
        btn = self.correction_buttons[vowel]
        original_bg = btn.cget('bg')
        btn.configure(bg=COLORS['green'])
        self.root.after(200, lambda: btn.configure(bg=original_bg))
    
    def retrain_model(self):
        """Reentrena el modelo con las correcciones"""
        total = sum(self.corrections_count.values())
        
        if total < 10:
            messagebox.showinfo(
                "Pocas correcciones",
                f"Solo hay {total} correcciones guardadas.\n"
                "Se recomienda tener al menos 10 correcciones antes de reentrenar."
            )
            return
        
        response = messagebox.askyesno(
            "Reentrenar Modelo",
            f"Se usarán {total} correcciones para mejorar el modelo.\n\n"
            "Esto puede tomar unos minutos.\n"
            "¿Deseas continuar?"
        )
        
        if response:
            self.status_var.set("⏳ Reentrenando modelo... Por favor espera...")
            self.root.update()
            
            # Ejecutar reentrenamiento en un thread separado
            thread = threading.Thread(target=self._retrain_thread, daemon=True)
            thread.start()
    
    def _retrain_thread(self):
        """Thread para reentrenar el modelo"""
        try:
            import subprocess
            
            # Actualizar preprocessing para incluir correcciones
            # Ejecutar el script de entrenamiento
            # Ejecutar el script de entrenamiento usando el mismo intérprete de Python actual
            result = subprocess.run(
                [sys.executable, 'src/train_svm_with_corrections.py'],
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                # Recargar modelo
                self.detector.reload_model()
                self.root.after(0, lambda: self.status_var.set(
                    "✓ Modelo reentrenado exitosamente!"
                ))
                self.root.after(0, lambda: messagebox.showinfo(
                    "Éxito",
                    "El modelo ha sido reentrenado con las correcciones.\n"
                    "Las nuevas predicciones usarán el modelo mejorado."
                ))
            else:
                print(f"Error stdout: {result.stdout}")
                print(f"Error stderr: {result.stderr}")
                self.root.after(0, lambda: self.status_var.set(
                    "Error al reentrenar el modelo"
                ))
                self.root.after(0, lambda: messagebox.showerror(
                    "Error de Reentrenamiento",
                    f"Ocurrió un error al ejecutar el script:\n\n{result.stderr[:200]}..."
                ))
                
        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"Error: {str(e)}"))
    
    def toggle_camera(self):
        """Inicia o detiene la cámara"""
        if self.running:
            self.stop_camera()
        else:
            self.start_camera()
    
    def start_camera(self):
        """Inicia la captura de video"""
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            self.status_var.set("Error: No se pudo abrir la cámara")
            return
        
        self.running = True
        self.start_btn.configure(text="⏹️ Detener Cámara", bg=COLORS['red'])
        self.capture_btn.configure(state=tk.NORMAL)
        self.status_var.set("Estado: Cámara activa - Muestra una vocal y haz clic en 'Capturar'")
        
        self.video_thread = threading.Thread(target=self.update_video, daemon=True)
        self.video_thread.start()
    
    def stop_camera(self):
        """Detiene la captura de video"""
        self.running = False
        
        if self.cap:
            self.cap.release()
        
        self.start_btn.configure(text="▶️ Iniciar Cámara", bg=COLORS['success'])
        self.capture_btn.configure(state=tk.DISABLED)
        self.status_var.set("Estado: Cámara detenida")
    
    def update_video(self):
        """Actualiza el frame de video"""
        auto_analyze_counter = 0
        
        while self.running:
            ret, frame = self.cap.read()
            
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            
            # Dibujar ROI
            cv2.rectangle(
                frame,
                (self.roi_x, self.roi_y),
                (self.roi_x + self.roi_size, self.roi_y + self.roi_size),
                (0, 255, 0),
                3
            )
            
            cv2.putText(
                frame, "Dibuja aqui", 
                (self.roi_x, self.roi_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            
            # Modo automático
            if self.auto_var.get():
                auto_analyze_counter += 1
                if auto_analyze_counter >= 30:  # Cada ~1 segundo
                    auto_analyze_counter = 0
                    self.root.after(0, self._auto_analyze, frame.copy())
            
            # FPS
            self.frame_count += 1
            current_time = time.time()
            if current_time - self.last_time >= 1.0:
                self.fps = self.frame_count
                self.frame_count = 0
                self.last_time = current_time
            
            # Mostrar
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame_rgb, (640, 480))
            
            img = Image.fromarray(frame_resized)
            imgtk = ImageTk.PhotoImage(image=img)
            
            self.root.after(0, self._update_video_label, imgtk)
            self.root.after(0, self._update_fps)
            
            time.sleep(0.03)
    
    def _auto_analyze(self, frame):
        """Análisis automático"""
        roi = frame[self.roi_y:self.roi_y + self.roi_size, 
                    self.roi_x:self.roi_x + self.roi_size]
        
        vowel, confidence, probabilities, normalized = self.detector.predict(roi)
        
        if vowel and confidence > 50:  # Solo mostrar si confianza > 50%
            self._update_prediction(vowel, confidence, probabilities, normalized)
    
    def _update_video_label(self, imgtk):
        """Actualiza el label de video"""
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)
    
    def _update_fps(self):
        """Actualiza FPS"""
        self.fps_label.configure(text=f"FPS: {self.fps}")
    
    def capture_and_analyze(self):
        """Captura y analiza"""
        if not self.running or self.cap is None:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            return
        
        frame = cv2.flip(frame, 1)
        
        # Extraer ROI
        roi = frame[self.roi_y:self.roi_y + self.roi_size, 
                    self.roi_x:self.roi_x + self.roi_size]
        
        self.last_roi = roi.copy()
        
        # Predicción
        vowel, confidence, probabilities, normalized = self.detector.predict(roi)
        
        if vowel:
            self.last_captured_image = normalized
            self._update_prediction(vowel, confidence, probabilities, normalized)
            self.status_var.set(
                f"Detectada: '{vowel}' ({confidence:.1f}%) - "
                "¿Correcto? Si no, haz clic en la vocal correcta →"
            )
        else:
            self.status_var.set("No se pudo realizar la predicción")
    
    def _update_prediction(self, vowel, confidence, probabilities, normalized):
        """Actualiza la visualización de predicción"""
        self.current_vowel.set(vowel)
        self.current_confidence.set(f"{confidence:.1f}%")
        self.last_captured_image = normalized
        
        # Actualizar visualización de input del modelo
        if normalized is not None:
            # Desnormalizar: de [0,1] a [0,255]
            img_array = (normalized * 255).astype(np.uint8)
            # Redimensionar para mostrar más grande en la UI (de 64x64 a 150x150)
            img_zoomed = cv2.resize(img_array, (150, 150), interpolation=cv2.INTER_NEAREST)
            
            img_pil = Image.fromarray(img_zoomed)
            imgtk = ImageTk.PhotoImage(image=img_pil)
            
            self.model_input_label.configure(image=imgtk)
            self.model_input_label.image = imgtk
        
        if probabilities is not None:
            for i, v in enumerate(VOWELS):
                prob = probabilities[i] * 100
                self.prob_bars[v].place(relwidth=prob/100, relheight=1)
                self.prob_labels[v].configure(text=f"{prob:.1f}%")
    
    def on_closing(self):
        """Cierre de ventana"""
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


def main():
    """Función principal"""
    print("\n" + "🔤" * 35)
    print("SISTEMA DE RECONOCIMIENTO CON APRENDIZAJE REFORZADO")
    print("🔤" * 35)
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: No se encuentra el modelo en {MODEL_PATH}")
        return
    
    print("\n✓ Modelo encontrado")
    print("✓ Iniciando interfaz gráfica...")
    
    root = tk.Tk()
    app = ReinforcedLearningGUI(root)
    
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    print("✓ Interfaz lista")
    print("\nModo de uso:")
    print("  1. Inicia la cámara")
    print("  2. Muestra una vocal escrita")
    print("  3. Captura y analiza")
    print("  4. Si el modelo se equivoca, haz clic en la vocal correcta")
    print("  5. Las correcciones se guardan automáticamente")
    print("  6. Usa 'Reentrenar Modelo' cuando tengas suficientes correcciones")
    print("\n")
    
    root.mainloop()


if __name__ == "__main__":
    main()
