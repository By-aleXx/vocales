"""
Script para verificar el estado de las correcciones guardadas
"""

import os
from datetime import datetime

CORRECTIONS_DIR = 'dataset/correcciones'
VOWELS = ['A', 'E', 'I', 'O', 'U']

def check_corrections():
    print("\n" + "=" * 60)
    print("📊 ESTADO DE LAS CORRECCIONES")
    print("=" * 60)
    
    if not os.path.exists(CORRECTIONS_DIR):
        print(f"\n❌ El directorio de correcciones no existe todavía.")
        print(f"Se creará cuando ejecutes el detector por primera vez.")
        return
    
    print(f"\n📁 Directorio: {os.path.abspath(CORRECTIONS_DIR)}")
    print("\n" + "-" * 60)
    
    total_corrections = 0
    corrections_by_vowel = {}
    latest_files = []
    
    for vowel in VOWELS:
        vowel_dir = os.path.join(CORRECTIONS_DIR, f'VOCAL {vowel}')
        
        if not os.path.exists(vowel_dir):
            print(f"⚠️  VOCAL {vowel}: Directorio no existe aún")
            corrections_by_vowel[vowel] = 0
            continue
        
        # Contar archivos PNG
        files = [f for f in os.listdir(vowel_dir) if f.endswith('.png')]
        count = len(files)
        corrections_by_vowel[vowel] = count
        total_corrections += count
        
        # Barra visual
        bar = '█' * min(count, 50)
        if count > 50:
            bar += f' (+{count - 50})'
        
        print(f"✅ VOCAL {vowel}: {count:4d} correcciones {bar}")
        
        # Guardar últimos archivos para mostrar
        for f in files[-3:]:  # Últimos 3 archivos
            filepath = os.path.join(vowel_dir, f)
            mtime = os.path.getmtime(filepath)
            latest_files.append((vowel, f, mtime))
    
    print("-" * 60)
    print(f"\n📈 TOTAL DE CORRECCIONES: {total_corrections}")
    
    if total_corrections == 0:
        print("\n💡 No hay correcciones guardadas todavía.")
        print("   Usa la aplicación para capturar imágenes y corregir predicciones.")
    else:
        print(f"\n✅ Estado del reentrenamiento:")
        if total_corrections < 10:
            print(f"   ⚠️  Tienes {total_corrections} correcciones.")
            print(f"   Se recomiendan al menos 10 correcciones antes de reentrenar.")
            print(f"   Te faltan {10 - total_corrections} correcciones más.")
        else:
            print(f"   ✅ Tienes suficientes correcciones ({total_corrections}).")
            print(f"   Puedes hacer clic en '🔄 Reentrenar Modelo' en la interfaz.")
    
    # Mostrar archivos más recientes
    if latest_files:
        print("\n📅 Correcciones más recientes:")
        latest_files.sort(key=lambda x: x[2], reverse=True)
        for vowel, filename, mtime in latest_files[:5]:
            dt = datetime.fromtimestamp(mtime)
            formatted_time = dt.strftime("%Y-%m-%d %H:%M:%S")
            print(f"   • {vowel}: {filename} ({formatted_time})")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    check_corrections()
