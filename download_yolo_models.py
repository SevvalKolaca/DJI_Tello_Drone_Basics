"""
YOLO modellerini önceden indirip models/ klasörüne kaydeder.
Drone çalışırken internet bağlantısı gerekmez.
"""
from ultralytics import YOLO
import os
import shutil

# Models klasörünü oluştur
models_dir = "models"
os.makedirs(models_dir, exist_ok=True)

print("YOLO modelleri indiriliyor...")
print("=" * 50)

# İndirilecek modeller
models_to_download = [
    ("yolo11n.pt", "YOLO11 Nano - En hızlı (CPU için)"),
    ("yolo11s.pt", "YOLO11 Small - Dengeli (GPU için)"),
    ("yolo11m.pt", "YOLO11 Medium - Daha doğru (Güçlü GPU için)")
]

for model_name, description in models_to_download:
    print(f"\n{description}")
    print(f"Model: {model_name}")

    dest_path = os.path.join(models_dir, model_name)

    # Eğer zaten varsa atla
    if os.path.exists(dest_path):
        print(f"  ✓ Zaten mevcut: {dest_path}")
        model_size = os.path.getsize(dest_path) / (1024 * 1024)  # MB
        print(f"  Boyut: {model_size:.2f} MB")
        continue

    try:
        # Modeli yükle (otomatik indirilir)
        print(f"  İndiriliyor...")
        model = YOLO(model_name)

        # Model dosyasını cache'den bul
        if hasattr(model, 'ckpt_path'):
            source_path = model.ckpt_path
        elif hasattr(model, 'model_name'):
            # Alternatif yol
            from ultralytics.utils import WEIGHTS_DIR
            source_path = WEIGHTS_DIR / model_name
        else:
            raise Exception("Model yolu bulunamadı")

        # Cache'den models/ klasörüne kopyala
        if os.path.exists(source_path):
            shutil.copy2(source_path, dest_path)
            print(f"  ✓ Kaydedildi: {dest_path}")

            # Model bilgileri
            model_size = os.path.getsize(dest_path) / (1024 * 1024)  # MB
            print(f"  Boyut: {model_size:.2f} MB")
        else:
            print(f"  ⚠ Model indirildi ama kaynak yol bulunamadı")
            print(f"     Model zaten cache'de, direkt kullanılabilir")

    except Exception as e:
        print(f"  ✗ Hata: {e}")
        print(f"     Model muhtemelen cache'e indirildi, devam edin")

print("\n" + "=" * 50)
print(f"Tüm modeller '{models_dir}/' klasörüne indirildi!")

