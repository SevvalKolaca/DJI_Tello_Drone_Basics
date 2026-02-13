from djitellopy import Tello
from ultralytics import YOLO
import cv2

import time
import torch
import os

# ===== MODEL =====
MODEL_PATH = "models/yolo11s.pt"  # Buraya kendi modelinizin yolunu yazın
# Örnekler:
# MODEL_PATH = "models/yolo11n.pt"
# MODEL_PATH = "models/yolo11s.pt"
# MODEL_PATH = "../yolov8s_best.pt"  # Kendi eğittiğiniz model
# MODEL_PATH = "models/my_custom_model.pt"
# =====================================

# ===== TRACKER AYARLARI =====
TRACKER_CONFIG = "custom_bytetrack.yaml"  # Özel ByteTrack config
CONF_THRESHOLD = 0.35    # Minimum güven eşiği (düşük güvenli tespitleri filtrele)
MAX_BALLS = 1            # Sahnede beklenen maksimum top sayısı
SMOOTHING_ALPHA = 0.4    # EMA smoothing (0.0=çok yumuşak/gecikmeli, 1.0=ham veri)
GHOST_FRAMES = 15        # Top kaybolunca kaç frame boyunca son konumu göster
# ============================

# Her tracker ID için farklı renk (RGB)
TRACK_COLORS = [
    (0, 255, 0),    # Yeşil
    (255, 0, 0),    # Kırmızı
    (0, 255, 255),  # Sarı
    (255, 0, 255),  # Magenta
    (255, 165, 0),  # Turuncu
    (0, 191, 255),  # Mavi
]

# Tespit edilecek class ID'leri (COCO için 32=sports ball, kendi modelinizde farklı olabilir)
TARGET_CLASS_IDS = [32]  # Birden fazla class için: [0, 1, 32]
# Eğer TÜM class'ları görmek isterseniz: TARGET_CLASS_IDS = None

class DroneYoloCameraTest:
    def __init__(self, model_path):
        self.drone = Tello()
        self.frame_read = None
        self.running = False

        # GPU kontrolü
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Kullanılan cihaz: {self.device.upper()}")
        if self.device == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")

        # Model yükle
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model bulunamadı: {model_path}")

        print(f"Model yükleniyor: {model_path}")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        print(f"Model yüklendi ve {self.device.upper()}'ya taşındı!")

        # Model bilgileri
        print(f"Model class isimleri: {self.model.names}")

        # Smoothing state
        self.smooth_box = None          # (x1, y1, x2, y2) EMA smoothed
        self.last_track_id = -1
        self.frames_since_detection = 0 # Son tesptten bu yana geçen frame

    def run(self):
        # Drone'a bağlan
        print("\nDrone'a bağlanılıyor...")
        self.drone.connect()
        print(f"Batarya: {self.drone.get_battery()}%")
        print(f"Sıcaklık: {self.drone.get_temperature()}°C")

        # Kamerayı aç
        print("Kamera açılıyor...")
        self.drone.streamon()
        time.sleep(2)
        self.frame_read = self.drone.get_frame_read()

        self.running = True

        print("\n=== Kamera Testi ===")
        print("  Q : Çıkış")
        print("  Drone uçmayacak, sadece kamera ve model testi.\n")

        fps_time = time.time()
        frame_count = 0

        # Display loop
        while self.running:
            if self.frame_read is not None:
                frame = self.frame_read.frame
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # YOLO + ByteTrack inference
                results = self.model.track(
                    frame_rgb,
                    device=self.device,
                    tracker=TRACKER_CONFIG,     # Özel ByteTrack config
                    persist=True,              # Frame'ler arası ID'leri koru
                    conf=CONF_THRESHOLD,       # Minimum güven eşiği
                    classes=TARGET_CLASS_IDS,   # Sadece hedef class'ları takip et
                    verbose=False
                )

                # Tespit ve takip edilen nesneleri çiz
                detection_count = 0
                detected_this_frame = False

                for result in results:
                    boxes = result.boxes
                    if boxes is None or len(boxes) == 0:
                        continue

                    # Sadece en yüksek güvenli MAX_BALLS kadar tespiti al
                    confs = boxes.conf.cpu().numpy()
                    sorted_indices = confs.argsort()[::-1][:MAX_BALLS]

                    for i in sorted_indices:
                        box = boxes[i]
                        detected_this_frame = True
                        detection_count += 1

                        # Ham bounding box koordinatları
                        raw_box = [float(c) for c in box.xyxy[0]]
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        class_name = self.model.names[cls]
                        track_id = int(box.id[0]) if box.id is not None else -1

                        # EMA smoothing uygula
                        if self.smooth_box is None or track_id != self.last_track_id:
                            # İlk tespit veya yeni ID → direkt ata
                            self.smooth_box = raw_box
                        else:
                            # Yumuşat: smooth = alpha * raw + (1-alpha) * prev
                            a = SMOOTHING_ALPHA
                            self.smooth_box = [
                                a * raw_box[j] + (1 - a) * self.smooth_box[j]
                                for j in range(4)
                            ]

                        self.last_track_id = track_id
                        self.frames_since_detection = 0

                        # Smoothed koordinatları kullan
                        sx1, sy1, sx2, sy2 = map(int, self.smooth_box)

                        # Renk ve etiket
                        if track_id >= 0:
                            color = TRACK_COLORS[track_id % len(TRACK_COLORS)]
                            label = f"ID:{track_id} {class_name} {conf:.2f}"
                        else:
                            color = (0, 255, 0)
                            label = f"{class_name} {conf:.2f}"

                        # Kutu ve etiket çiz
                        cv2.rectangle(frame_rgb, (sx1, sy1), (sx2, sy2), color, 2)
                        cv2.putText(frame_rgb, label, (sx1, sy1 - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Ghost box: tespit yoksa son konumu göster (solarak)
                if not detected_this_frame and self.smooth_box is not None:
                    self.frames_since_detection += 1
                    if self.frames_since_detection <= GHOST_FRAMES:
                        sx1, sy1, sx2, sy2 = map(int, self.smooth_box)
                        # Opaklık azalır (kalın→ince çizgi)
                        thickness = max(1, 2 - self.frames_since_detection // 8)
                        ghost_color = (128, 128, 128)
                        cv2.rectangle(frame_rgb, (sx1, sy1), (sx2, sy2), ghost_color, thickness)
                        cv2.putText(frame_rgb, "kayip...", (sx1, sy1 - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, ghost_color, 1)
                    else:
                        # Ghost süresi doldu, sıfırla
                        self.smooth_box = None

                # FPS hesaplama
                frame_count += 1
                if frame_count % 30 == 0:
                    fps = 30 / (time.time() - fps_time)
                    fps_time = time.time()
                else:
                    fps = 0

                # HUD
                battery = self.drone.get_battery()
                cv2.putText(frame_rgb, f"Batarya: {battery}%", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame_rgb, f"Device: {self.device.upper()}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                if fps > 0:
                    cv2.putText(frame_rgb, f"FPS: {fps:.1f}", (10, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                if detection_count > 0:
                    cv2.putText(frame_rgb, f"Tespit: {detection_count}", (10, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow("Tello YOLO Model Test", frame_rgb)

            # Q tuşu ile çıkış
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q'):
                print("Çıkılıyor...")
                self.running = False

        # Temizlik
        cv2.destroyAllWindows()
        self.drone.streamoff()
        self.drone.end()
        print("Test tamamlandı.")


def main():
    test = DroneYoloCameraTest(MODEL_PATH)
    test.run()


if __name__ == "__main__":
    main()
