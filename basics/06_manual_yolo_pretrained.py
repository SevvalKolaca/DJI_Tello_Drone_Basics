from djitellopy import Tello
from ultralytics import YOLO
import cv2
import time
import threading
import keyboard
import torch
import os
from pathlib import Path

ROOT_DIR = Path.cwd() # drone

DEF_SPEED = 30  # RC kontrol hızı (0-100)
YAW_SPEED = 50

class ManualDroneWithYoloPretrained:
    def __init__(self):
        self.drone = Tello()
        self.frame_read = None
        self.running = False
        self.flying = False

        # GPU kontrolü
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Kullanılan cihaz: {self.device.upper()}")
        if self.device == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("Uyarı: CUDA bulunamadı, CPU kullanılacak (daha yavaş)")

        # YOLO11 pretrained modelini (COCO dataset - sports ball sınıfı)
        # GPU varsa YOLO11s (daha iyi doğruluk), yoksa YOLO11n (daha hızlı)
        model_name = "yolo11s.pt" if self.device == 'cuda' else "yolo11n.pt"

        # Yerel models/ klasöründen yükle (offline)
        local_model_path = os.path.join("models", model_name)

        if not os.path.exists(local_model_path):
            raise FileNotFoundError(
                f"Model bulunamadı: {local_model_path}\n"
                f"Lütfen önce 'python download_yolo_models.py' komutunu çalıştırın."
            )

        print(f"Yerel model yükleniyor: {local_model_path}")
        self.model = YOLO(local_model_path)
        self.model.to(self.device)  # GPU'ya taşı
        print(f"Model yüklendi ve {self.device.upper()}'ya taşındı!")

        # COCO dataset'inde sports ball class ID = 32
        self.ball_class_id = 32

    def rc_control_loop(self):
        """Background thread: klavye durumu okuyup her 100ms'de RC komut gönderir"""
        while self.running:
            if not self.flying:
                time.sleep(0.1)
                continue

            lr = fb = ud = yaw = 0

            # İleri / Geri
            if keyboard.is_pressed('w'): fb = DEF_SPEED
            if keyboard.is_pressed('s'): fb = -DEF_SPEED

            # Sol / Sağ (lateral)
            if keyboard.is_pressed('a'): lr = -DEF_SPEED
            if keyboard.is_pressed('d'): lr = DEF_SPEED

            # Yukarı / Aşağı (altitude)
            if keyboard.is_pressed('up'):   ud = DEF_SPEED
            if keyboard.is_pressed('down'): ud = -DEF_SPEED

            # Yaw (sol/sağ dönüş)
            if keyboard.is_pressed('left'):  yaw = -YAW_SPEED
            if keyboard.is_pressed('right'): yaw = YAW_SPEED

            self.drone.send_rc_control(lr, fb, ud, yaw)
            time.sleep(0.1)

    def run(self):
        self.drone.connect()
        self.drone.set_speed(20)
        print(f"Batarya: {self.drone.get_battery()}%")
        print(f"Sıcaklık: {self.drone.get_temperature()}°C")

        self.drone.streamon()
        time.sleep(1)
        self.frame_read = self.drone.get_frame_read()

        self.running = True

        # RC kontrol thread'i başlat (daemon: ana thread çıkınca otomatik ölür)
        rc_thread = threading.Thread(target=self.rc_control_loop, daemon=True)
        rc_thread.start()

        print("\n=== Kontroller ===")
        print("  T          : Takeoff")
        print("  L          : Land")
        print("  WASD       : İleri / Geri / Sol / Sağ")
        print("  Up / Down  : Yukarı / Aşağı")
        print("  Left / Right: Yaw (dönüş)")
        print("  Space      : Acil durum")
        print("  Q          : Çık\n")

        # Display loop — ana thread (OpenCV zorunluluğu)
        while self.running:
            if self.frame_read is not None:
                frame = self.frame_read.frame
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # YOLO inference (sadece sports ball tespiti) - GPU'da çalıştır
                results = self.model(frame_rgb, device=self.device, verbose=False)

                # Tespit edilen sports ball nesnelerini çiz
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        cls = int(box.cls[0])

                        # Sadece sports ball (class_id=32) göster
                        if cls == self.ball_class_id:
                            # Bounding box koordinatları
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])

                            # Top tespiti için kutu ve etiket çiz
                            cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            label = f"Sports Ball {conf:.2f}"
                            cv2.putText(frame_rgb, label, (x1, y1 - 10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # HUD: batarya + durum
                battery = self.drone.get_battery()
                status = "UCUS" if self.flying else "YER"
                status_color = (0, 255, 0) if self.flying else (0, 200, 200)
                cv2.putText(frame_rgb, f"Batarya: {battery}%", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.putText(frame_rgb, f"Durum: {status}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

                cv2.imshow("Tello YOLO11 Detection (Sports Ball)", frame_rgb)

            # T / L / Q / Space — tek seferlik komutlar (waitKey ile)
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q'):
                if self.flying:
                    print("İniş yapılıyor...")
                    self.drone.land()
                    self.flying = False
                self.running = False

            elif key == ord('t'):
                if not self.flying:
                    print("Kalkış yapılıyor...")
                    self.drone.takeoff()
                    self.flying = True

            elif key == ord('l'):
                if self.flying:
                    print("İniş yapılıyor...")
                    self.drone.land()
                    self.flying = False

            elif key == 32:  # Space
                print("ACİL DURUM!")
                self.drone.emergency()
                self.flying = False
                self.running = False

        # Temizlik
        cv2.destroyAllWindows()
        rc_thread.join(timeout=1)
        self.drone.streamoff()
        self.drone.end()
        print("Program kapatıldı.")


def main():
    drone = ManualDroneWithYoloPretrained()
    drone.run()


if __name__ == "__main__":
    main()
