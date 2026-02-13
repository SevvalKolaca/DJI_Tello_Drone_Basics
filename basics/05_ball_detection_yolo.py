from djitellopy import Tello
from ultralytics import YOLO
import cv2
import time
import threading
import keyboard

SPEED = 30  # RC kontrol hızı (0-100)

class ManualDroneWithYolo:
    def __init__(self):
        self.drone = Tello()
        self.frame_read = None
        self.running = False
        self.flying = False

        # YOLO modelini yükle
        print("YOLO modeli yükleniyor...")
        self.model = YOLO("../yolov8s_best.pt")
        print("YOLO modeli yüklendi!")

    def rc_control_loop(self):
        """Background thread: klavye durumu okuyup her 100ms'de RC komut gönderir"""
        while self.running:
            if not self.flying:
                time.sleep(0.1)
                continue

            lr = fb = ud = yaw = 0

            # İleri / Geri
            if keyboard.is_pressed('w'): fb = SPEED
            if keyboard.is_pressed('s'): fb = -SPEED

            # Sol / Sağ (lateral)
            if keyboard.is_pressed('a'): lr = -SPEED
            if keyboard.is_pressed('d'): lr = SPEED

            # Yukarı / Aşağı (altitude)
            if keyboard.is_pressed('up'):   ud = SPEED
            if keyboard.is_pressed('down'): ud = -SPEED

            # Yaw (sol/sağ dönüş)
            if keyboard.is_pressed('left'):  yaw = -SPEED
            if keyboard.is_pressed('right'): yaw = SPEED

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

                # YOLO inference (top tespiti)
                results = self.model(frame_rgb, verbose=False)

                # Tespit edilen nesneleri çiz
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        # Bounding box koordinatları
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])

                        # Top tespiti için kutu ve etiket çiz
                        cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"Ball {conf:.2f}"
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

                cv2.imshow("Tello YOLO Detection", frame_rgb)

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
    drone = ManualDroneWithYolo()
    drone.run()


if __name__ == "__main__":
    main()
