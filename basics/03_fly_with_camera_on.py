from djitellopy import Tello
import cv2
import time
import threading

class TelloWithCamera:
    def __init__(self):
        self.drone = Tello()      # başlangıç objesi
        self.frame_read = None    # kamera yok
        self.stop_camera = False  # Kamera çalışıyor mu? (başlangıçta hayır) --> kamera döngüsünü durdurmak için sinyal
    
    def flight_commands(self):           # uçuş komutları thread
        self.drone.set_speed(20)
        print("Kalkış yapılıyor...")
        self.drone.takeoff()
        time.sleep(1)

        self.drone.send_rc_control(0, 0, 0, 0)  # hover
        time.sleep(1)

        print("180 derece dönüş yapılıyor...")
        self.drone.rotate_clockwise(180)
        time.sleep(2)

        self.drone.send_rc_control(0, 0, 0, 0)  # hover
        time.sleep(1)

        print("İniş yapılıyor...")
        self.drone.land()
        time.sleep(2)

        self.stop_camera = True          # display loop'u durdur
    
    
    def flight_routine(self):    # Ana uçuş
        self.drone.connect()     # drone'a bağlan
        print(f"Batarya: {self.drone.get_battery()}%")
        print(f"Sıcaklık: {self.drone.get_temperature()}°C")

        print("Kamera açılıyor...")
        self.drone.streamon()    # kamerayı aç
        time.sleep(1)
        self.frame_read = self.drone.get_frame_read() # frame okuyucuyu hazırla

        # uçuş komutlarını background thread'de başlat
        flight_thread = threading.Thread(target=self.flight_commands)
        flight_thread.start()

        # display loop — ana thread'de çalışmalı (OpenCV zorunluluğu)
        while not self.stop_camera:
            if self.frame_read is not None:
                frame = self.frame_read.frame
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                battery = self.drone.get_battery()
                cv2.putText(frame_rgb, f"Batarya: {battery}%", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow("Tello Kamera", frame_rgb)
            if cv2.waitKey(30) & 0xFF == ord('q'):
                self.stop_camera = True
                break

        cv2.destroyAllWindows()
        print("Ekran kapatıldı.")

        flight_thread.join()     # uçuş thread'inin bitmesi beklenir
        self.drone.streamoff()   # Kamerayı kapat
        self.drone.end()         # Drone bağlantısını kes
        print("Uçuş tamamlandı!")

def main():
    tello = TelloWithCamera()
    tello.flight_routine()

if __name__ == "__main__":
    main()