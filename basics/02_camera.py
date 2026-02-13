from djitellopy import Tello
import cv2
import time

drone = Tello()
drone.connect()

print("Kamera açılıyor...")
drone.streamon()
time.sleep(2)  # Kameranın başlaması için bekle

print("Görüntü alınıyor...")
frame_read = drone.get_frame_read()

# 7 saniye boyunca görüntü göster
for i in range(70):  # 7 saniye (70 frame x 0.1 saniye)
    frame = frame_read.frame
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cv2.imshow("Tello Kamera", frame_rgb)
    
    if cv2.waitKey(100) & 0xFF == ord('q'):  # 'q' tuşuna basarsan çık
        break
    
    print(f"Frame {i+1} alındı")

# Temizlik
cv2.destroyAllWindows()
drone.streamoff()
drone.end()
print("Test tamamlandı!")