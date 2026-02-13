from djitellopy import Tello
import cv2
import time
import numpy as np
import re

def map(x, in_min, in_max, out_min, out_max):
    return int((x-in_min) * (out_max-out_min) / (in_max-in_min) + out_min)


def outlier(val):
    if val < -100:
        val = -100
    if val > 100:
        val = 100
    else:
        val = val
    return val


time.sleep(2)

tello = Tello()

tello.connect()
tello.streamon()


# tello.set_video_direction(Tello.CAMERA_DOWNWARD)

# tello.set_video_direction(Tello.CAMERA_FORWARD)
# tello.set_video_resolution(tello.RESOLUTION_720P)
# tello.set_video_fps(tello.FPS_30)

haar_cascade = cv2.CascadeClassifier(r"haarcascade_frontalface_default.xml")

text = "INSAN!"
position = (50, 50)  
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 1
color = (0, 0, 255)  
thickness = 2


tello.set_speed(20)
tello.takeoff()

while True:
    cap = tello.get_frame_read()
    img = cap.frame
    image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray_img = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) 
    faces_rect = haar_cascade.detectMultiScale(gray_img, 1.1, 9)

    for (x, y, w, h) in faces_rect: 
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2) 
        cv2.putText(image, text, position, font, font_scale, color, thickness)

    
    tello.send_rc_control(0,0,0,0)
    time.sleep(3)
    tello.land()
    tello.end()        
    pts = np.array([[100, 50],[200, 50]], np.int32)
    pts = pts.reshape((-1,1,2))
    cv2.polylines(image, [pts], True, (0,255,255), 3)
   
    cv2.waitKey(1)
    cv2.imshow("Set Reference", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        tello.streamoff()
        tello.land()
        tello.end()
        break

img.release()
cv2.destroyAllWindows()

