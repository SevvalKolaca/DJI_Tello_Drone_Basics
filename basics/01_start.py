# 1. import Tello module from "djitellopy" lib
from djitellopy import tello


def basic_flight_routine(drone):

    # 3. establish a connection with the drone 
    drone.connect()

    ### drone değerler ###
    print(f"Batarya: {drone.get_battery()}%")
    print(f"Sıcaklık: {drone.get_temperature()}°C")

    # 4. Set speed low to avoid overshoot on takeoff
    #drone.set_speed(20)

    # 5. Send the takeoff command to the drone
    drone.takeoff() # is_flying = true
    #drone.send_rc_control(0, 0, 0, 0) 
    # 5. Send the command to rotate (yaw) clock-wise for 360 degrees
    drone.rotate_clockwise(180)

    # 6. Send the land commad to the drone 
    drone.land()  # is_flying = false

    # 7. End tello object
    drone.end()


def main():
    # 2. Create instance of the tello object
    drone = tello.Tello()
    basic_flight_routine(drone)


if __name__ == "__main__":
    main()
