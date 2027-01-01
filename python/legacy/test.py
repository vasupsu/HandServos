# SDA = pin.SDA_1
# SCL = pin.SCL_1
# SDA_1 = pin.SDA
# SCL_1 = pin.SCL

import os

from adafruit_servokit import ServoKit
import board
import busio
import time
from adafruit_pca9685 import PCA9685
from adafruit_motor import servo
#from approxeng.input.selectbinder import ControllerResource

os.environ['BLINKA_I2C_BUS'] = '1'
# On the Jetson Nano
# Bus 0 (pins 28,27) is board SCL_1, SDA_1 in the jetson board definition file
# Bus 1 (pins 5, 3) is board SCL, SDA in the jetson definition file
# Default is to Bus 1; We are using Bus 0, so we need to construct the busio first ...
print("Initializing Servos")
i2c_bus1=busio.I2C(board.SCL_1, board.SDA_1)
try:
#    i2c_bus1=busio.I2C(board.SCL, board.SDA)
    print("Initializing ServoKit")
    while not i2c_bus1.try_lock():
        pass
    try:
        print (f'Devices found {[hex(device) for device in i2c_bus1.scan()]}')
    finally:
        i2c_bus1.unlock()
except ValueError as e:
    print (f'Failed to initialize I2C: {e}')

pca = PCA9685(i2c_bus1, address=0x43)
pca.frequency=50

servo0 = servo.Servo(pca.channels[3], min_pulse=500, max_pulse=2600)
servo0.angle = 101

#print("Done initializing")
sweep = range(100,80,-1)
for degree in sweep :
    servo0.angle=degree
    time.sleep(0.1)
####
#time.sleep(0.5)
#sweep = range(180,0, -1)
#for degree in sweep :
#    servo0.angle=degree
#    time.sleep(0.03)


