# SDA = pin.SDA_1
# SCL = pin.SCL_1
# SDA_1 = pin.SDA
# SCL_1 = pin.SCL

import io
import os
import sys
from adafruit_servokit import ServoKit
import board
import busio
import time
from adafruit_pca9685 import PCA9685
from adafruit_motor import servo
from approxeng.input.selectbinder import ControllerResource
import json

# Keep a stable reference; bare `open` can be missing during __del__ at shutdown.
_OPEN = io.open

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

class MyServo:
    def __init__(self, servo, min_angle, max_angle, delay=0.05, left_dir = -1, right_dir=1):
        self.servo = servo
        self.angle = -1
        self.delay = delay
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.left_dir = left_dir
        self.right_dir = right_dir
    
    def set_angle(self, angle):
        if angle < self.min_angle or angle > self.max_angle:
            return
        if self.angle == -1 or self.delay == 0:
            self.angle = angle
            self.servo.angle = angle
            return
        direction = 1 if self.angle < angle else -1
        while (self.angle != angle):
            self.angle += direction
            self.servo.angle = self.angle
            time.sleep(self.delay)

    def get_left_dir(self):
        return self.left_dir

    def get_right_dir(self):
        return self.right_dir

class Recorder:
    def __init__(self):
        self.record_steps = [] # list of Tuples ('servo', angle)
        self.file_name = None

    def save_servo(self, servo_name, angle):
        self.record_steps.append((servo_name, angle))
        print (f'Recorded servo {servo_name} at angle {angle}')

    def write_steps_to_file(self):
        if self.file_name is None:
            self.file_name = f'steps_{time.time()}.json'
        with _OPEN(self.file_name, 'w', encoding='utf-8') as f:
            json.dump(self.record_steps, f, indent=2)

    def flush_to_file(self):
        if len(self.record_steps) == 0:
            print('No steps to write')
            return
        self.write_steps_to_file()
        print(f'Wrote steps to file {self.file_name}')

class MyServoController:

    def __init__(self):
        self.servos = {}
        self.servos['claw'] = MyServo(servo.Servo(pca.channels[0], min_pulse=500, max_pulse=2600), 15, 120)
        self.servos['shoulder_turn'] = MyServo(servo.Servo(pca.channels[1], min_pulse=500, max_pulse=2600), 50, 150)
        self.servos['shoulder_lift'] = MyServo(servo.Servo(pca.channels[2], min_pulse=500, max_pulse=2600), 10, 120)
        self.servos['elbow_lift'] = MyServo(servo.Servo(pca.channels[3], min_pulse=500, max_pulse=2600), 45, 135, left_dir=1, right_dir=-1)
        self.servos['wrist_lift'] = MyServo(servo.Servo(pca.channels[4], min_pulse=500, max_pulse=2600), 0, 90)
        self.servos['wrist_turn'] = MyServo(servo.Servo(pca.channels[5], min_pulse=500, max_pulse=2600), 0, 150)
        self.servos['indicator'] = MyServo(servo.Servo(pca.channels[6], min_pulse=500, max_pulse=2600), 45, 135)
        self.indicator_positions = {135: 'shoulder', 90: 'elbow', 45: 'wrist'}
        self.move_step_incr = 1
        self.state = 'init' # Can be 'init'. 'awake'

        self.recorder = None
        self.last_servo_moved = None

        self.replay_steps = [] # list of Tuples to play back ('servo', angle)
        print("Done initializing")

    def wakeup_sequence(self):
        if self.state != 'init':
            return
        self.state = 'awake'

        self.servos['indicator'].set_angle(135)
        self.servos['shoulder_lift'].set_angle(11)
        self.servos['elbow_lift'].set_angle(61)
        self.servos['wrist_lift'].set_angle(61)
        self.servos['claw'].set_angle(70)
        self.servos['wrist_turn'].set_angle(1)
        self.servos['shoulder_turn'].set_angle(90)

        self.servos['elbow_lift'].set_angle(71)
        self.servos['wrist_lift'].set_angle(30)
        self.servos['shoulder_lift'].set_angle(40)
        self.servos['elbow_lift'].set_angle(80)
        self.last_servo_moved = 'elbow_lift'

    def try_replay(self):
        if self.state != 'awake' or len(self.replay_steps) == 0:
            return
        for servo_name, angle in self.replay_steps:
            assert servo_name in self.servos
            self.record_last_servo(current_servo_name=servo_name)
            self.servos[servo_name].set_angle(angle)
            self.last_servo_moved = servo_name

    def sleep_sequence(self):
        if self.state != 'awake':
            return
        self.state = 'init'
        self.record_last_servo(current_servo_name='indicator')
        self.servos['indicator'].set_angle(135)
        self.servos['elbow_lift'].set_angle(79)
        self.servos['shoulder_lift'].set_angle(41)
        self.servos['wrist_lift'].set_angle(31)

        self.servos['claw'].set_angle(71)
        self.servos['wrist_turn'].set_angle(0)
        self.servos['shoulder_turn'].set_angle(91)

        self.servos['elbow_lift'].set_angle(70)
        self.servos['wrist_lift'].set_angle(60)
        self.servos['shoulder_lift'].set_angle(10)
        self.servos['elbow_lift'].set_angle(60)
        self.last_servo_moved = 'elbow_lift'

    def get_current_servo_base_name(self):
        assert self.state == 'awake'
        assert self.servos['indicator'].angle in self.indicator_positions
        return self.indicator_positions[self.servos['indicator'].angle]

    def claw_action(self, open_claw=False):
        if self.state != 'awake':
            return
        self.record_last_servo(current_servo_name='claw')
        angle = self.servos['claw'].angle-self.move_step_incr if open_claw else self.servos['claw'].angle+self.move_step_incr
        self.servos['claw'].set_angle(angle)
        print (f'Claw action: {open_claw} to angle {angle}')
        self.last_servo_moved = f'claw'

    def indicator_action(self):
        if self.state != 'awake':
            return
        angle = (self.servos['indicator'].angle-45)
        angle = 135 if angle == 0 else angle
        self.servos['indicator'].set_angle(angle)

    def servo_action(self, left, right, up, down):
        if self.state != 'awake':
            return
        servo_base_name = self.get_current_servo_base_name()
        if servo_base_name in 'elbow':
            right = left = False
        #if servo_base_name in 'shoulder':
        #    up = down = False
        if left or right:
            servo_name = f'{servo_base_name}_turn'
        elif up or down:
            servo_name = f'{servo_base_name}_lift'
        else:
            print (f'No action requested!')
            return
        assert servo_name in self.servos
        active_servo = self.servos[servo_name]
        if left or up:
            direction = active_servo.get_left_dir()
        elif right or down:
            direction = active_servo.get_right_dir()

        self.record_last_servo(current_servo_name=servo_name)
        angle = active_servo.angle + direction * self.move_step_incr
        print (f'set {servo_name} to {angle}')
        active_servo.set_angle(angle)
        self.last_servo_moved = servo_name

    def start_record(self):
        self.recorder = Recorder()

    def start_replay(self, saved_file_name=None):
        if saved_file_name is not None:
            with _OPEN(saved_file_name, 'r', encoding='utf-8') as f:
                self.replay_steps = json.load(f)
        print (f'Replay steps: {self.replay_steps}')
        self.try_replay()

    def record_last_servo(self, current_servo_name=None):
        if current_servo_name is None:
            return
        if self.recorder is not None:
            last_servo_name = self.last_servo_moved
            if last_servo_name != current_servo_name:
                last_servo = self.servos[last_servo_name]
                self.recorder.save_servo(last_servo_name, last_servo.angle)

    def __del__(self):
        print (f'Destructor MyServoController')

if __name__ == '__main__':
    ctrler = MyServoController()

    print (f'Usage: {sys.argv[0]} [previous_saved_file_name]')
    prev_saved_file_name = None
    args = sys.argv[1:]
    if len(args) > 0:
        prev_saved_file_name = args[0]

    recording = False
    exiting = False
    try:
        with ControllerResource() as joystick:
            print(f'Found a gamepad {type(joystick).__name__} and connected')
            print (f'Press Y to wake up, A to indicate, X to exit, B to record')
            while joystick.connected:
                # left joystick (left-right)
                left_x = joystick.lx
                # left joystick (up-down)
                left_y = joystick.ly
                # right joystick (left-right)
                right_x = joystick.rx
                # right joystick (up-down)
                right_y = joystick.ry
                # left trigger
                lt = joystick.lt
                # right trigger
                rt = joystick.rt

                presses = joystick.check_presses()
                # Y button
                dup = presses.dup
                # A button
                ddown = presses.ddown
                # X button
                dleft = presses.dleft
                # B button
                dright = presses.dright

                if dup == 1: # Y
                    print (f'dup')
                    ctrler.wakeup_sequence()
                    exiting = False
                if ddown == 1: # A
                    print (f'ddown')
                    ctrler.indicator_action()
                    exiting = False
                if dleft == 1: # X
                    print (f'dleft for exit')
                    if exiting:
                        ctrler.sleep_sequence()
                        break
                    exiting = True
                    print (f'Press again to exit')
                if dright == 1: # B
                    if not recording:
                        print (f'Start recording')
                        ctrler.start_record()
                        ctrler.start_replay(prev_saved_file_name)
                        recording = True
                    exiting = False
                    print (f'dright')
                if left_y == -1 or left_y == 1:
                    exiting = False
                    print (f'left_y {left_y}')
                if left_x == -1 or left_x == 1:
                    exiting = False
                    ctrler.servo_action(left_x == -1, left_x == 1, False, False)
                    print (f'left_x {left_x}')
                if right_x == -1 or right_x == 1:
                    exiting = False
                    print (f'right_x {right_x}')
                if right_y == -1 or right_y == 1:
                    exiting = False
                    ctrler.servo_action(False, False, right_y == -1, right_y == 1)
                    print (f'right_y {right_y}')
                if lt == 1.0:
                    print (f'left_trigger')
                    ctrler.claw_action(open_claw=True)
                if rt == 1.0:
                    print (f'right_trigger')
                    ctrler.claw_action(open_claw=False)
                time.sleep(0.1)
        print (f'Connection to gamepad lost')
    except IOError:
        print ('Unable to find any gamepad')
    finally:
        if ctrler.recorder is not None:
            print(f'Recorded steps: {ctrler.recorder.record_steps}')
            ctrler.recorder.flush_to_file()

