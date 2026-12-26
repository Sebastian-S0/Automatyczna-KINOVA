# robot_gripper.py
import time
from kortex_api.autogen.messages import Base_pb2

def get_gripper_position(base):
    request = Base_pb2.GripperRequest()
    request.mode = Base_pb2.GRIPPER_POSITION
    gripper_measure = base.GetMeasuredGripperMovement(request)
    if len(gripper_measure.finger):
        return gripper_measure.finger[0].value
    return None

def set_gripper(base, target_pos):
    command = Base_pb2.GripperCommand()
    command.mode = Base_pb2.GRIPPER_POSITION
    finger = command.gripper.finger.add()
    finger.finger_identifier = 1
    finger.value = target_pos
    base.SendGripperCommand(command)
    time.sleep(1)

def toggle_gripper(base):
    current = get_gripper_position(base)
    if current is None:
        return

    target = 0.0 if current > 0.5 else 1.0
    print(f"Przełączam chwytak: {current:.3f} -> {target}")
    set_gripper(base, target)

def close_gripper_for_cube(base, cube_color):
    if cube_color == 'NIEBIESKI':
        value = 0.52
    else:
        value = 0.4
    set_gripper(base, value)