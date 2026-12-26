import time
import math
import numpy as np
from kortex_api.autogen.messages import Base_pb2
import config
from robot_gripper import set_gripper
import cube_detector


def print_joint_angles(base):
    """Zwraca aktualne kąty stawów robota."""
    feedback = base.GetMeasuredJointAngles()
    joint_angles = []
    for joint in feedback.joint_angles:
        print(f"Joint {joint.joint_identifier}: {joint.value:.2f} deg")
        joint_angles.append(joint.value)
    return joint_angles


def get_cartesian_position(base):
    """Zwraca aktualną pozycję kartezjańską robota."""
    try:
        pose = base.GetMeasuredCartesianPose()
        print(f"X: {pose.x:.3f} | Y: {pose.y:.3f} | Z: {pose.z:.3f} | Tz: {pose.theta_z:.2f}°")
        return (pose.x, pose.y, pose.z, pose.theta_x, pose.theta_y, pose.theta_z)
    except Exception as e:
        print(f"Błąd odczytu pozycji: {e}")
        return None


def get_current_z(base):
    """Pobiera i zwraca aktualną wysokość Z chwytaka w metrach."""
    try:
        return base.GetMeasuredCartesianPose().z
    except Exception as e:
        print(f"Błąd odczytu wysokości Z: {e}")
        return config.Z_HEIGHT_1


def wait_for_motion_complete(base, target_pose, position_tolerance=0.002, angle_tolerance=0.5,
                             min_time=0.0, max_time=10.0, check_interval=0.1):
    """Oczekuje na osiągnięcie zadanej pozycji przez robota."""
    start_time = time.time()
    stable_count = 0
    required_stable = 3
    while True:
        elapsed = time.time() - start_time

        if elapsed < min_time:
            time.sleep(check_interval)
            continue

        if elapsed > max_time:
            print(f"   Timeout ruchu po {elapsed:.2f}s (max: {max_time}s)")
            break

        try:
            current_pose = base.GetMeasuredCartesianPose()
            dx = abs(current_pose.x - target_pose.x)
            dy = abs(current_pose.y - target_pose.y)
            dz = abs(current_pose.z - target_pose.z)
            dtheta = abs(((current_pose.theta_z - target_pose.theta_z + 180) % 360) - 180)

            position_ok = (dx < position_tolerance and dy < position_tolerance and dz < position_tolerance)
            angle_ok = dtheta < angle_tolerance

            if position_ok and angle_ok:
                stable_count += 1
                if stable_count >= required_stable:
                    break
            else:
                stable_count = 0
        except Exception as e:
            print(f"   Błąd odczytu pozycji podczas oczekiwania: {e}")

        time.sleep(check_interval)

    time.sleep(0.5)
    return time.time() - start_time


def move_cartesian(base, dx=0.0, dy=0.0, dz=0.0, dtheta_z=0.0,
                   x=None, y=None, z=None, theta_x=None, theta_y=None, theta_z=None):
    """
    Wykonuje ruch w przestrzeni kartezjańskiej.
    Obsługuje tryb relatywny (dx, dy, dz, dtheta_z) oraz absolutny (x, y, z, theta_x, theta_y, theta_z).
    Parametry absolutne (x, y, z...) mają wyższy priorytet i nadpisują tryb relatywny.
    """
    try:
        current_pose = base.GetMeasuredCartesianPose()
        action = Base_pb2.Action()
        action.name = "Cartesian Move"
        cartesian_pose = action.reach_pose.target_pose

        # Jeśli podano wartość absolutną (nie None), użyj jej. W przeciwnym razie dodaj wartość relatywną.
        cartesian_pose.x = x if x is not None else current_pose.x + dx
        cartesian_pose.y = y if y is not None else current_pose.y + dy
        cartesian_pose.z = z if z is not None else current_pose.z + dz

        cartesian_pose.theta_x = theta_x if theta_x is not None else current_pose.theta_x
        cartesian_pose.theta_y = theta_y if theta_y is not None else current_pose.theta_y
        cartesian_pose.theta_z = theta_z if theta_z is not None else current_pose.theta_z + dtheta_z

        base.ExecuteAction(action)
        return cartesian_pose
    except Exception as e:
        print(f"   Błąd ruchu kartezjańskiego: {e}")
        return None

def set_cartesian_pose(base, x=None, y=None, z=None, theta_x=None, theta_y=None, theta_z=None):
    """Ustawia absolutną pozycję ramienia."""
    try:
        current_pose = base.GetMeasuredCartesianPose()
        action = Base_pb2.Action()
        action.name = "Absolute Cartesian Move"
        cartesian_pose = action.reach_pose.target_pose
        cartesian_pose.x = current_pose.x if x is None else x
        cartesian_pose.y = current_pose.y if y is None else y
        cartesian_pose.z = current_pose.z if z is None else z
        cartesian_pose.theta_x = current_pose.theta_x if theta_x is None else theta_x
        cartesian_pose.theta_y = current_pose.theta_y if theta_y is None else theta_y
        cartesian_pose.theta_z = current_pose.theta_z if theta_z is None else theta_z
        base.ExecuteAction(action)
        return cartesian_pose
    except Exception as e:
        print(f"   Błąd ustawiania pozycji absolutnej: {e}")
        return None


def move_tool_frame(base, dx=0.0, dy=0.0, dz=0.0, dtheta_z=0.0,
                    x=None, y=None, z=None, theta_x=None, theta_y=None, theta_z=None):
    """
    Wykonuje ruch w układzie narzędzia (Tool Frame) z opcją nadpisania osi wartościami absolutnymi.
    Parametry relatywne (dx, dy, dz) są przeliczane z układu Tool na Base za pomocą macierzy rotacji.
    Parametry absolutne (x, y, z...) mają wyższy priorytet i nadpisują ruch relatywny dla danych osi.
    """
    try:
        current_pose = base.GetMeasuredCartesianPose()

        # 1. Przeliczenie wektora Tool -> Base (macierz rotacji ZYX)
        tx = math.radians(current_pose.theta_x)
        ty = math.radians(current_pose.theta_y)
        tz = math.radians(current_pose.theta_z)

        cos_x, sin_x = math.cos(tx), math.sin(tx)
        cos_y, sin_y = math.cos(ty), math.sin(ty)
        cos_z, sin_z = math.cos(tz), math.sin(tz)

        R = np.array([
            [cos_z * cos_y, cos_z * sin_y * sin_x - sin_z * cos_x, cos_z * sin_y * cos_x + sin_z * sin_x],
            [sin_z * cos_y, sin_z * sin_y * sin_x + cos_z * cos_x, sin_z * sin_y * cos_x - cos_z * sin_x],
            [-sin_y, cos_y * sin_x, cos_y * cos_x]
        ])

        tool_vec = np.array([dx, dy, dz])
        base_vec = R @ tool_vec

        dx_base = base_vec[0]
        dy_base = base_vec[1]
        dz_base = base_vec[2]

        # 2. Obliczenie pozycji docelowej (Absolutna > Relatywna)
        target_x = x if x is not None else current_pose.x + dx_base
        target_y = y if y is not None else current_pose.y + dy_base
        target_z = z if z is not None else current_pose.z + dz_base

        target_theta_x = theta_x if theta_x is not None else current_pose.theta_x
        target_theta_y = theta_y if theta_y is not None else current_pose.theta_y
        target_theta_z = theta_z if theta_z is not None else current_pose.theta_z + dtheta_z

        # 3. Wykonanie ruchu (Kortex zawsze wymaga pozycji absolutnej w Action)
        action = Base_pb2.Action()
        action.name = "Tool/Absolute Cartesian Move"
        cartesian_pose = action.reach_pose.target_pose

        cartesian_pose.x = target_x
        cartesian_pose.y = target_y
        cartesian_pose.z = target_z
        cartesian_pose.theta_x = target_theta_x
        cartesian_pose.theta_y = target_theta_y
        cartesian_pose.theta_z = target_theta_z

        base.ExecuteAction(action)
        return cartesian_pose

    except Exception as e:
        print(f"   Błąd ruchu w układzie Tool/Absolutnym: {e}")
        import traceback
        traceback.print_exc()
        return None


def move_to_home_position(base):
    """Przesuwa robota do pozycji startowej (HOME)."""
    try:
        action = Base_pb2.Action()
        action.name = "Go to Home Position"
        for i, angle in enumerate(config.HOME_JOINT_ANGLES):
            joint_angle = action.reach_joint_angles.joint_angles.joint_angles.add()
            joint_angle.joint_identifier = i
            joint_angle.value = angle
        base.ExecuteAction(action)
        set_gripper(base, 0.0)
        time.sleep(1.0)
    except Exception as e:
        print(f"   Błąd podczas ruchu do pozycji HOME: {e}")

def move_over_cube(base, cube, approach_height=0.25):
    """Wykonuje wstępny ruch nad wykryty klocek."""
    try:
        dx = (cube.get('dx_cm') / 100.0)
        dy = (cube.get('dy_cm') / 100.0)

        cube_angle = cube['angle']
        dtheta = - ((cube_angle + 180) % 360) - 180

        target_pose = move_tool_frame(base, dx=dx, dy=dy, z=approach_height, dtheta_z=dtheta)

        if target_pose:
            wait_for_motion_complete(base, target_pose, min_time=0.5, max_time=3.5)

        return True, dx, dy
    except Exception as e:
        print(f"   Błąd wstępnego ruchu nad klocek: {e}")
        return False, 0, 0

def center_on_cube(base, cube, approach_height=0.25, max_corrections=3,
                   tolerance_cm=0.5, angle_tolerance_deg=2.0,
                   stabilization_time=0.5, get_frame_fn=None,
                   set_locked_in_fn=None, debug=False):
    """Wykonuje sekwencję ruchu nad klocek z korektami pozycji i kąta."""
    success, dx_m, dy_m = move_over_cube(base, cube, approach_height=approach_height)
    if not success:
        print("   Nie udało się wykonać wstępnego ruchu nad klocek.")
        return False, None

    current_pose = base.GetMeasuredCartesianPose()
    current_z_m = current_pose.z

    for attempt in range(max_corrections):
        time.sleep(stabilization_time)

        if get_frame_fn is None:
            print("   Brak funkcji get_frame_fn, przerywam korekty.")
            break

        frame = get_frame_fn()
        if frame is None:
            print("   Brak klatki z kamery, przerywam korekty.")
            break

        tracked = cube_detector.detect_locked_in_cube(
            frame,
            current_z_m=current_z_m,
            debug=(attempt == 0 and debug)
        )

        if tracked is None:
            print(f"   Próba {attempt + 1}: Nie znaleziono klocka w centrum.")
            break

        if attempt == 0 and set_locked_in_fn is not None:
            set_locked_in_fn(tracked)
            print("   Tryb śledzenia (LOCKED-IN) aktywowany.")

        cube_angle_cam = tracked.get('angle', 0.0)

        dx_robot = tracked.get('dx_robot_cm', tracked.get('dx_cm', 0.0))
        dy_robot = tracked.get('dy_robot_cm', tracked.get('dy_cm', 0.0))

        pos_ok = abs(dx_robot) < tolerance_cm and abs(dy_robot) < tolerance_cm
        angle_ok = abs(cube_angle_cam) < angle_tolerance_deg

        if pos_ok and angle_ok:
            print(f"   Centrowanie zakończone pomyślnie (po {attempt} korektach).")
            return True, tracked

        dtheta_corr = - cube_angle_cam
        dx_m_corr = dx_robot / 100.0
        dy_m_corr = dy_robot / 100.0

        print(f"   Korekta #{attempt + 1}: dx={dx_m_corr * 100:+.1f}cm, dy={dy_m_corr * 100:+.1f}cm, dθ={dtheta_corr:+.1f}°")

        if not angle_ok and not pos_ok:
            target_pose = move_tool_frame(base, dx=dx_m_corr, dy=dy_m_corr, dtheta_z=dtheta_corr)
        elif not angle_ok:
            target_pose = move_tool_frame(base, dtheta_z=dtheta_corr)
        else:
            target_pose = move_tool_frame(base, dx=dx_m_corr, dy=dy_m_corr)

        if target_pose:
            wait_for_motion_complete(base, target_pose, min_time=0.2, max_time=2.0)

    print(f"   Osiągnięto limit korekt ({max_corrections}). Kontynuuję z ostatnią pozycją.")
    return True, tracked


def grab_cube(base, cube_color):
    """Wykonuje sekwencję chwytania klocka w układzie narzędzia."""
    try:
        # Ruch do przodu (oś X narzędzia) + absolutny zjazd w osi Z
        target_pose = move_tool_frame(base, dy=config.GRAB_FORWARD_OFFSET, z=config.GRAB_HEIGHT)

        if target_pose:
            wait_for_motion_complete(base, target_pose, min_time=0.5, max_time=3.0)

        value = 0.52 if cube_color == 'NIEBIESKI' else 0.4
        set_gripper(base, value)
        print(f"   Chwytak zamknięty (wartość: {value})")

        # Powrót do pozycji bezpiecznej
        target_pose = move_cartesian(base, z=0.25, theta_x=180, theta_y=0, theta_z=0)
        if target_pose:
            wait_for_motion_complete(base, target_pose, min_time=0.5, max_time=3.0)

        return True
    except Exception as e:
        print(f"   Błąd chwytania: {e}")
        return False


def place_on_tower(base, tower_height):
    """Odkłada klocek na wieży."""

    approach_height = tower_height + config.TOWER_APPROACH_OFFSET
    try:
        target_pose = set_cartesian_pose(base, x=config.TOWER_X, y=config.TOWER_Y, z=tower_height+approach_height)
        if target_pose:
            wait_for_motion_complete(base, target_pose, min_time=0.5, max_time=4.0)

        target_pose = set_cartesian_pose(base, x=config.TOWER_X, y=config.TOWER_Y, z=tower_height+config.TOWER_BASE_Z)
        if target_pose:
            wait_for_motion_complete(base, target_pose, min_time=0.5, max_time=3.0)

        set_gripper(base, 0.0)
        time.sleep(0.5)

        target_pose = move_cartesian(base, x=config.TOWER_X, y=config.TOWER_Y, dz=0.1)
        if target_pose:
            wait_for_motion_complete(base, target_pose, min_time=0.5, max_time=3.0)

        return True
    except Exception as e:
        print(f"   Błąd odkładania na wieży: {e}")
        return False