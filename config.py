# Parametry połączenia z robotem
ROBOT_IP = "192.168.1.10"
USERNAME = "admin"
PASSWORD = "admin"
PORT_TCP = 10000
PORT_RTSP = 554
RTSP_STREAM_NAME = "color"

# Parametry kamery i geometrii
CAMERA_RESOLUTION = (640, 480)

Z_HEIGHT_1 = 0.422
CAMERA_HEIGHT_CM_1 = 56.0
FIELD_OF_VIEW_CM = (56.0, 42.0)

Z_HEIGHT_2 = 0.25
CAMERA_HEIGHT_CM_2 = 40.0
FIELD_OF_VIEW_CM_2 = (38, 28)

# Wymiary klocków
CUBE_SIZE_DEFAULT_CM = 5.6
CUBE_SIZE_BLUE_CM = 4.5

# Parametry okna podglądu
VIEWER_WINDOW_WIDTH = 1280
VIEWER_WINDOW_HEIGHT = 960

# Pozycja startowa (kąty w stopniach)
HOME_JOINT_ANGLES = [
    107.69, 359.69, 199.03, 271.45, 358.23, 269.37, 127.60
]

# HOME_JOINT_ANGLES = [
#     53.54, 7.85, 113.27, 275.24, 6.26, 269.13, 348.02-90*3
# ]

# Parametry wieży (metry)
TOWER_X = 0.2
TOWER_Y = 0.3
TOWER_BASE_Z = 0.04
TOWER_APPROACH_OFFSET = 0.05
CUBE_HEIGHT_M = CUBE_SIZE_DEFAULT_CM / 100.0
MAX_TOWER_HEIGHT = 10

# Parametry chwytania (metry)
GRAB_FORWARD_OFFSET = 0.062
GRAB_HEIGHT = 0.05
