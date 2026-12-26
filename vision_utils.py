import cv2
import numpy as np
import config
import vision_config


# ==============================================================================
# PRZETWARZANIE OBRAZU
# ==============================================================================

def get_sobel_edges(frame):
    """Tworzy maskę krawędzi Sobel."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobelx, sobely)
    magnitude = cv2.convertScaleAbs(magnitude)
    _, edges = cv2.threshold(magnitude, vision_config.SOBEL_THRESHOLD, 255, cv2.THRESH_BINARY)
    return edges


def segment_colors(frame):
    """Segmentuje obraz na jednolite regiony kolorystyczne."""
    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks = {}
    for color_name, color_cfg in vision_config.COLOR_RANGES.items():
        mask = cv2.inRange(frame_hsv, color_cfg["hsv_low"], color_cfg["hsv_high"])
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                           (vision_config.MORPH_KERNEL_SIZE, vision_config.MORPH_KERNEL_SIZE))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=vision_config.MORPH_OPEN_ITERATIONS)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=vision_config.MORPH_CLOSE_ITERATIONS)
        masks[color_name] = mask
    return masks


def check_color_uniformity(frame, mask):
    """Sprawdza jednolitość koloru wewnątrz maski."""
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_sampled = cv2.erode(mask, kernel_erode, iterations=vision_config.COLOR_UNIFORMITY_EROSION_ITERATIONS)
    mean, std = cv2.meanStdDev(frame, mask=mask_sampled)
    color_std = np.mean(std)
    is_uniform = color_std < vision_config.COLOR_UNIFORMITY_THRESHOLD
    return is_uniform, color_std


def verify_edges_around(frame, poly_box, edges):
    """Weryfikuje czy wokół prostokąta są krawędzie Sobel."""
    h, w = frame.shape[:2]
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT,
                                              (vision_config.EDGE_VERIFICATION_DISTANCE * 2,
                                               vision_config.EDGE_VERIFICATION_DISTANCE * 2))
    contour_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(contour_mask, [poly_box], -1, 255, -1)
    contour_dilated = cv2.dilate(contour_mask, kernel_dilate, iterations=1)
    ring = cv2.subtract(contour_dilated, contour_mask)

    edge_in_ring = cv2.bitwise_and(edges, edges, mask=ring)
    edge_pixels = cv2.countNonZero(edge_in_ring)
    ring_pixels = cv2.countNonZero(ring)

    if ring_pixels == 0:
        return 0.0

    return edge_pixels / ring_pixels


def check_edge_distance(cx, cy, frame_w, frame_h):
    """Sprawdza odległość od krawędzi obrazu."""
    dist_left = cx
    dist_right = frame_w - cx
    dist_top = cy
    dist_bottom = frame_h - cy
    return min(dist_left, dist_right, dist_top, dist_bottom)


def get_cube_confidence(contour, hull, rect_area, color_std, edge_ratio, aspect_ratio):
    """Oblicza łączną pewność detekcji kostki."""
    area = cv2.contourArea(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area == 0 or rect_area == 0:
        return 0.0

    solidity = area / hull_area
    rectangularity = area / rect_area

    shape_conf = (solidity * 0.5 + rectangularity * 0.5) * 100
    uniformity_conf = max(0, 100 - color_std * 3)
    edge_conf = edge_ratio * 100

    squareness = 1.0 - abs(1.0 - aspect_ratio)
    squareness_conf = squareness * 100

    overall_conf = (shape_conf * 0.4) + (uniformity_conf * 0.25) + (edge_conf * 0.2) + (squareness_conf * 0.15)
    return overall_conf


def create_square_box(rect, force_square=vision_config.FORCE_SQUARE):
    """Tworzy idealny kwadrat z minAreaRect."""
    (cx, cy), (rw, rh), angle = rect
    if force_square:
        side_length = (rw + rh) / 2.0
        rw = side_length
        rh = side_length
    poly_box = np.int32(cv2.boxPoints(((cx, cy), (rw, rh), angle)))
    return poly_box, rw, rh


def classify_color_adaptive(frame, rect_box):
    """Adaptacyjna klasyfikacja koloru - pobiera próbkę ze środka prostokąta."""
    cx = int(np.mean([pt[0] for pt in rect_box]))
    cy = int(np.mean([pt[1] for pt in rect_box]))
    margin = 8
    roi = frame[max(0, cy - margin):cy + margin, max(0, cx - margin):cx + margin]

    if roi.size == 0:
        return "INNY", 0.0

    mean_bgr = np.mean(roi, axis=(0, 1))
    b, g, r = mean_bgr

    hsv_pixel = np.uint8([[[b, g, r]]])
    hsv = cv2.cvtColor(hsv_pixel, cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = hsv

    if 95 <= h <= 135 and s > 80:
        return "NIEBIESKI", 0.9
    if v > 200 and s < 30:
        return "BIALY", 0.9
    if v < 60:
        return "CZARNY", 0.9
    if 60 <= v <= 200 and s < 40:
        return "SZARY", 0.8

    return "INNY", 0.5


# ==============================================================================
# GEOMETRIA I PRZELICZNIKI ROBOTA
# ==============================================================================

def get_real_cube_size(cube):
    """Zwraca rzeczywisty rozmiar klocka w cm na podstawie koloru."""
    if cube['color_name'] == 'NIEBIESKI':
        return config.CUBE_SIZE_BLUE_CM
    return config.CUBE_SIZE_DEFAULT_CM


def calculate_cube_distance(cube, frame_w=config.CAMERA_RESOLUTION[0], frame_h=config.CAMERA_RESOLUTION[1], current_z_m=None):
    """
    Oblicza odległość klocka od środka kamery.
    Uwzględnia dynamiczną zmianę skali piksel->cm w zależności od aktualnej wysokości Z chwytaka.
    Zwraca: (distance_cm, dx_cm_tool, dy_cm_tool)
    """
    # 1. Ustalenie aktualnej wysokości (w cm)
    if current_z_m is None:
        current_z_m = config.Z_HEIGHT_1
    current_height_cm = current_z_m * 100.0

    # 2. Dynamiczna interpolacja skali (cm/piksel) na podstawie Z
    scale_x1 = config.FIELD_OF_VIEW_CM[0] / frame_w
    scale_y1 = config.FIELD_OF_VIEW_CM[1] / frame_h
    scale_x2 = config.FIELD_OF_VIEW_CM_2[0] / frame_w
    scale_y2 = config.FIELD_OF_VIEW_CM_2[1] / frame_h

    z1, z2 = config.Z_HEIGHT_1, config.Z_HEIGHT_2
    t = (current_z_m - z2) / (z1 - z2) if z1 != z2 else 0.0
    t = max(0.0, min(1.0, t))

    current_scale_x = scale_x2 + t * (scale_x1 - scale_x2)
    current_scale_y = scale_y2 + t * (scale_y1 - scale_y2)

    # 3. Przesunięcie w pikselach i cm (układ Tool)
    center_x = frame_w / 2
    center_y = frame_h / 2
    dx_px = center_x  - cube['cx']
    dy_px = center_y - cube['cy']

    dx_tool_cm = dx_px * current_scale_x
    dy_tool_cm = dy_px * current_scale_y

    distance_cm = np.sqrt(dx_tool_cm ** 2 + dy_tool_cm ** 2)

    # 4. Obliczenie kątów (używając aktualnej, dynamicznej wysokości!)
    angle_from_vertical_deg = np.degrees(np.arctan2(distance_cm, current_height_cm))
    angle_x_deg = np.degrees(np.arctan2(dx_tool_cm, current_height_cm))
    angle_y_deg = np.degrees(np.arctan2(dy_tool_cm, current_height_cm))

    return distance_cm, dx_tool_cm, dy_tool_cm, angle_from_vertical_deg, angle_x_deg, angle_y_deg


def add_distance_info(cube, frame, current_z_m=None):
    """Dodaje informacje o odległości i kącie do słownika klocka."""
    h, w = frame.shape[:2]
    distance_cm, dx_tool_cm, dy_tool_cm, angle_v, angle_x, angle_y = calculate_cube_distance(cube, w, h, current_z_m)

    cube['distance_from_center_cm'] = distance_cm
    cube['dx_cm'] = dx_tool_cm
    cube['dy_cm'] = dy_tool_cm
    cube['angle_from_vertical_deg'] = angle_v
    cube['angle_x_deg'] = angle_x
    cube['angle_y_deg'] = angle_y
    cube['real_size_cm'] = get_real_cube_size(cube)
    return cube


def enhance_lighting(frame):
    """
    Adaptacyjne wyrównanie histogramu na kanale V (jasność).
    Poprawia kontrast w cieniach i prześwietleniach.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # CLAHE - Contrast Limited Adaptive Histogram Equalization
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v_enhanced = clahe.apply(v)

    hsv_enhanced = cv2.merge([h, s, v_enhanced])
    return cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2BGR)