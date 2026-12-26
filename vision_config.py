import numpy as np
import config

# Filtry rozmiaru
MIN_BLOB_AREA = 2000
MAX_BLOB_AREA_RATIO = 0.25
MIN_EDGE_LENGTH = 50
MAX_EDGE_LENGTH = 200

# ETAP 1: Luźne filtry orientacyjne
STAGE1_MIN_ASPECT_RATIO = 0.6
STAGE1_MAX_ASPECT_RATIO = 2.0
STAGE1_MIN_SOLIDITY = 0.55
STAGE1_MIN_RECTANGULARITY = 0.5

# ETAP 2: Ścisłe filtry końcowe
STAGE2_MIN_ASPECT_RATIO = 0.75
STAGE2_MAX_ASPECT_RATIO = 1.2
STAGE2_MIN_SOLIDITY = 0.65
STAGE2_MIN_RECTANGULARITY = 0.6
STAGE2_MIN_CONFIDENCE = 60.0

# Segmentacja koloru (HSV)
COLOR_RANGES = {
    "NIEBIESKI": {"hsv_low": np.array([105, 100, 50]), "hsv_high": np.array([135, 255, 255])},
    "BIALY": {"hsv_low": np.array([0, 0, 200]), "hsv_high": np.array([180, 30, 255])},
    "CZARNY": {"hsv_low": np.array([0, 0, 0]), "hsv_high": np.array([180, 255, 60])},
    "SZARY": {"hsv_low": np.array([0, 0, 45]), "hsv_high": np.array([180, 50, 170])},
}

# Jednolitość koloru
COLOR_UNIFORMITY_THRESHOLD = 30
COLOR_UNIFORMITY_EROSION_ITERATIONS = 1

# Weryfikacja krawędzi
EDGE_VERIFICATION_ENABLED = True
EDGE_VERIFICATION_THRESHOLD = 0.12
EDGE_VERIFICATION_DISTANCE = 12
SOBEL_THRESHOLD = 50

# Filtr odległości od krawędzi obrazu
EDGE_MARGIN_ENABLED = True
EDGE_MARGIN_PIXELS = 40

# Morfologia (operacje na maskach kolorów)
MORPH_OPEN_ITERATIONS = 2
MORPH_CLOSE_ITERATIONS = 3
MORPH_KERNEL_SIZE = 5

# Idealny kwadrat i aproksymacja
FORCE_SQUARE = True
APPROX_EPSILON = 0.0

# Tryb śledzenia
LOCKED_IN_SEARCH_RADIUS_RATIO = 0.4
LOCKED_IN_FALLBACK_SIZE_PX = 70