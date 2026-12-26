import cv2
import numpy as np
import config
import vision_config
from vision_utils import (
    segment_colors,
    get_sobel_edges,
    check_edge_distance,
    check_color_uniformity,
    verify_edges_around,
    get_cube_confidence,
    create_square_box,
    classify_color_adaptive,
    get_real_cube_size,
    add_distance_info,
    enhance_lighting,
    calculate_cube_distance
)

def detect_cubes(frame, debug=False, current_z_m=None):
    """
    Dwuetapowa detekcja kostek.
    Etap 1: Luźne filtry na surowym konturze.
    Etap 2: Ścisłe filtry na dopasowanym obrysie.
    """
    frame = enhance_lighting(frame)
    h, w = frame.shape[:2]
    frame_area = h * w
    color_masks = segment_colors(frame)
    edges = get_sobel_edges(frame) if vision_config.EDGE_VERIFICATION_ENABLED else None

    if debug:
        print(f"\n{'=' * 60}")
        print("=== DWUETAPOWA DETEKCJA KOSTEK ===")
        print(f"Rozmiar obrazu: {w}x{h}")
        print(f"{'=' * 60}")

    candidates = []
    seen_centers = []

    for color_name, mask in color_masks.items():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if debug:
            print(f"\n--- Kolor: {color_name} ({len(contours)} konturow) ---")

        for idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)

            if debug:
                print(f"\n  [{color_name}#{idx}] area={area:.0f} ({area / frame_area * 100:.1f}%)")

            if area < vision_config.MIN_BLOB_AREA:
                if debug: print("    Odrzucono: za maly")
                continue
            if area > frame_area * vision_config.MAX_BLOB_AREA_RATIO:
                if debug: print("    Odrzucono: za duzy")
                continue

            epsilon = vision_config.APPROX_EPSILON * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)

            rect = cv2.minAreaRect(approx)
            (cx, cy), (rw, rh), raw_angle = rect

            if rw <= 0 or rh <= 0:
                if debug: print("    Odrzucono: zerowe wymiary")
                continue

            rect_area = rw * rh
            hull = cv2.convexHull(approx)
            hull_area = cv2.contourArea(hull)

            aspect_ratio = min(rw, rh) / max(rw, rh)
            solidity = area / hull_area if hull_area > 0 else 0
            rectangularity = area / rect_area if rect_area > 0 else 0

            if debug:
                print("    [ETAP 1 - Orientacyjny]")
                print(f"     AR={aspect_ratio:.2f} [{vision_config.STAGE1_MIN_ASPECT_RATIO}-{vision_config.STAGE1_MAX_ASPECT_RATIO}]")
                print(f"     Solid={solidity:.2f} [min: {vision_config.STAGE1_MIN_SOLIDITY}]")
                print(f"     Rect={rectangularity:.2f} [min: {vision_config.STAGE1_MIN_RECTANGULARITY}]")

            if not (vision_config.STAGE1_MIN_ASPECT_RATIO <= aspect_ratio <= vision_config.STAGE1_MAX_ASPECT_RATIO):
                if debug: print("    Odrzucono: zly aspect ratio")
                continue
            if solidity < vision_config.STAGE1_MIN_SOLIDITY:
                if debug: print("    Odrzucono: za niska solidnosc")
                continue
            if rectangularity < vision_config.STAGE1_MIN_RECTANGULARITY:
                if debug: print("    Odrzucono: za niska prostokatnosc")
                continue

            if debug: print("    Przeszedl etap 1")

            if debug: print("\n    [ETAP 2 - Scisly]")

            if vision_config.EDGE_MARGIN_ENABLED:
                edge_dist = check_edge_distance(cx, cy, w, h)
                if debug: print(f"     Odleglosc od krawedzi: {edge_dist:.0f}px [min: {vision_config.EDGE_MARGIN_PIXELS}]")
                if edge_dist < vision_config.EDGE_MARGIN_PIXELS:
                    if debug: print("    Odrzucono: zbyt blisko krawedzi obrazu")
                    continue

            poly_box = np.int32(cv2.boxPoints(rect))
            rect_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(rect_mask, [poly_box], -1, 255, -1)

            is_uniform, color_std = check_color_uniformity(frame, rect_mask)

            if debug: print(f"    Jednolitosc: std={color_std:.1f} [max: {vision_config.COLOR_UNIFORMITY_THRESHOLD}]")

            if not (vision_config.STAGE2_MIN_ASPECT_RATIO <= aspect_ratio <= vision_config.STAGE2_MAX_ASPECT_RATIO):
                if debug: print("    Odrzucono: zly aspect ratio (etap 2)")
                continue
            if solidity < vision_config.STAGE2_MIN_SOLIDITY:
                if debug: print("    Odrzucono: za niska solidnosc (etap 2)")
                continue
            if rectangularity < vision_config.STAGE2_MIN_RECTANGULARITY:
                if debug: print("    Odrzucono: za niska prostokatnosc (etap 2)")
                continue

            edge_ratio = 0.0
            if vision_config.EDGE_VERIFICATION_ENABLED and edges is not None:
                edge_ratio = verify_edges_around(frame, poly_box, edges)
                if debug: print(f"    Krawedzie wokolo: {edge_ratio:.2f} [min: {vision_config.EDGE_VERIFICATION_THRESHOLD}]")
                if edge_ratio < vision_config.EDGE_VERIFICATION_THRESHOLD:
                    if debug: print("    Odrzucono: za malo krawedzi wokolo")
                    continue

            center_dist = min([np.hypot(cx - sc[0], cy - sc[1]) for sc in seen_centers], default=999)
            if debug: print(f"     Odleglosc od najblizszego: {center_dist:.0f}px")

            if center_dist < 30:
                if debug: print("    Odrzucono: duplikat")
                continue
            seen_centers.append((cx, cy))

            overall_conf = get_cube_confidence(approx, hull, rect_area, color_std, edge_ratio, aspect_ratio)

            if color_std >= vision_config.COLOR_UNIFORMITY_THRESHOLD:
                overall_conf *= 0.9
                if debug: print(f"    Ostrzezenie: kolor niejednolity (std={color_std:.1f}) -> pewnosc -10%")

            if debug: print(f"    Pewnosc koncowa: {overall_conf:.1f}% [min: {vision_config.STAGE2_MIN_CONFIDENCE}]")

            if overall_conf < vision_config.STAGE2_MIN_CONFIDENCE:
                if debug: print("    Odrzucono: za niska pewnosc koncowa")
                continue

            if rw < rh:
                raw_angle += 90
            normalized_angle = ((raw_angle + 45) % 90) - 45

            square_poly_box, square_rw, square_rh = create_square_box(rect)

            if debug:
                print(f"    Kwadrat: {square_rw:.0f}x{square_rh:.0f}px, kat={normalized_angle:+.0f} stopni")
                print("    ZAAKCEPTOWANY (ETAP 2)")

            if color_name == "NIEBIESKI":
                box_color = (255, 0, 0)
            elif color_name == "CZARNY":
                box_color = (80, 80, 80)
            elif color_name == "BIALY":
                box_color = (200, 200, 200)
            elif color_name == "SZARY":
                box_color = (128, 128, 128)
            else:
                box_color = (0, 255, 255)

            cube = {
                "hull": hull,
                "contour": approx,
                "area": area,
                "cx": int(cx),
                "cy": int(cy),
                "color_name": color_name,
                "box_color": box_color,
                "confidence": overall_conf,
                "angle": normalized_angle,
                "rect": rect,
                "poly_box": square_poly_box,
                "color_std": color_std,
                "edge_ratio": edge_ratio,
                "rw": square_rw,
                "rh": square_rh,
            }

            cube = add_distance_info(cube, frame, current_z_m=current_z_m)
            candidates.append(cube)

    if debug:
        print(f"\n{'=' * 60}")
        print(f"KANDYDATOW: {len(candidates)}")
        print(f"{'=' * 60}\n")

    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    return candidates


def select_best_cube(cubes):
    """
    Wybiera najlepszy klocek do podniesienia.
    Priorytet: wieksze klocki (area) + wieksza pewnosc (confidence).
    """
    if not cubes:
        return None
    sorted_by_area = sorted(cubes, key=lambda c: c['area'], reverse=True)
    max_area = sorted_by_area[0]['area']
    large_cubes = [c for c in sorted_by_area if c['area'] > max_area * 0.8]
    best_cube = max(large_cubes, key=lambda c: c['confidence'])
    return best_cube


def get_cubes_data(frame, debug=False, current_z_m=None):
    """
    Zwraca tylko dane o wykrytych klockach (bez rysowania).
    """
    if frame is None:
        return []
    cubes = detect_cubes(frame, debug=debug, current_z_m=current_z_m)
    for cube in cubes:
        if 'distance_from_center_cm' not in cube:
            add_distance_info(cube, frame, current_z_m=current_z_m)
    return cubes


def detect_locked_in_cube(frame, current_z_m=None, debug=False):
    """
    Detekcja kwadratu w centrum poprzez bezpośrednią analizę konturów krawędzi.
    Lepsze dopasowanie do widocznych krawędzi kostki.
    """
    h, w = frame.shape[:2]
    center_x = w // 2
    center_y = h // 2
    search_radius = vision_config.LOCKED_IN_SEARCH_RADIUS_RATIO * min(w, h)

    if debug:
        print(f"\nLOCKED-IN: szukam kwadratu w centrum (promien={search_radius:.0f}px)")

    # Konwersja do skali szarości
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Delikatne rozmycie i detekcja krawędzi Canny
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 100, 200)

    # Maska centrująca
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (center_x, center_y), int(search_radius), 255, -1)
    edges_masked = cv2.bitwise_and(edges, mask)

    # Bardzo delikatne operacje morfologiczne - tylko łączenie przerwanych krawędzi
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges_closed = cv2.morphologyEx(edges_masked, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Znajdowanie wszystkich konturów
    contours, _ = cv2.findContours(edges_closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if debug:
        print(f"   Znaleziono {len(contours)} konturow")

    candidates = []

    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)

        # Filtrowanie po powierzchni
        if area < 200 or area > (w * h * 0.4):
            continue

        # Aproksymacja konturu - szukamy wielokątów
        epsilon = 0.03 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Szukamy konturów z 4-6 wierzchołkami (kwadraty z lekkim zaokrągleniem)
        if len(approx) < 4 or len(approx) > 6:
            continue

        # Dopasowanie prostokąta
        rect = cv2.minAreaRect(approx)
        (cx, cy), (rw, rh), angle = rect

        if rw <= 0 or rh <= 0:
            continue

        # Odległość od centrum
        dx_px = cx - center_x
        dy_px = cy - center_y
        distance_px = np.hypot(dx_px, dy_px)

        # Pomijaj zbyt daleko od centrum
        if distance_px > search_radius * 0.7:
            continue

        # Normalizacja kąta
        if rw < rh:
            angle += 90
        normalized_angle = ((angle + 45) % 90) - 45

        # Parametry kształtu
        aspect_ratio = min(rw, rh) / max(rw, rh)
        rect_area = rw * rh
        rectangularity = area / rect_area if rect_area > 0 else 0

        # Wypukłość
        hull = cv2.convexHull(approx)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0

        # Ocena na podstawie liczby wierzchołków
        vertex_score = 1.0 if len(approx) == 4 else (0.7 if len(approx) == 5 else 0.5)

        # System punktacji - priorytet na kształt i odległość
        distance_score = distance_px / search_radius
        angle_score = abs(normalized_angle) / 45.0
        shape_score = 1.0 - ((aspect_ratio + rectangularity + convexity) / 3.0)
        vertex_penalty = 1.0 - vertex_score

        # Wagi: odległość 35%, kąt 15%, kształt 35%, wierzchołki 15%
        score = (distance_score * 0.35) + \
                (angle_score * 0.15) + \
                (shape_score * 0.35) + \
                (vertex_penalty * 0.15)

        poly_box = np.int32(cv2.boxPoints(rect))
        color_name, _ = classify_color_adaptive(frame, poly_box)

        if color_name == "NIEBIESKI":
            box_color = (255, 0, 0)
        elif color_name == "CZARNY":
            box_color = (80, 80, 80)
        elif color_name == "BIALY":
            box_color = (200, 200, 200)
        elif color_name == "SZARY":
            box_color = (128, 128, 128)
        else:
            box_color = (0, 255, 255)

        distance_cm, dx_tool_cm, dy_tool_cm, angle_v, angle_x, angle_y = \
            calculate_cube_distance({'cx': cx, 'cy': cy}, w, h, current_z_m)

        cube = {
            "hull": hull,
            "contour": approx,
            "area": area,
            "cx": int(cx),
            "cy": int(cy),
            "color_name": color_name,
            "box_color": box_color,
            "confidence": (1.0 - score) * 100,
            "angle": normalized_angle,
            "rect": rect,
            "poly_box": poly_box,
            "color_std": 0.0,
            "edge_ratio": 0.0,
            "rw": rw,
            "rh": rh,
            "distance_from_center_cm": distance_cm,
            "dx_cm": dx_tool_cm,
            "dy_cm": dy_tool_cm,
            "angle_from_vertical_deg": angle_v,
            "real_size_cm": get_real_cube_size({"color_name": color_name}),
            "detection_mode": "locked-in",
            "num_vertices": len(approx)
        }

        candidates.append({
            'cube': cube,
            'score': score,
            'distance_px': distance_px
        })

        if debug:
            print(f"   [{i}] {color_name}: area={area:.0f}, vertices={len(approx)}, "
                  f"dist={distance_px:.0f}px, angle={normalized_angle:.1f}, "
                  f"AR={aspect_ratio:.2f}, score={score:.3f}")

    if candidates:
        best = min(candidates, key=lambda x: x['score'])
        if debug:
            print(f"   >>> Wybrano: {best['cube']['color_name']} "
                  f"(score={best['score']:.3f}, dist={best['distance_px']:.0f}px, "
                  f"vertices={best['cube']['num_vertices']})")
        return best['cube']
    else:
        # Fallback
        if debug:
            print("   Brak konturow - wymuszam kwadrat w centrum")

        rect = ((center_x, center_y), (vision_config.LOCKED_IN_FALLBACK_SIZE_PX,
                                       vision_config.LOCKED_IN_FALLBACK_SIZE_PX), 0.0)
        poly_box = np.int32(cv2.boxPoints(rect))
        color_name, _ = classify_color_adaptive(frame, poly_box)

        if color_name == "NIEBIESKI":
            box_color = (255, 0, 0)
        elif color_name == "CZARNY":
            box_color = (80, 80, 80)
        elif color_name == "BIALY":
            box_color = (200, 200, 200)
        elif color_name == "SZARY":
            box_color = (128, 128, 128)
        else:
            box_color = (0, 255, 255)

        return {
            "hull": None,
            "contour": None,
            "area": vision_config.LOCKED_IN_FALLBACK_SIZE_PX ** 2,
            "cx": center_x,
            "cy": center_y,
            "color_name": color_name,
            "box_color": box_color,
            "confidence": 30.0,
            "angle": 0.0,
            "rect": rect,
            "poly_box": poly_box,
            "color_std": 0.0,
            "edge_ratio": 0.0,
            "rw": vision_config.LOCKED_IN_FALLBACK_SIZE_PX,
            "rh": vision_config.LOCKED_IN_FALLBACK_SIZE_PX,
            "distance_from_center_cm": 0.0,
            "dx_cm": 0.0,
            "dy_cm": 0.0,
            "angle_from_vertical_deg": 0.0,
            "real_size_cm": get_real_cube_size({"color_name": color_name}),
            "detection_mode": "locked_in_forced",
            "num_vertices": 4
        }