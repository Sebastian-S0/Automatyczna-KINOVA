import cv2
import time
import threading
import numpy as np
import config
from cube_detector import get_cubes_data, detect_locked_in_cube

WINDOW_NAME = "Kinova Gen3 Camera - PODGLAD"


# ==============================================================================
# FUNKCJE RYSUJĄCE
# ==============================================================================

def draw_vision_overlay(frame, cubes, locked_cube=None):
    """
    Rysuje elementy wizyjne na podanej ramce.
    Modyfikuje obraz w miejscu (in-place) dla wydajności.
    """
    output = frame

    # Rysowanie wykrytych klocków
    for i, cube in enumerate(cubes):
        poly_box = cube["poly_box"]
        cx, cy = cube["cx"], cube["cy"]
        color_name = cube["color_name"]
        confidence = cube["confidence"]
        angle = cube["angle"]
        box_color = cube["box_color"]

        distance_cm = cube.get('distance_from_center_cm', 0)
        angle_from_vertical = cube.get('angle_from_vertical_deg', 0)
        real_size_cm = cube.get('real_size_cm', 5.5)

        cv2.drawContours(output, [poly_box], 0, box_color, 2)
        cv2.circle(output, (cx, cy), 4, (0, 0, 255), -1)

        label = f"#{i + 1} {color_name}"
        cv2.putText(output, label, (cx - 40, cy - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        info1 = f"{angle:+.0f}° | {confidence:.0f}% | {real_size_cm:.1f}cm"
        cv2.putText(output, info1, (cx - 55, cy + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

        info2 = f"D:{distance_cm:.1f}cm A:{angle_from_vertical:.1f}°"
        cv2.putText(output, info2, (cx - 55, cy + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

    # Rysowanie LOCKED-IN (jeśli aktywny)
    if locked_cube is not None:
        cc = locked_cube
        poly_box = cc.get('poly_box')
        if poly_box is not None:
            cv2.drawContours(output, [poly_box], 0, (0, 255, 0), 3)
            cv2.putText(output, "LOCKED-IN", (cc['cx'] - 50, cc['cy'] - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.circle(output, (cc['cx'], cc['cy']), 5, (0, 255, 0), -1)

        h, w = output.shape[:2]
        center_x, center_y = w // 2, h // 2
        cv2.line(output, (center_x - 15, center_y), (center_x + 15, center_y), (0, 255, 0), 2)
        cv2.line(output, (center_x, center_y - 15), (center_x, center_y + 15), (0, 255, 0), 2)

    # Rysowanie statystyk


    detected_text = f"Klocki: {len(cubes)}"
    cv2.putText(output, detected_text, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    if cubes:
        colors_found = sorted(set(c['color_name'] for c in cubes))
        colors_text = f"Kolory: {', '.join(colors_found)}"
    else:
        colors_text = "Kolory: brak"

    cv2.putText(output, colors_text, (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    return output


def process_image_simple(frame):
    """Zwraca obraz z nałożonymi krawędziami Canny (tryb podglądu prostego)."""
    if frame is None:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    edges_color = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return np.hstack([frame, edges_color])


# ==============================================================================
# KLASY OBSŁUGI KAMERY I PODGLĄDU
# ==============================================================================

class ThreadedCamera:
    """Wątek pobierający klatki z kamery w tle."""

    def __init__(self, rtsp_url):
        self.rtsp_url = rtsp_url
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.connected = False

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        print(f"Łączenie z kamerą: {self.rtsp_url}")
        self.cap = cv2.VideoCapture(self.rtsp_url)

        if not self.cap.isOpened():
            print("Nie udało się otworzyć kamery.")
            self.running = False
            return

        self.connected = True
        print("Kamera połączona pomyślnie.")

        while self.running:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self.lock:
                    self.frame = frame
            else:
                print("Utracono połączenie z kamerą, próba reconnect...")
                self.cap.release()
                self.cap = None
                self.connected = False
                time.sleep(1.0)

                self.cap = cv2.VideoCapture(self.rtsp_url)
                if self.cap.isOpened():
                    self.connected = True
                    print("Połączono ponownie.")
                else:
                    self.cap = None

    def get_frame(self):
        with self.lock:
            return self.frame

    def is_connected(self):
        return self.connected

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=3)
        if self.cap:
            self.cap.release()
            self.cap = None


class CameraViewer:
    """Podgląd kamery w osobnym wątku z obsługą trybów i debug."""

    def __init__(self):
        rtsp_url = f"rtsp://{config.ROBOT_IP}:{config.PORT_RTSP}/{config.RTSP_STREAM_NAME}"
        self.cam = ThreadedCamera(rtsp_url)
        self.running = False
        self.thread = None
        self.latest_cubes = []
        self.latest_frame = None

        self.last_locked_in_cube = None
        self.locked_in_active = False

        self.frame_counter = 0
        self.LOCKED_IN_UPDATE_INTERVAL = 10

        self.advanced_mode = True
        self.debug_mode = False
        self.show_debug_overlay = True
        self.show_locked_in = True
        self.reset_requested = False

    def start(self):
        self.running = True
        self.cam.start()
        self.thread = threading.Thread(target=self._view_loop, daemon=True)
        self.thread.start()
        print("Podgląd kamery uruchomiony w tle.")
        print("   Sterowanie oknem: 'q'=zamknij, 'd'=tryb, 'p'=debug, 'o'=nakładka, 's'=zapisz, 'c'=locked-in")

    def set_locked_in_cube(self, cube):
        self.last_locked_in_cube = cube
        self.locked_in_active = True

    def reset_locked_in(self):
        self.locked_in_active = False
        self.last_locked_in_cube = None

    def _update_locked_in_cube(self, frame):
        if frame is None:
            return
        self.last_locked_in_cube = detect_locked_in_cube(frame, debug=False)

    def _view_loop(self):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, config.VIEWER_WINDOW_WIDTH, config.VIEWER_WINDOW_HEIGHT)

        wait_count = 0
        while self.running and not self.cam.is_connected():
            time.sleep(0.1)
            wait_count += 1
            if wait_count > 100:
                print("Timeout oczekiwania na kamerę.")
                break

        if not self.cam.is_connected():
            print("Kamera nie połączona. Zamykam podgląd.")
            self.running = False
            cv2.destroyAllWindows()
            return

        while self.running:
            frame = self.cam.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            self.latest_frame = frame
            h, w = frame.shape[:2]
            self.frame_counter += 1

            # Automatyczna aktualizacja LOCKED-IN (tylko gdy aktywny)
            if (self.advanced_mode and self.show_locked_in and
                    self.locked_in_active and self.frame_counter % self.LOCKED_IN_UPDATE_INTERVAL == 0):
                self._update_locked_in_cube(frame)

            # Pipeline renderowania
            if self.advanced_mode:
                cubes = get_cubes_data(frame, debug=self.debug_mode)
                self.latest_cubes = cubes

                processed = frame.copy()
                draw_vision_overlay(processed, cubes, self.last_locked_in_cube if self.show_locked_in else None)

                if self.show_debug_overlay and self.show_locked_in and self.locked_in_active:
                    cv2.putText(processed, "LOCKED-IN: ON", (10, h - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            else:
                self.latest_cubes = []
                processed = process_image_simple(frame)
                if self.show_debug_overlay:
                    cv2.putText(processed, "MODE: SIMPLE (edges)", (10, h - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow(WINDOW_NAME, processed)
            key = cv2.waitKey(1) & 0xFF

            # Obsługa klawiszy
            if key == ord('q'):
                print("\nZamykanie podglądu...")
                self.running = False
            elif key == ord('d'):
                self.advanced_mode = not self.advanced_mode
                mode = "ZAAWANSOWANY" if self.advanced_mode else "PROSTY (krawędzie)"
                print(f"\nTryb zmieniony na: {mode}")
            elif key == ord('p'):
                self.debug_mode = not self.debug_mode
                state = "ON" if self.debug_mode else "OFF"
                print(f"\nTryb DEBUG w konsoli: {state}")
            elif key == ord('o'):
                self.show_debug_overlay = not self.show_debug_overlay
                state = "ON" if self.show_debug_overlay else "OFF"
                print(f"\nNakładka na obrazie: {state}")
            elif key == ord('c'):
                self.show_locked_in = not self.show_locked_in
                state = "ON" if self.show_locked_in else "OFF"
                print(f"\nWyświetlanie Locked-in: {state}")
                if not self.show_locked_in:
                    self.last_locked_in_cube = None
            elif key == ord('s'):
                timestamp = int(time.time())
                try:
                    cv2.imwrite(f"kinova_capture_{timestamp}.jpg", frame)
                    cv2.imwrite(f"kinova_processed_{timestamp}.jpg", processed)
                    print(f"\nZapisano klatki. Wykryto klocków: {len(self.latest_cubes)}")
                except Exception as e:
                    print(f"\nBłąd zapisu zdjęcia: {e}")
            elif key == ord('r'):
                self.reset_requested = True
                print("\n[RESET] Zażądano resetu programu...")

        cv2.destroyAllWindows()

    def get_latest_cubes(self):
        return self.latest_cubes

    def get_latest_frame(self):
        return self.latest_frame

    def get_frame_size(self):
        if self.latest_frame is not None:
            h, w = self.latest_frame.shape[:2]
            return w, h
        return 640, 480

    def set_advanced_mode(self, enabled):
        self.advanced_mode = enabled

    def set_debug_mode(self, enabled):
        self.debug_mode = enabled

    def stop(self):
        self.running = False
        self.cam.stop()
        if self.thread:
            self.thread.join(timeout=3)