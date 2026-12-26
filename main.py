from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
import robot_session
import robot_motion
import robot_gripper
import robot_vision
import cube_detector
import config
import time


def main():
    print("Inicjalizacja systemu...")
    time.sleep(2)

    transport, router, session_manager = robot_session.create_session()

    try:
        base = BaseClient(router)
        print("Nawiązano połączenie z robotem.")

        viewer = robot_vision.CameraViewer()
        viewer.start()
        time.sleep(2.0)

        # GŁÓWNA PĘTLA PROGRAMU (Umożliwia wielokrotne resetowanie)
        while True:
            print("\n" + "=" * 50)
            print("ROZPOCZYNAM NOWY CYKL (Budowanie wieży)")
            print("=" * 50)

            # 1. Reset zmiennych i powrót do HOME przed startem
            cube_count = 0
            current_tower_height_m = 0.02
            print("Ruch do pozycji startowej (HOME)...")
            robot_motion.move_to_home_position(base)
            time.sleep(2.0)

            # 2. Pętla budowania wieży
            while cube_count < config.MAX_TOWER_HEIGHT:
                # Sprawdzenie czy użytkownik nie zażądał resetu
                if viewer.reset_requested:
                    print("\n[RESET] Przerwano bieżący cykl na żądanie użytkownika.")
                    viewer.reset_requested = False
                    break

                print(f"\nIteracja {cube_count + 1}. Obecna wysokość wieży: {current_tower_height_m * 100:.1f} cm")

                print("Skanowanie otoczenia w poszukiwaniu klocków...")
                cubes = []
                for i in range(30):
                    if viewer.reset_requested: break
                    time.sleep(0.5)
                    cubes = viewer.get_latest_cubes()
                    if len(cubes) >= 1:
                        print(f"Wykryto {len(cubes)} klockow.")
                        break

                if viewer.reset_requested:
                    viewer.reset_requested = False
                    break

                if not cubes:
                    print("Nie wykryto klockow. Przerywam cykl.")
                    break

                print("Analiza i wybor najlepszego klocka...")
                best_cube = cube_detector.select_best_cube(cubes)

                if best_cube is None:
                    print("Nie znaleziono klocka spelniajacego kryteria. Przerywam cykl.")
                    break

                print(
                    f"Wybrano klocek: {best_cube['color_name']} (pewnosc: {best_cube['confidence']:.1f}%, odleglosc: {best_cube['distance_from_center_cm']:.1f} cm)")

                print("Precyzyjne centrowanie nad klockiem...")
                success, final_cube = robot_motion.center_on_cube(
                    base, best_cube, approach_height=0.25, max_corrections=4,
                    tolerance_cm=0.5, angle_tolerance_deg=5.0, stabilization_time=0.5,
                    get_frame_fn=viewer.get_latest_frame, set_locked_in_fn=viewer.set_locked_in_cube, debug=False
                )

                if viewer.reset_requested:
                    viewer.reset_requested = False
                    break

                if not success or final_cube is None:
                    print("Nie udalo sie wycentrowac klocka. Przerywam cykl.")
                    break

                print(
                    f"Centrowanie zakonczone (dx: {final_cube['dx_cm']:+.2f} cm, dy: {final_cube['dy_cm']:+.2f} cm, kat: {final_cube['angle']:+.1f} stopni)")

                print("Chwytanie klocka...")
                grab_success = robot_motion.grab_cube(base, final_cube['color_name'])

                if viewer.reset_requested:
                    viewer.reset_requested = False
                    break

                if not grab_success:
                    print("Chwytanie nie powiodlo sie. Przerywam cykl.")
                    break

                print(f"Odkladanie klocka nr {cube_count + 1} na wiezy...")
                if final_cube['color_name'] == 'NIEBIESKI':
                    held_cube_height_m = config.CUBE_SIZE_BLUE_CM / 100.0
                else:
                    held_cube_height_m = config.CUBE_SIZE_DEFAULT_CM / 100.0

                place_success = robot_motion.place_on_tower(base, current_tower_height_m)

                if viewer.reset_requested:
                    viewer.reset_requested = False
                    break

                if not place_success:
                    print("Odkladanie klocka nie powiodlo sie. Przerywam cykl.")
                    break

                current_tower_height_m += held_cube_height_m
                cube_count += 1
                print(f"Klocek nr {cube_count} umieszczony. Nowa wysokość wieży: {current_tower_height_m * 100:.1f} cm")

                viewer.reset_locked_in()
                print("Powrot do pozycji startowej...")
                robot_motion.move_to_home_position(base)
                time.sleep(1.0)

            # 3. Zakończenie cyklu (sukces, błąd lub reset)
            print("\n" + "=" * 50)
            print("CYKL ZAKOŃCZONY.")
            print("Czekam na polecenie: 'r' (RESET - nowy cykl) lub 'q' (WYJŚCIE).")
            print("=" * 50)

            robot_motion.move_to_home_position(base)
            viewer.reset_requested = False

            # 4. Oczekiwanie na decyzję użytkownika
            while True:
                if not viewer.running:
                    print("Zamykanie programu...")
                    return

                if viewer.reset_requested:
                    viewer.reset_requested = False
                    print("\n[RESET] Rozpoczynam nowy cykl...")
                    break

                time.sleep(0.1)

    except Exception as e:
        print(f"\nBlad podczas wykonania programu: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nZamykanie sesji z robotem...")
        robot_session.close_session(transport, session_manager)
        print("Sesja zamknieta.")


if __name__ == "__main__":
    main()