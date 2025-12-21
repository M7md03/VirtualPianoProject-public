"""
Camera Calibration Test Script
==============================
Captures frames from Android camera and runs calibration.
Press 'c' to capture and calibrate, 'q' to quit.
"""

import cv2
import numpy as np
from android_camera import AndroidCamera

from ip_core.calibration import (
    detect_paper_and_piano,
    flatten_piano,
    refine_piano_crop,
    iterative_tilt_correction,
    crop_to_content,
    order_points,
    edge_detection_sobel,
    find_vertical_separators,
    segment_keys_from_separators,
    regularize_separators,
    refine_separators,
    detect_black_keys,
    refine_black_key_positions,
)


EXPECTED_WHITE_KEYS = 8  # C D E F G A B C (one octave)


def draw_detected_quadrilateral(image, corners, color):
    """Draw quadrilateral on image."""
    overlay = image.copy()
    pts = order_points(corners)
    for i in range(4):
        p1 = tuple(pts[i].astype(int))
        p2 = tuple(pts[(i + 1) % 4].astype(int))
        cv2.line(overlay, p1, p2, color, 2)
    return overlay


def calibrate_frame(img):
    """Run full calibration on a captured frame."""
    print("\n" + "="*50)
    print("  Running Calibration...")
    print("="*50 + "\n")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Detect paper and piano
    try:
        paper_corners, piano_corners = detect_paper_and_piano(gray)
        print("[OK] Detected paper and piano")
    except Exception as e:
        print(f"[ERROR] Failed to detect paper/piano: {e}")
        return None

    overlay = draw_detected_quadrilateral(img, paper_corners, (0, 165, 255))
    overlay = draw_detected_quadrilateral(overlay, piano_corners, (0, 255, 0))

    # 2. Flatten piano
    try:
        flat = flatten_piano(img, piano_corners)
        print(f"[INFO] Initial flatten: {flat.shape}")
    except Exception as e:
        print(f"[ERROR] Failed to flatten: {e}")
        return overlay

    # 3. Refine crop
    flat = refine_piano_crop(flat)
    print(f"[INFO] After crop: {flat.shape}")

    # 4. Iterative tilt correction
    print("[INFO] Starting tilt correction...")
    flat = iterative_tilt_correction(flat, max_iterations=5, angle_threshold=0.5)
    
    # 5. Crop to content
    flat = crop_to_content(flat, border_margin=3)
    print(f"[INFO] Final size: {flat.shape}")

    # 6. Edge detection
    flat_gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    edges = edge_detection_sobel(flat_gray)

    # 7. Binary threshold
    thresh_level = max(35, int(np.percentile(edges, 85)))
    _, edges_bin = cv2.threshold(edges, thresh_level, 255, cv2.THRESH_BINARY)

    # 8. Morphology
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 31))
    edges_connected = cv2.morphologyEx(edges_bin, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    edges_connected = cv2.erode(edges_connected, kernel_erode, iterations=1)

    # 9. Detect separators
    print("[INFO] Detecting key separators...")
    xs_raw = find_vertical_separators(edges_connected, gray_image=flat_gray, expected_keys=EXPECTED_WHITE_KEYS)
    xs = regularize_separators(xs_raw, flat.shape[1], expected_white_keys=EXPECTED_WHITE_KEYS)
    xs = refine_separators(xs, edges_connected, flat_gray)
    print(f"[INFO] Separators: {len(xs)} positions")

    # 10. Segment keys
    keys = segment_keys_from_separators(xs, flat.shape, expected_white_keys=EXPECTED_WHITE_KEYS)
    print(f"[OK] Segmented {len(keys)} white keys")

    # 11. Detect black keys
    black_keys = detect_black_keys(flat_gray, keys)
    black_keys = refine_black_key_positions(flat_gray, black_keys)
    print(f"[OK] Detected {len(black_keys)} black keys")

    # Draw results
    result = flat.copy()
    for (x, y, w, h) in keys:
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
    for (x, y, w, h) in black_keys:
        cv2.rectangle(result, (x, y), (x + w, y + h), (255, 0, 255), 2)

    # Save calibration
    np.savez(
        "piano_calibration.npz",
        piano=order_points(piano_corners),
        paper=order_points(paper_corners),
        white_keys=np.array(keys),
        black_keys=np.array(black_keys),
    )
    print("\n[OK] Calibration saved to piano_calibration.npz")

    return overlay, result


def main():
    print("="*50)
    print("  Camera Calibration Test")
    print("="*50)
    print("\nControls:")
    print("  'c' - Capture and calibrate")
    print("  's' - Save current frame")
    print("  'q' - Quit")
    print("\nMake sure ./start_camera.sh is running!\n")

    try:
        cam = AndroidCamera(device="/dev/video2")
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        print("\nMake sure ./start_camera.sh is running first!")
        return

    save_count = 0
    SCALE = 0.5  # Scale factor for preview and processing

    while True:
        frame = cam.read()
        if frame is None:
            print("[WARN] No frame received")
            continue

        # Scale down frame to 50%
        frame = cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)

        # Show live preview
        display = frame.copy()
        cv2.putText(display, "Press 'c' to calibrate, 'q' to quit", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Camera Preview", display)

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"captured_frame_{save_count:04d}.png"
            cv2.imwrite(filename, frame)
            print(f"[OK] Saved: {filename}")
            save_count += 1
        elif key == ord('c'):
            # Save the frame for calibration
            cv2.imwrite("piano_test.png", frame)
            print("[OK] Saved frame as piano_test.png")
            
            try:
                result = calibrate_frame(frame)
                if result is not None:
                    if isinstance(result, tuple):
                        overlay, keys_img = result
                        cv2.imshow("Detection Overlay", overlay)
                        cv2.imshow("Calibrated Keys", keys_img)
                    else:
                        cv2.imshow("Detection Overlay", result)
            except Exception as e:
                print(f"[ERROR] Calibration failed: {e}")
                import traceback
                traceback.print_exc()

    cam.release()
    cv2.destroyAllWindows()
    print("\n[OK] Done")


if __name__ == "__main__":
    main()
