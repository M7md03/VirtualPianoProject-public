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

# Zoom and pan settings
MIN_ZOOM = 1.0
MAX_ZOOM = 4.0
ZOOM_STEP = 0.1
PAN_STEP = 0.05  # Pan step as fraction of visible area

# Focus settings
FOCUS_STEP = 10
MIN_FOCUS = 0
MAX_FOCUS = 255


def apply_digital_zoom(frame, zoom_level, pan_x=0.0, pan_y=0.0):
    """
    Apply digital zoom by cropping the frame and resizing.
    
    Args:
        frame: Input image (BGR)
        zoom_level: Zoom factor (1.0 = no zoom, 2.0 = 2x zoom)
        pan_x: Horizontal pan offset (-1.0 to 1.0, 0 = center)
        pan_y: Vertical pan offset (-1.0 to 1.0, 0 = center)
    
    Returns:
        Zoomed frame with same dimensions as input
    """
    if zoom_level <= 1.0:
        return frame
    
    h, w = frame.shape[:2]
    
    # Calculate crop region size
    crop_w = int(w / zoom_level)
    crop_h = int(h / zoom_level)
    
    # Calculate center with pan offset
    # pan_x/pan_y range from -1 to 1, representing full pan range
    max_offset_x = (w - crop_w) // 2
    max_offset_y = (h - crop_h) // 2
    
    center_x = w // 2 + int(pan_x * max_offset_x)
    center_y = h // 2 + int(pan_y * max_offset_y)
    
    # Calculate crop boundaries
    x1 = center_x - crop_w // 2
    y1 = center_y - crop_h // 2
    
    # Clamp to image bounds
    x1 = max(0, min(w - crop_w, x1))
    y1 = max(0, min(h - crop_h, y1))
    x2 = x1 + crop_w
    y2 = y1 + crop_h
    
    # Crop and resize back to original size
    cropped = frame[y1:y2, x1:x2]
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    
    return zoomed


def set_camera_focus(device, focus_value):
    """
    Set camera focus using v4l2-ctl.
    
    Args:
        device: Video device path (e.g., "/dev/video2")
        focus_value: Focus value (0-255, higher = further)
    """
    import subprocess
    try:
        # First disable autofocus
        subprocess.run(
            ["v4l2-ctl", "-d", device, "-c", "focus_automatic_continuous=0"],
            capture_output=True, timeout=2
        )
        # Set manual focus
        subprocess.run(
            ["v4l2-ctl", "-d", device, "-c", f"focus_absolute={focus_value}"],
            capture_output=True, timeout=2
        )
        return True
    except Exception as e:
        print(f"[WARN] Could not set focus: {e}")
        return False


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
    print("  '+' or '=' - Zoom in")
    print("  '-' - Zoom out")
    print("  Arrow keys - Pan left/right/up/down (when zoomed)")
    print("  'f' - Focus farther")
    print("  'g' - Focus closer (nearer)")
    print("  'a' - Toggle autofocus")
    print("  'r' - Reset all (zoom, pan, focus)")
    print("  'q' - Quit")
    print("\nMake sure ./start_camera.sh is running!\n")

    DEVICE = "/dev/video2"
    
    try:
        cam = AndroidCamera(device=DEVICE)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        print("\nMake sure ./start_camera.sh is running first!")
        return

    save_count = 0
    SCALE = 0.5  # Scale factor for preview and processing
    
    # Zoom and pan state
    zoom_level = 1.0
    pan_x = 0.0  # -1.0 (left) to 1.0 (right)
    pan_y = 0.0  # -1.0 (up) to 1.0 (down)
    
    # Focus state
    focus_value = 128  # Mid-range focus
    autofocus = True   # Start with autofocus on

    while True:
        frame = cam.read()
        if frame is None:
            print("[WARN] No frame received")
            continue

        # Apply digital zoom with pan offset BEFORE scaling
        frame = apply_digital_zoom(frame, zoom_level, pan_x, pan_y)

        # Scale down frame to 50%
        frame = cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)

        # Show live preview
        display = frame.copy()
        cv2.putText(display, "Press 'c' to calibrate, 'q' to quit", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, f"Zoom: {zoom_level:.1f}x  Pan: ({pan_x:+.2f}, {pan_y:+.2f})", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        focus_status = "AUTO" if autofocus else f"{focus_value}"
        cv2.putText(display, f"Focus: {focus_status} (f/g adjust, 'a' toggle auto)", 
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 100), 2)
        cv2.imshow("Camera Preview", display)

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('+') or key == ord('='):
            # Zoom in
            zoom_level = min(MAX_ZOOM, zoom_level + ZOOM_STEP)
            print(f"[ZOOM] {zoom_level:.1f}x")
        elif key == ord('-'):
            # Zoom out
            zoom_level = max(MIN_ZOOM, zoom_level - ZOOM_STEP)
            # Reset pan if zoom is 1.0
            if zoom_level <= 1.0:
                pan_x, pan_y = 0.0, 0.0
            print(f"[ZOOM] {zoom_level:.1f}x")
        # Arrow keys for pan (left=81, up=82, right=83, down=84 on some systems)
        # Also check for standard arrow key codes
        elif key == 81 or key == 2:  # Left arrow
            pan_x = max(-1.0, pan_x - PAN_STEP)
            print(f"[PAN] ({pan_x:+.2f}, {pan_y:+.2f})")
        elif key == 83 or key == 3:  # Right arrow
            pan_x = min(1.0, pan_x + PAN_STEP)
            print(f"[PAN] ({pan_x:+.2f}, {pan_y:+.2f})")
        elif key == 82 or key == 0:  # Up arrow
            pan_y = max(-1.0, pan_y - PAN_STEP)
            print(f"[PAN] ({pan_x:+.2f}, {pan_y:+.2f})")
        elif key == 84 or key == 1:  # Down arrow
            pan_y = min(1.0, pan_y + PAN_STEP)
            print(f"[PAN] ({pan_x:+.2f}, {pan_y:+.2f})")
        elif key == ord('f'):
            # Focus farther
            if autofocus:
                autofocus = False
                set_camera_focus(DEVICE, focus_value)
            focus_value = min(MAX_FOCUS, focus_value + FOCUS_STEP)
            set_camera_focus(DEVICE, focus_value)
            print(f"[FOCUS] {focus_value}")
        elif key == ord('g'):
            # Focus closer
            if autofocus:
                autofocus = False
                set_camera_focus(DEVICE, focus_value)
            focus_value = max(MIN_FOCUS, focus_value - FOCUS_STEP)
            set_camera_focus(DEVICE, focus_value)
            print(f"[FOCUS] {focus_value}")
        elif key == ord('a'):
            # Toggle autofocus
            import subprocess
            autofocus = not autofocus
            try:
                if autofocus:
                    subprocess.run(
                        ["v4l2-ctl", "-d", DEVICE, "-c", "focus_automatic_continuous=1"],
                        capture_output=True, timeout=2
                    )
                    print("[FOCUS] Autofocus ON")
                else:
                    subprocess.run(
                        ["v4l2-ctl", "-d", DEVICE, "-c", "focus_automatic_continuous=0"],
                        capture_output=True, timeout=2
                    )
                    set_camera_focus(DEVICE, focus_value)
                    print(f"[FOCUS] Manual mode: {focus_value}")
            except Exception as e:
                print(f"[WARN] Could not toggle autofocus: {e}")
        elif key == ord('r'):
            # Reset all
            zoom_level = 1.0
            pan_x, pan_y = 0.0, 0.0
            focus_value = 128
            autofocus = True
            try:
                import subprocess
                subprocess.run(
                    ["v4l2-ctl", "-d", DEVICE, "-c", "focus_automatic_continuous=1"],
                    capture_output=True, timeout=2
                )
            except Exception:
                pass
            print("[RESET] Zoom, pan, and focus reset")
        elif key == ord('0'):
            # Reset zoom and pan only
            zoom_level = 1.0
            pan_x, pan_y = 0.0, 0.0
            print("[ZOOM] Reset to 1.0x")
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
