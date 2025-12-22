import cv2
import numpy as np
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from android_camera import AndroidCamera
from ip_core.preprocessing import convert_to_grayscale, scale_down, noise_reduction, background_subtraction
from ip_core.detection import threshold_otsu, morphological_ops, find_contours_ccl, remove_small_blobs
from ip_core.sound_generator import SoundGenerator
from ip_core.key_mapper import KeyMapper

# Calibration Imports
from ip_core.calibration import (
    detect_paper_and_piano, flatten_piano, refine_piano_crop, 
    iterative_tilt_correction, crop_to_content, order_points,
    edge_detection_sobel, find_vertical_separators, 
    regularize_separators, refine_separators, 
    segment_keys_from_separators, detect_black_keys, 
    refine_black_key_positions
)

def compute_rotation_matrix(w, h, angle):
    """Helper to compute 3x3 rotation matrix for composition"""
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    
    # Convert to 3x3
    M_3x3 = np.eye(3, dtype=np.float32)
    M_3x3[:2] = M
    return M_3x3, new_w, new_h

def perform_calibration(frame):
    print("[CALIB] Starting Calibration on captured frame...")
    img = frame.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    try:
        # 1. Detect
        paper_corners, piano_corners = detect_paper_and_piano(gray)
        
        # 2. Flatten (M1)
        flat, M1 = flatten_piano(img, piano_corners, return_matrix=True)
        h1, w1 = flat.shape[:2]
        
        # 3. Refine (M2)
        flat, M2 = refine_piano_crop(flat, return_matrix=True)
        h2, w2 = flat.shape[:2]
        
        # 4. Tilt (M3)
        flat, angle = iterative_tilt_correction(flat, return_angle=True)
        M3, w3, h3 = compute_rotation_matrix(w2, h2, angle)
        
        # 5. Crop (M4)
        flat, (cx, cy, cw, ch) = crop_to_content(flat, border_margin=3, return_box=True)
        M4 = np.array([
            [1, 0, -cx],
            [0, 1, -cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Compute Total Matrix: M_total = M4 @ M3 @ M2 @ M1
        M_total = M4 @ M3 @ M2 @ M1
        
        final_w, final_h = cw, ch
        print(f"[CALIB] Matrix Calculated. Target Size: {final_w}x{final_h}")

        # 6. Process Keys (Vision Logic)
        flat_gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
        edges = edge_detection_sobel(flat_gray)
        thresh_level = max(35, int(np.percentile(edges, 85)))
        _, edges_bin = cv2.threshold(edges, thresh_level, 255, cv2.THRESH_BINARY)
        
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 31))
        edges_connected = cv2.morphologyEx(edges_bin, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
        edges_connected = cv2.erode(edges_connected, kernel_erode, iterations=1)
        
        EXPECTED_WHITE_KEYS = 8
        xs_raw = find_vertical_separators(edges_connected, gray_image=flat_gray, expected_keys=EXPECTED_WHITE_KEYS)
        xs = regularize_separators(xs_raw, flat.shape[1], expected_white_keys=EXPECTED_WHITE_KEYS)
        xs = refine_separators(xs, edges_connected, flat_gray)
        
        keys = segment_keys_from_separators(xs, flat.shape, expected_white_keys=EXPECTED_WHITE_KEYS)
        black_keys = detect_black_keys(flat_gray, keys)
        black_keys = refine_black_key_positions(flat_gray, black_keys)
        
        # Save
        os.makedirs("keys", exist_ok=True)
        np.save("keys/key_regions.npy", np.array(keys))
        np.save("keys/black_key_regions.npy", np.array(black_keys))
        np.savez(
            "keys/piano_calibration.npz",
            piano=order_points(piano_corners),
            white_keys=np.array(keys),
            black_keys=np.array(black_keys),
            perspective_matrix=M_total,
            target_size=np.array([final_w, final_h])
        )
        print(f"[CALIB] Success! Found {len(keys)} white keys.")
        return M_total, (final_w, final_h)

    except Exception as e:
        print(f"[CALIB] Error during calibration: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def load_calibration(filepath="keys/piano_calibration.npz"):
    if not os.path.exists(filepath):
        print(f"[WARN] Calibration file {filepath} not found. Starting in Calibration Mode.")
        return None, None
    
    data = np.load(filepath)
    if 'perspective_matrix' in data and 'target_size' in data:
        return data['perspective_matrix'], tuple(data['target_size'])
    
    return None, None

def main():
    print("="*50)
    print("  Virtual Piano Player")
    print("="*50)

    # 1. Initialize Sound
    print("[INFO] Initializing Sound Generator...")
    sound = SoundGenerator()

    # 2. Initialize Key Mapper
    print("[INFO] Initializing Key Mapper...")
    mapper = KeyMapper()
    
    # 3. Load Calibration
    print("[INFO] Loading Calibration...")
    M, target_size = load_calibration()
    
    # 4. Initialize Camera
    DEVICE = "/dev/video2" 
    try:
        cam = AndroidCamera(device=DEVICE)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        return

    background = None
    bg_captured = False
    last_note = None
    
    MODE_PLAY = 0
    MODE_CALIBRATE = 1
    
    current_mode = MODE_PLAY if M is not None else MODE_CALIBRATE
    
    if current_mode == MODE_CALIBRATE:
        print("[INFO] No calibration found. Entering Calibration Mode.")

    print("\nControls:")
    print("  'b' - Capture Background (Play Mode)")
    print("  'c' - Switch to Calibration Mode")
    print("  'SPACE' - Perform Calibration (in Calibration Mode)")
    print("  'p' - Switch to Play Mode")
    print("  'q' - Quit")

    while True:
        frame = cam.read()
        if frame is None:
            print("[WARN] No frame")
            continue

        vis_frame = frame.copy()
        final_display = vis_frame  # Default to simple frame (overwritten in PLAY mode if needed)

        if current_mode == MODE_CALIBRATE:
            # Show raw feed with instructions
            cv2.putText(vis_frame, "CALIBRATION MODE", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.putText(vis_frame, "Ensure full paper & piano are visible.", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(vis_frame, "Press SPACE to Calibrate", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Input handling for Calibration
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' ') or key == 32: # Space
                new_M, new_size = perform_calibration(frame)
                if new_M is not None:
                    M = new_M
                    target_size = new_size
                    # Reload Mapper to pick up new keys
                    mapper = KeyMapper()
                    current_mode = MODE_PLAY
                    background = None # Reset background
                    bg_captured = False
                    print("[INFO] Switched to Play Mode.")
            elif key == ord('p') and M is not None:
                current_mode = MODE_PLAY
                print("[INFO] Switched to Play Mode.")

        elif current_mode == MODE_PLAY:
            if M is None:
                current_mode = MODE_CALIBRATE
                continue
                
            maxW, maxH = target_size
            if maxW <= 0 or maxH <= 0:
                print("[ERROR] Invalid calibration size. Re-calibrating.")
                current_mode = MODE_CALIBRATE
                M = None
                continue
            
            # Warp
            warped_frame = cv2.warpPerspective(frame, M, (maxW, maxH))
            
            # Process
            gray = convert_to_grayscale(warped_frame)
            clean_gray = noise_reduction(gray, size=5)
            vis_frame = warped_frame.copy()

            # 3. Detection
            # Downscale for performance (Pure Python algorithms are slow on HD)
            DETECTION_SCALE = 0.25 # Process at 1/4 resolution
            
            if clean_gray.size == 0:
                 print("[WARN] Empty image encountered. Skipping detection frame.")
                 continue

            if bg_captured and background is not None:
                if background.size == 0:
                     continue

                small_clean = cv2.resize(clean_gray, None, fx=DETECTION_SCALE, fy=DETECTION_SCALE, interpolation=cv2.INTER_NEAREST)
                small_bg = cv2.resize(background, None, fx=DETECTION_SCALE, fy=DETECTION_SCALE, interpolation=cv2.INTER_NEAREST)
                
                diff = background_subtraction(small_clean, small_bg)
            
                # Otsu
                binary = threshold_otsu(diff)
            
                # Morphology
                clean_binary = morphological_ops(binary)
                
                # Noise Reduction (Filter small blobs)
                # Scale min_area: 50 * (0.25^2) approx 4-5 pixels at low res? 
                # Actually, let's keep it robust. If 60 is good at 1440p...
                # Let's say we want to filter speckles relative to hand
                clean_binary = remove_small_blobs(clean_binary, min_area=20)
                
                # Find Fingertip with area filter
                # Scale min_area accordingly: 300 * (0.25^2) approx 20
                fingertip = find_contours_ccl(clean_binary, min_area=20)
                
                if fingertip:
                    fx_small, fy_small, tip_width_small = fingertip
                    # Upscale coordinates and width
                    fx = int(fx_small / DETECTION_SCALE)
                    fy = int(fy_small / DETECTION_SCALE)
                    tip_width = int(tip_width_small / DETECTION_SCALE)
                    
                    # Draw Line from top to fingertip (Visual aid)
                    cv2.line(vis_frame, (fx, 0), (fx, fy), (0, 0, 255), 2)
                    # Draw Fingertip
                    cv2.circle(vis_frame, (fx, fy), 10, (0, 0, 255), -1)
                    
                    # Visualize Proximity Metric
                    cv2.putText(vis_frame, f"Width: {tip_width}", (fx + 15, fy), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    
                    note = mapper.get_note_at(fx, fy)
                    if note:
                        print(f"[DEBUG] Note: {note}, Width: {tip_width}") # Debug print
                        cv2.putText(vis_frame, f"NOTE: {note}", (10, 50), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        
                        # Only play if note changed (state tracking)
                        if note != last_note:
                            sound.play(note)
                            last_note = note
                        
                        # Highlight the key
                        key_rects = mapper.get_key_rects()
                        for rect, n_name, _ in key_rects:
                                if n_name == note:
                                    kx, ky, kw, kh = rect.astype(int)
                                    overlay = vis_frame.copy()
                                    cv2.rectangle(overlay, (kx, ky), (kx + kw, ky + kh), (0, 255, 255), -1)
                                    cv2.addWeighted(overlay, 0.5, vis_frame, 0.5, 0, vis_frame)
                                    break
                    else:
                        last_note = None # Fingers off keys
                else:
                    last_note = None # No fingers detected


                


            # Draw Keys
            key_rects = mapper.get_key_rects()
            for rect, note, is_black in key_rects:
                x, y, w, h = rect.astype(int)
                color = (0, 255, 0) if not is_black else (255, 0, 255)
                cv2.rectangle(vis_frame, (x, y), (x + w, y + h), color, 1)

            cv2.putText(vis_frame, "Press 'b' reset BG, 'c' Calibrate", (10, maxH - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Input handling for Play
            key = cv2.waitKey(1) & 0xFF
            
            # --- Visualization: Stack frames side-by-side ---
            final_display = vis_frame
            
            if 'clean_binary' in locals() and clean_binary is not None:
                # Resize mask to overlap or side-by-side
                h_vis, w_vis = vis_frame.shape[:2]
                
                # Make the mask BGR
                mask_display = cv2.resize(clean_binary, (w_vis, h_vis), interpolation=cv2.INTER_NEAREST)
                mask_display_bgr = cv2.cvtColor(mask_display, cv2.COLOR_GRAY2BGR)
                
                # Add "Mask" label
                cv2.putText(mask_display_bgr, "Detection Mask", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                           
                # Stack horizontally
                # Ensure heights match (they should if logic is correct above)
                final_display = np.hstack((vis_frame, mask_display_bgr))

            if key == ord('q'):
                break
            elif key == ord('b'):
                print("[INFO] Capturing Background...")
                background = clean_gray.copy()
                bg_captured = True
            elif key == ord('c'):
                current_mode = MODE_CALIBRATE
                print("[INFO] Switched to Calibration Mode.")

        # Show Output
        cv2.imshow("Virtual Piano", final_display)
        
        # Handle Quit for Calibrate mode (it breaks loop earlier, but play mode breaks here)
        # Actually play mode 'break' is inside the if/elif above. 
        # But we need to make sure we don't double show or miss anything.
        # The 'break' in play mode breaks the loop.
        
        # Check if window was closed
        if cv2.getWindowProperty("Virtual Piano", cv2.WND_PROP_VISIBLE) < 1:
            break

    sound.quit()
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
