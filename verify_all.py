import cv2
import numpy as np
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ip_core.calibration import (
    detect_paper_and_piano, flatten_piano, refine_piano_crop, 
    iterative_tilt_correction, crop_to_content, order_points,
    edge_detection_sobel, find_vertical_separators, 
    regularize_separators, refine_separators, 
    segment_keys_from_separators, detect_black_keys, 
    refine_black_key_positions, rotate_image
)
from ip_core.preprocessing import convert_to_grayscale, noise_reduction, background_subtraction
from ip_core.detection import threshold_otsu, morphological_ops, find_contours_ccl
from ip_core.key_mapper import KeyMapper

def compute_rotation_matrix(w, h, angle):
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

def run_calibration(image_path="Sample-Images/Not Pressed/Do-unpressed.png"):
    print(f"\n[VERIFY] Running Calibration on {image_path}...")
    if not os.path.exists(image_path):
        print(f"[ERROR] Image {image_path} not found.")
        return False

    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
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
    # Reconstruct M3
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
    print(f"[INFO] Final Matrix Calculated. Target Size: {final_w}x{final_h}")

    # 3. Process Logic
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
        perspective_matrix=M_total, # Saving the magic matrix
        target_size=np.array([final_w, final_h])
    )
    print(f"[OK] Calibration complete. Found {len(keys)} white keys, {len(black_keys)} black keys.")
    return True

def verify_detection_and_mapping():
    print("\n[VERIFY] Testing Detection & Mapping with Composite Matrix...")
    
    calib = np.load("keys/piano_calibration.npz")
    M_total = calib['perspective_matrix']
    target_w, target_h = calib['target_size']
    
    mapper = KeyMapper()
    
    test_img_path = "Sample-Images/Pressed/Do-pressed.png"
    bg_img_path = "Sample-Images/Not Pressed/Do-unpressed.png"
    
    if not os.path.exists(test_img_path) or not os.path.exists(bg_img_path): return

    frame = cv2.imread(test_img_path)
    bg_frame = cv2.imread(bg_img_path)
    
    # Single Step Warp!
    warped_frame = cv2.warpPerspective(frame, M_total, (target_w, target_h))
    warped_bg = cv2.warpPerspective(bg_frame, M_total, (target_w, target_h))
    
    # Process
    gray = convert_to_grayscale(warped_frame)
    bg_gray = convert_to_grayscale(warped_bg)
    clean_gray = noise_reduction(gray)
    clean_bg = noise_reduction(bg_gray)
    
    diff = background_subtraction(clean_gray, clean_bg)
    binary = threshold_otsu(diff)
    clean_binary = morphological_ops(binary)
    fingertip = find_contours_ccl(clean_binary)
    
    with open("verification_result.txt", "w") as log:
        if fingertip:
            fx, fy = fingertip
            note = mapper.get_note_at(fx, fy)
            log.write(f"[RESULT] Detected Fingertip at ({fx}, {fy}) -> Note: {note}\n")
            
            expected_note = "Do4" # Do is C
            if note == expected_note:
                log.write("[PASS] Note matches expected value 'Do4' (Do).\n")
                print("PASS")
            else:
                log.write(f"[FAIL] Expected 'Do4', got '{note}'.\n")
                print(f"FAIL: Got {note}")
        else:
            log.write("[FAIL] No fingertip detected.\n")
            print("FAIL: No fingertip")

if __name__ == "__main__":
    if run_calibration():
        verify_detection_and_mapping()
