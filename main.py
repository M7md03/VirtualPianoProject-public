import cv2
import numpy as np
import os
from ip_core.preprocessing import convert_to_grayscale, noise_reduction, background_subtraction
from ip_core.detection import threshold_otsu, morphological_ops, find_contours_ccl
from ip_core.calibration import flatten_piano

def main():
    # -------------------------------------------------------------
    # 1. LOAD CALIBRATION DATA
    # -------------------------------------------------------------
    calib_path = os.path.join("keys", "piano_calibration.npz")
    
    if not os.path.exists(calib_path):
        print("ERROR: Calibration file not found! Run calibrate.py first.")
        return

    calib_data = np.load(calib_path)
    piano_corners = calib_data['piano'] 
    
    print("[INFO] Calibration data loaded successfully.")

    # -------------------------------------------------------------
    # 2. LOAD IMAGES
    # -------------------------------------------------------------
    # Make sure these paths point to your actual images
    img_pressed = cv2.imread(r'.\Sample-Images\Pressed\Sol#-pressed.png')
    img_empty = cv2.imread(r'.\Sample-Images\Outbound-in-2.png')

    if img_pressed is None or img_empty is None:
        print("ERROR: Could not load images. Check paths.")
        return

    # -------------------------------------------------------------
    # 3. WARP IMAGES (Align Perspective)
    # -------------------------------------------------------------
    flat_pressed = flatten_piano(img_pressed, piano_corners)
    flat_empty = flatten_piano(img_empty, piano_corners)
    
    # -------------------------------------------------------------
    # 4. PREPROCESSING (Member 2)
    # -------------------------------------------------------------
    gray_pressed = convert_to_grayscale(flat_pressed)
    gray_empty = convert_to_grayscale(flat_empty)
    
    clean_pressed = noise_reduction(gray_pressed)
    clean_empty = noise_reduction(gray_empty)
    
    # Calculate Difference
    diff_image = background_subtraction(clean_empty, clean_pressed)
    
    # --- IMPROVEMENT: Blur Difference Image ---
    # This blends pixel noise and hides thin misalignment lines
    diff_image = cv2.GaussianBlur(diff_image, (9, 9), 0)
    
    # -------------------------------------------------------------
    # 5. DETECTION (Member 3)
    # -------------------------------------------------------------
    # A. Thresholding (Now with Shadow Protection)
    binary_image = threshold_otsu(diff_image)
    
    # B. Morphological Operations (Now with Double Erosion)
    clean_binary_image = morphological_ops(binary_image)
    
    # C. Find Contours (Now with Border Masking)
    fingers = find_contours_ccl(clean_binary_image)
    
    # -------------------------------------------------------------
    # 6. VISUALIZATION
    # -------------------------------------------------------------
    result_view = flat_pressed.copy()
    
    if fingers:
        fx, fy = fingers
        
        # Safety Check: Ignore detection on the absolute edge
        h, w = clean_binary_image.shape
        if fx < 5 or fx > w-5 or fy < 5 or fy > h-5:
            print("[IGNORED] Finger detected on edge (Noise)")
        else:
            print(f"[RESULT] Fingertip found at (Flat Coords): {fx}, {fy}")
            cv2.circle(result_view, (fx, fy), 8, (0, 0, 255), -1) 
            cv2.putText(result_view, "Finger", (fx + 10, fy), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    else:
        print("[RESULT] No fingertip detected.")

    # Show Windows
    cv2.imshow('1. Difference (Blurred)', diff_image)
    cv2.imshow('2. Clean Binary', clean_binary_image)
    cv2.imshow('3. Final Result', result_view)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()