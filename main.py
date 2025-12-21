# import matplotlib.pyplot as plt
# import cv2
# import numpy as np
# from ip_core.preprocessing import convert_to_grayscale, noise_reduction, scale_down, background_subtraction
# from ip_core.detection import threshold_otsu, morphological_ops, find_contours_ccl
# from ip_core.calibration import flatten_piano, detect_paper_and_piano, draw_

# image =  cv2.imread(r'.\Sample-Images\Pressed\Do-pressed.png', 0)
# image2 = cv2.imread(r'.\Sample-Images\Outbound-in-1.png')

# # 2. Detect paper and piano
# paper_corners, piano_corners = detect_paper_and_piano(image)

# overlay = draw_detected_quadrilateral(img, paper_corners, (0, 165, 255))
# overlay = draw_detected_quadrilateral(overlay, piano_corners, (0, 255, 0))

# # 3. Flatten piano (initial perspective transform)
# flat = flatten_piano(img, piano_corners)
# cv2.imwrite("flat_piano_initial.png", flat)
# print(f"[INFO] Initial flatten: {flat.shape}")

# scaled_image = scale_down(image, scale_factor=2)
# gray_image2 = convert_to_grayscale(image2)
# scaled_image2 = scale_down(gray_image2, scale_factor=2)

# clean_scaled_image = noise_reduction(scaled_image)
# clean_scaled_image2 = noise_reduction(scaled_image2)

# diff_image = background_subtraction(clean_scaled_image, clean_scaled_image2)
# binary_image = threshold_otsu(diff_image)
# clean_binary_image = morphological_ops(binary_image)
# fingers = find_contours_ccl(clean_binary_image)
# cv2.imshow('Scaled Image', scaled_image)
# cv2.imshow('ScaledImage2', scaled_image2)

# result_view = cv2.cvtColor(clean_scaled_image, cv2.COLOR_GRAY2BGR)

# if fingers:
#     fx, fy = fingers
#     print(f"Fingertip found at: {fx}, {fy}")
#     # Draw circle: (image, center, radius, color, thickness)
#     cv2.circle(result_view, (fx, fy), 5, (0, 0, 255), -1) 
# else:
#     print("No fingertip detected.")

# # # Show all steps
# cv2.imshow('1. Difference', diff_image)
# cv2.imshow('2. Binary', binary_image)
# cv2.imshow('3. Morphological Operations', clean_binary_image)
# cv2.imshow('4. Final Result', result_view)

# cv2.waitKey(0)
# cv2.destroyAllWindows()


import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from ip_core.preprocessing import convert_to_grayscale, noise_reduction, background_subtraction
from ip_core.detection import threshold_otsu, morphological_ops, find_contours_ccl
from ip_core.calibration import flatten_piano, order_points

def main():
    # -------------------------------------------------------------
    # 1. LOAD CALIBRATION DATA (The "Map")
    # -------------------------------------------------------------
    # We don't detect corners again. We load them from the file Member 1 made.
    calib_path = os.path.join("keys", "piano_calibration.npz")
    
    if not os.path.exists(calib_path):
        print("ERROR: Calibration file not found! Run calibrate.py first.")
        return

    calib_data = np.load(calib_path)
    piano_corners = calib_data['piano'] # These are the corners of the keyboard
    
    print("[INFO] Calibration data loaded successfully.")

    # -------------------------------------------------------------
    # 2. LOAD IMAGES
    # -------------------------------------------------------------
    # Load raw images (Color is fine initially)
    # NOTE: Ensure these paths are correct for your system
    img_pressed = cv2.imread(r'.\Sample-Images\Pressed\Do#-pressed.png')
    img_empty = cv2.imread(r'.\Sample-Images\Outbound-in-1.png')

    if img_pressed is None or img_empty is None:
        print("ERROR: Could not load images. Check paths.")
        return

    # -------------------------------------------------------------
    # 3. WARP IMAGES (The "Crop" Step)
    # -------------------------------------------------------------
    # We apply the SAME transform to both images so they match the calibration
    # This aligns the "Pressed" image to the "Flat Piano" view
    
    flat_pressed = flatten_piano(img_pressed, piano_corners)
    flat_empty = flatten_piano(img_empty, piano_corners)
    
    # -------------------------------------------------------------
    # 4. PREPROCESSING (Member 2)
    # -------------------------------------------------------------
    # Now we process the warped (flat) images
    
    # Convert to Grayscale
    gray_pressed = convert_to_grayscale(flat_pressed)
    gray_empty = convert_to_grayscale(flat_empty)
    
    # Noise Reduction
    clean_pressed = noise_reduction(gray_pressed)
    clean_empty = noise_reduction(gray_empty)
    
    # Background Subtraction
    diff_image = background_subtraction(clean_pressed, clean_empty)
    # ADD THIS LINE: Blur the difference image to remove grain
    diff_image = cv2.GaussianBlur(diff_image, (5, 5), 0)
    
    # -------------------------------------------------------------
    # 5. DETECTION (Member 3)
    # -------------------------------------------------------------
    
    # A. Thresholding
    binary_image = threshold_otsu(diff_image)
    
    # B. Morphological Operations (Clean Noise)
    clean_binary_image = morphological_ops(binary_image)
    
    # C. Find Contours (The Finger)
    fingers = find_contours_ccl(clean_binary_image)
    
    # -------------------------------------------------------------
    # 6. VISUALIZATION
    # -------------------------------------------------------------
    
    # Create a visual result on the FLAT image
    result_view = flat_pressed.copy()
    
    if fingers:
        fx, fy = fingers
        print(f"[RESULT] Fingertip found at (Flat Coords): {fx}, {fy}")
        
        # Draw circle on the tip
        cv2.circle(result_view, (fx, fy), 8, (0, 0, 255), -1) 
        cv2.putText(result_view, "Finger", (fx + 10, fy), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    else:
        print("[RESULT] No fingertip detected.")

    # Show the "Cropped/Warped" results
    cv2.imshow('1. Flat Empty (Reference)', gray_empty)
    cv2.imshow('2. Flat Pressed (Input)', gray_pressed)
    cv2.imshow('3. Difference', diff_image)
    cv2.imshow('4. Clean Binary', clean_binary_image)
    cv2.imshow('5. Final Result', result_view)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()