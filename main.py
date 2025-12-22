import cv2
import numpy as np
import os
from ip_core.preprocessing import convert_to_grayscale, noise_reduction, background_subtraction
from ip_core.detection import threshold_otsu, morphological_ops, find_contours_ccl
from ip_core.calibration import flatten_piano, order_points
from ip_core.mapping import (load_key_regions, map_to_key, get_note_name, 
                              visualize_key_regions, play_note_smart, init_audio)

def main():
    # Load calibration data
    calib_path = os.path.join("keys", "piano_calibration.npz")
    
    if not os.path.exists(calib_path):
        print("ERROR: Calibration file not found! Run calibrate.py first.")
        return

    calib_data = np.load(calib_path)
    piano_corners = calib_data['piano'] 
    
    print("[INFO] Calibration data loaded successfully.")

    # Load input images
    # Ensure paths are correct for your environment
    img_pressed = cv2.imread(r'./Sample-Images/Pressed/Do-pressed.png')
    img_empty = cv2.imread(r'./Sample-Images/Outbound-in-1.png')

    if img_pressed is None or img_empty is None:
        print("ERROR: Could not load images. Check paths.")
        return

    # Align perspective using calibration data
    flat_pressed = flatten_piano(img_pressed, piano_corners)
    flat_empty = flatten_piano(img_empty, piano_corners)
    
    # Preprocessing pipeline
    gray_pressed = convert_to_grayscale(flat_pressed)
    gray_empty = convert_to_grayscale(flat_empty)
    
    clean_pressed = noise_reduction(gray_pressed)
    clean_empty = noise_reduction(gray_empty)
    
    # Calculate Difference
    diff_image = background_subtraction(clean_empty, clean_pressed)
    
    # Blur difference to suppress alignment noise
    diff_image = cv2.GaussianBlur(diff_image, (9, 9), 0)
    
    # Detection pipeline
    binary_image = threshold_otsu(diff_image)
    clean_binary_image = morphological_ops(binary_image)
    fingers = find_contours_ccl(clean_binary_image)
    
    # Map fingertip to piano key
    # Load key regions from calibration
    white_keys, black_keys = load_key_regions()
    
    # Initialize audio system
    init_audio()
    
    key_index = None
    key_type = None
    note_name = None
    
    if fingers and white_keys is not None:
        # Map fingertip to piano key
        key_index, key_type = map_to_key(fingers, white_keys, black_keys)
        
        if key_index is not None:
            note_name = get_note_name(key_index, key_type)
            print(f"[MAPPING] Key detected: {key_type.upper()} key #{key_index} -> Note: {note_name}")
            
            # Play the note sound (tries file-based first, then synthesized)
            play_note_smart(note_name, duration=0.8, volume=0.3)
        else:
            print("[MAPPING] Fingertip detected but not on any key")
    
    # Visualization
    
    # Create a visual result on the FLAT image with key regions
    result_view = visualize_key_regions(flat_pressed, white_keys, black_keys, 
                                       key_index, key_type)
    
    if fingers:
        fx, fy, _ = fingers
        print(f"[RESULT] Fingertip found at (Flat Coords): {fx}, {fy}")
        
        # Draw circle on the tip
        cv2.circle(result_view, (fx, fy), 8, (0, 0, 255), -1) 
        
        # Display note name if detected
        label = f"{note_name}" if note_name else "Finger"
        cv2.putText(result_view, label, (fx + 10, fy - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        print("[RESULT] No fingertip detected.")

    # Show the "Cropped/Warped" results
    cv2.imshow('1. Flat Empty (Reference)', gray_empty)
    cv2.imshow('2. Flat Pressed (Input)', gray_pressed)
    cv2.imshow('3. Difference', diff_image)
    cv2.imshow('4. Clean Binary', clean_binary_image)
    cv2.imshow('5. Final Result with Key Mapping', result_view)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()