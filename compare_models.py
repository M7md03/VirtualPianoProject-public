#!/usr/bin/env python3
"""
compare_models.py - Compare Custom IP vs MediaPipe DNN for Fingertip Detection

This script compares the custom image processing pipeline against MediaPipe Hands
for detecting fingertips on a virtual piano.

Usage:
    python3.11 compare_models.py

Output:
    - Console report with comparison metrics
    - comparison_output/ directory with visual results
    - comparison_results.csv with detailed per-image metrics
"""

import cv2
import numpy as np
import os
import sys
import time
import csv
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import custom IP modules
from ip_core.preprocessing import convert_to_grayscale, noise_reduction, background_subtraction
from ip_core.detection import threshold_otsu, morphological_ops, find_contours_ccl, remove_small_blobs
from ip_core.calibration import (
    detect_paper_and_piano, flatten_piano, refine_piano_crop, 
    iterative_tilt_correction, crop_to_content, order_points
)

# Try to import MediaPipe (with support for both old and new APIs)
MEDIAPIPE_AVAILABLE = False
MEDIAPIPE_NEW_API = False

try:
    import mediapipe as mp
    # Check for new API (v0.10.x)
    if hasattr(mp, 'tasks'):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        MEDIAPIPE_AVAILABLE = True
        MEDIAPIPE_NEW_API = True
        print(f"[INFO] MediaPipe {mp.__version__} (new Tasks API)")
    # Check for old API (< v0.10)
    elif hasattr(mp, 'solutions'):
        mp_hands = mp.solutions.hands
        mp_drawing = mp.solutions.drawing_utils
        MEDIAPIPE_AVAILABLE = True
        print(f"[INFO] MediaPipe {mp.__version__} (legacy solutions API)")
    else:
        print(f"[WARN] MediaPipe {mp.__version__} has unknown API structure")
except ImportError as e:
    print(f"[WARN] MediaPipe not available: {e}. Only custom IP will be tested.")


# ============================================================================
# Configuration
# ============================================================================

SAMPLE_IMAGES_DIR = Path("Sample-Images")
PRESSED_DIR = SAMPLE_IMAGES_DIR / "Pressed"
UNPRESSED_DIR = SAMPLE_IMAGES_DIR / "Not Pressed"
CAPTURED_DIR = Path("captured_images")  # Pre-flattened captured images
OUTPUT_DIR = Path("comparison_output")
RESULTS_CSV = "comparison_results.csv"

# Key name mapping from filename to expected note
FILENAME_TO_NOTE = {
    "Do": "C4",
    "Re": "D4", 
    "Mi": "E4",
    "Fa": "F4",
    "Sol": "G4",
    "La": "A4",
    "Si": "B4",
    "Do2": "C5",
    "Do#": "C#4",
    "Re#": "D#4",
    "Fa#": "F#4",
    "Sol#": "G#4",
    "La#": "A#4",
}


# ============================================================================
# Custom IP Detection
# ============================================================================

def detect_fingertip_custom(pressed_img, reference_img, key_area_ratio=0.8):
    """
    Detect fingertip using the custom image processing pipeline.
    Matches piano_player.py logic including downscaling for performance.
    
    Only detects fingertips within the piano keys area (bottom portion of image).
    
    Args:
        pressed_img: Image with finger pressing
        reference_img: Background reference image
        key_area_ratio: Fraction of image height that contains keys (from bottom)
                       Default 0.8 = bottom 80% of image is the key area
    
    Returns:
        tuple: (x, y, detected, elapsed_time) or (None, None, False, elapsed_time)
    """
    start_time = time.perf_counter()
    
    # Match piano_player.py scaling
    DETECTION_SCALE = 0.25
    
    try:
        # Preprocessing
        gray_pressed = convert_to_grayscale(pressed_img)
        gray_reference = convert_to_grayscale(reference_img)
        
        clean_pressed = noise_reduction(gray_pressed, size=5)
        clean_reference = noise_reduction(gray_reference, size=5)
        
        # Downscale for detection (matches piano_player.py)
        small_pressed = cv2.resize(clean_pressed, None, fx=DETECTION_SCALE, fy=DETECTION_SCALE, 
                                   interpolation=cv2.INTER_NEAREST)
        small_reference = cv2.resize(clean_reference, None, fx=DETECTION_SCALE, fy=DETECTION_SCALE,
                                     interpolation=cv2.INTER_NEAREST)
        
        # Background subtraction on small images
        diff = background_subtraction(small_pressed, small_reference)
        
        # Apply ROI mask - only keep the piano keys area (bottom portion)
        h_small, w_small = diff.shape
        key_start_y = int(h_small * (1 - key_area_ratio))  # Top of key area
        
        # Create mask: zeros above keys, ones in key area
        roi_mask = np.zeros_like(diff)
        roi_mask[key_start_y:, :] = 255
        
        # Apply mask to difference image
        diff_masked = cv2.bitwise_and(diff, roi_mask)
        
        # Detection
        binary = threshold_otsu(diff_masked)
        clean_binary = morphological_ops(binary)
        clean_binary = remove_small_blobs(clean_binary, min_area=100)
        
        # Find fingertip (on small image)
        fingertip = find_contours_ccl(clean_binary, min_area=100)
        
        elapsed_time = time.perf_counter() - start_time
        
        if fingertip:
            fx_small, fy_small, width = fingertip
            # Upscale coordinates back to original size
            fx = int(fx_small / DETECTION_SCALE)
            fy = int(fy_small / DETECTION_SCALE)
            
            # Final check: ensure detected point is in key area
            orig_h = pressed_img.shape[0]
            if fy >= orig_h * (1 - key_area_ratio):
                return (fx, fy, True, elapsed_time)
            else:
                # Detection was above key area - likely noise
                return (None, None, False, elapsed_time)
        else:
            return (None, None, False, elapsed_time)
            
    except Exception as e:
        elapsed_time = time.perf_counter() - start_time
        print(f"[Custom IP Error] {e}")
        return (None, None, False, elapsed_time)


# ============================================================================
# MediaPipe DNN Detection
# ============================================================================

def detect_fingertip_mediapipe(image):
    """
    Detect fingertip using MediaPipe Hands.
    Uses INDEX_FINGER_TIP landmark (#8).
    Supports both legacy (solutions) and new (tasks) APIs.
    
    Returns:
        tuple: (x, y, detected, elapsed_time, confidence) or (None, None, False, elapsed_time, 0)
    """
    if not MEDIAPIPE_AVAILABLE:
        return (None, None, False, 0.0, 0.0)
    
    start_time = time.perf_counter()
    
    try:
        h, w = image.shape[:2]
        
        if MEDIAPIPE_NEW_API:
            # NEW API (MediaPipe Tasks v0.10.x)
            # Need to download model if not present
            import urllib.request
            model_path = Path("hand_landmarker.task")
            
            if not model_path.exists():
                print("[INFO] Downloading MediaPipe Hand Landmarker model...")
                url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                urllib.request.urlretrieve(url, str(model_path))
                print("[INFO] Model downloaded successfully.")
            
            # Create options
            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            # Create detector
            detector = mp_vision.HandLandmarker.create_from_options(options)
            
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
            
            # Detect
            results = detector.detect(mp_image)
            
            elapsed_time = time.perf_counter() - start_time
            
            if results.hand_landmarks and len(results.hand_landmarks) > 0:
                landmarks = results.hand_landmarks[0]
                
                # INDEX_FINGER_TIP is landmark 8
                tip = landmarks[8]
                x = int(tip.x * w)
                y = int(tip.y * h)
                
                # Get confidence
                confidence = 1.0
                if results.handedness and len(results.handedness) > 0:
                    confidence = results.handedness[0][0].score
                
                detector.close()
                return (x, y, True, elapsed_time, confidence)
            else:
                detector.close()
                return (None, None, False, elapsed_time, 0.0)
        else:
            # LEGACY API (MediaPipe Solutions < v0.10)
            # Convert BGR to RGB for MediaPipe
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            with mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=0.5
            ) as hands:
                results = hands.process(rgb_image)
                
                elapsed_time = time.perf_counter() - start_time
                
                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    
                    # Get INDEX_FINGER_TIP (landmark 8)
                    tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                    
                    x = int(tip.x * w)
                    y = int(tip.y * h)
                    
                    # Get confidence from handedness if available
                    confidence = 1.0
                    if results.multi_handedness:
                        confidence = results.multi_handedness[0].classification[0].score
                    
                    return (x, y, True, elapsed_time, confidence)
                else:
                    return (None, None, False, elapsed_time, 0.0)
                
    except Exception as e:
        elapsed_time = time.perf_counter() - start_time
        print(f"[MediaPipe Error] {e}")
        import traceback
        traceback.print_exc()
        return (None, None, False, elapsed_time, 0.0)


# ============================================================================
# Test Case Discovery
# ============================================================================

def discover_test_cases():
    """
    Discover test images from two sources:
    1. Sample-Images/ - paired pressed/unpressed images
    2. captured_images/ - standalone captured images (no reference)
    
    Returns:
        list: List of dictionaries with test case info
    """
    test_cases = []
    
    # Source 1: Sample-Images with pressed/unpressed pairs
    if PRESSED_DIR.exists() and UNPRESSED_DIR.exists():
        pressed_files = list(PRESSED_DIR.glob("*-pressed.png"))
        
        for pressed_path in pressed_files:
            key_name = pressed_path.stem.replace("-pressed", "")
            unpressed_path = UNPRESSED_DIR / f"{key_name}-unpressed.png"
            
            if unpressed_path.exists():
                expected_note = FILENAME_TO_NOTE.get(key_name, key_name)
                is_black_key = "#" in key_name
                
                test_cases.append({
                    "name": key_name,
                    "pressed_path": pressed_path,
                    "unpressed_path": unpressed_path,
                    "expected_note": expected_note,
                    "is_black_key": is_black_key,
                    "has_reference": True,  # Has paired reference image
                    "source": "Sample-Images"
                })
        
        print(f"[INFO] Found {len(test_cases)} paired test cases from Sample-Images/")
    
    # Source 2: Captured images (new structure with raw/ and flattened/)
    captured_count = 0
    raw_dir = CAPTURED_DIR / "raw"
    flat_dir = CAPTURED_DIR / "flattened"
    
    if raw_dir.exists():
        # Find all pressed images in raw/
        raw_pressed = list(raw_dir.glob("pressed_*.png"))
        
        # Find background image (most recent one)
        raw_backgrounds = sorted(raw_dir.glob("background_*.png"))
        flat_backgrounds = sorted(flat_dir.glob("background_*.png")) if flat_dir.exists() else []
        
        raw_bg = raw_backgrounds[-1] if raw_backgrounds else None
        flat_bg = flat_backgrounds[-1] if flat_backgrounds else None
        
        for raw_path in raw_pressed:
            timestamp = raw_path.stem.replace("pressed_", "")
            cap_name = f"cap_{timestamp}"
            
            # Check for matching flattened image
            flat_path = flat_dir / f"pressed_{timestamp}.png"
            has_flat = flat_path.exists()
            
            test_cases.append({
                "name": cap_name,
                "pressed_path": raw_path,  # Raw for MediaPipe
                "pressed_flat_path": flat_path if has_flat else None,  # Flat for Custom IP
                "unpressed_path": flat_bg,  # Flattened background for Custom IP
                "expected_note": "Unknown",
                "is_black_key": False,
                "has_reference": has_flat and flat_bg is not None,
                "source": "captured_images"
            })
            captured_count += 1
        
        if raw_bg:
            print(f"[INFO] Using background: {raw_bg.name}")
        print(f"[INFO] Found {captured_count} captured images from captured_images/raw/")
    
    # Fallback: old captured_images structure (flat files only)
    elif CAPTURED_DIR.exists():
        old_captured = list(CAPTURED_DIR.glob("pressed_*.png"))
        if old_captured:
            print(f"[INFO] Found {len(old_captured)} OLD captured images (no raw/, MediaPipe won't work)")
    
    print(f"[INFO] Total: {len(test_cases)} test cases")
    return test_cases


# ============================================================================
# Visualization
# ============================================================================

def create_comparison_image(pressed_img, custom_result, mediapipe_result, test_name):
    """
    Create a side-by-side comparison visualization.
    """
    h, w = pressed_img.shape[:2]
    
    # Create output image (2 copies side by side)
    output = np.zeros((h, w * 2 + 20, 3), dtype=np.uint8)
    output[:, :, :] = 255  # White background
    
    # Left: Custom IP result
    left_img = pressed_img.copy()
    cx, cy, c_detected, c_time = custom_result
    
    if c_detected:
        cv2.circle(left_img, (cx, cy), 15, (0, 255, 0), 3)  # Green circle
        cv2.circle(left_img, (cx, cy), 5, (0, 255, 0), -1)  # Green dot
        cv2.putText(left_img, f"({cx}, {cy})", (cx + 20, cy), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    cv2.putText(left_img, "Custom IP", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.putText(left_img, f"Time: {c_time*1000:.1f}ms", (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(left_img, f"Detected: {'Yes' if c_detected else 'No'}", (10, 90),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if c_detected else (0, 0, 255), 2)
    
    # Right: MediaPipe result
    right_img = pressed_img.copy()
    mx, my, m_detected, m_time, m_conf = mediapipe_result
    
    if m_detected:
        cv2.circle(right_img, (mx, my), 15, (255, 0, 0), 3)  # Blue circle
        cv2.circle(right_img, (mx, my), 5, (255, 0, 0), -1)  # Blue dot
        cv2.putText(right_img, f"({mx}, {my})", (mx + 20, my),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    cv2.putText(right_img, "MediaPipe DNN", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    cv2.putText(right_img, f"Time: {m_time*1000:.1f}ms", (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.putText(right_img, f"Detected: {'Yes' if m_detected else 'No'}", (10, 90),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if m_detected else (0, 0, 255), 2)
    if m_detected:
        cv2.putText(right_img, f"Conf: {m_conf:.2f}", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    # Combine
    output[:, :w] = left_img
    output[:, w+20:] = right_img
    
    # Add title
    cv2.putText(output, f"Test: {test_name}", (w - 50, h - 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    
    return output


# ============================================================================
# Main Comparison
# ============================================================================

def run_comparison():
    """
    Run the full comparison between Custom IP and MediaPipe.
    """
    print("=" * 60)
    print("  Virtual Piano: Custom IP vs MediaPipe DNN Comparison")
    print("=" * 60)
    print()
    
    # Create output directory
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Discover test cases
    test_cases = discover_test_cases()
    
    if not test_cases:
        print("[ERROR] No test cases found!")
        return
    
    # Results storage
    results = []
    
    # Metrics accumulators
    custom_detections = 0
    mediapipe_detections = 0
    custom_times = []
    mediapipe_times = []
    
    print(f"\n{'='*60}")
    print(f"{'Test Case':<15} {'Custom IP':<20} {'MediaPipe':<20}")
    print(f"{'='*60}")
    
    for tc in test_cases:
        # Load images
        pressed_img = cv2.imread(str(tc["pressed_path"]))  # Raw for MediaPipe
        
        if pressed_img is None:
            print(f"[ERROR] Could not load image: {tc['name']}")
            continue
        
        # For captured images, use flattened version for Custom IP
        pressed_for_custom = pressed_img
        if tc.get("source") == "captured_images" and tc.get("pressed_flat_path"):
            flat_img = cv2.imread(str(tc["pressed_flat_path"]))
            if flat_img is not None:
                pressed_for_custom = flat_img
        
        # Check if we have a reference image for Custom IP
        has_reference = tc.get("has_reference", True)
        
        if has_reference and tc["unpressed_path"]:
            reference_img = cv2.imread(str(tc["unpressed_path"]))
            if reference_img is None:
                print(f"[WARN] No reference for {tc['name']}, skipping Custom IP")
                has_reference = False
        else:
            reference_img = None
            has_reference = False
        
        # Run Custom IP detection (only if we have reference)
        if has_reference:
            custom_result = detect_fingertip_custom(pressed_for_custom, reference_img)
            cx, cy, c_detected, c_time = custom_result
        else:
            # No reference - Custom IP not applicable
            cx, cy, c_detected, c_time = None, None, False, 0.0
            custom_result = (None, None, False, 0.0)
        
        # Run MediaPipe detection (on RAW image - needs visible hand)
        mediapipe_result = detect_fingertip_mediapipe(pressed_img)
        mx, my, m_detected, m_time, m_conf = mediapipe_result
        
        # Accumulate metrics (only count Custom IP if it had a reference)
        if has_reference and c_detected:
            custom_detections += 1
        if m_detected:
            mediapipe_detections += 1
        
        if has_reference:
            custom_times.append(c_time)
        mediapipe_times.append(m_time)
        
        # Print row
        if has_reference:
            c_status = f"({cx}, {cy})" if c_detected else "Not detected"
        else:
            c_status = "N/A (no ref)"
        m_status = f"({mx}, {my})" if m_detected else "Not detected"
        
        # Truncate long names
        display_name = tc['name'][:20] if len(tc['name']) > 20 else tc['name']
        print(f"{display_name:<22} {c_status:<18} {m_status:<18}")
        
        # Store result
        results.append({
            "test_name": tc["name"],
            "source": tc.get("source", "Sample-Images"),
            "expected_note": tc["expected_note"],
            "is_black_key": tc["is_black_key"],
            "has_reference": has_reference,
            "custom_detected": c_detected if has_reference else None,
            "custom_x": cx,
            "custom_y": cy,
            "custom_time_ms": c_time * 1000 if has_reference else None,
            "mediapipe_detected": m_detected,
            "mediapipe_x": mx,
            "mediapipe_y": my,
            "mediapipe_time_ms": m_time * 1000,
            "mediapipe_confidence": m_conf,
        })
        
        # Create comparison image
        comparison_img = create_comparison_image(
            pressed_img, custom_result, mediapipe_result, display_name
        )
        # Sanitize filename (remove special chars)
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in tc["name"])
        output_path = OUTPUT_DIR / f"comparison_{safe_name}.png"
        cv2.imwrite(str(output_path), comparison_img)
    
    # Print summary
    total_cases = len(test_cases)
    paired_cases = len(custom_times)  # Only images with reference
    
    print(f"\n{'='*60}")
    print("SUMMARY METRICS")
    print(f"{'='*60}")
    print()
    
    print(f"{'Metric':<30} {'Custom IP':<15} {'MediaPipe':<15}")
    print(f"{'-'*60}")
    
    # Detection rate (Custom IP only for paired images)
    if paired_cases > 0:
        c_rate = (custom_detections / paired_cases) * 100
        print(f"{'Detection Rate (paired)':<30} {c_rate:.1f}%{'':<9} ", end="")
    else:
        print(f"{'Detection Rate (paired)':<30} {'N/A':<15} ", end="")
    
    m_rate = (mediapipe_detections / total_cases) * 100
    print(f"{m_rate:.1f}%")
    
    # Average time
    if custom_times:
        c_avg_time = np.mean(custom_times) * 1000
        print(f"{'Avg Processing Time':<30} {c_avg_time:.1f}ms{'':<8} ", end="")
    else:
        print(f"{'Avg Processing Time':<30} {'N/A':<15} ", end="")
    
    m_avg_time = np.mean(mediapipe_times) * 1000
    print(f"{m_avg_time:.1f}ms")
    
    # Detections count
    print(f"{'Successful (Custom/paired)':<30} {custom_detections}/{paired_cases}")
    print(f"{'Successful (MediaPipe/all)':<30} {'':<15} {mediapipe_detections}/{total_cases}")
    print(f"\n{'Total test cases':<30} {total_cases} ({paired_cases} paired + {total_cases - paired_cases} captured)")
    
    print()
    print(f"{'='*60}")
    print("ANALYSIS")
    print(f"{'='*60}")
    print()
    
    # Strengths and Weaknesses
    print("Custom IP Strengths:")
    print("  + Uses background subtraction (works well with reference image)")
    print("  + Fine-tuned for piano key detection context")
    print("  + No external DNN dependency")
    print()
    print("Custom IP Weaknesses:")
    print("  - Requires reference (unpressed) image")
    print("  - Sensitive to lighting changes between captures")
    print("  - Pure Python implementation is slower")
    print()
    print("MediaPipe DNN Strengths:")
    print("  + No reference image needed")
    print("  + Robust hand detection trained on large dataset")
    print("  + Optimized C++ backend")
    print("  + Provides multiple hand landmarks, not just fingertip")
    print()
    print("MediaPipe DNN Weaknesses:")
    print("  - May not detect hands in unusual angles")
    print("  - Generic model, not piano-specific")
    print("  - External dependency required")
    print()
    
    # Save CSV
    csv_path = OUTPUT_DIR / RESULTS_CSV
    with open(csv_path, 'w', newline='') as f:
        if results:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
    
    print(f"[INFO] Results saved to: {csv_path}")
    print(f"[INFO] Comparison images saved to: {OUTPUT_DIR}/")
    print()
    
    return results


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    run_comparison()
