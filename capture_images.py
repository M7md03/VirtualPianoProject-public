#!/usr/bin/env python3
"""
capture_images.py - Capture Flattened Piano Images

This script connects to the camera, applies the calibration/perspective transform,
and allows you to save flattened images for building a test dataset.

Usage:
    python3.11 capture_images.py

Controls:
    SPACE - Save current frame
    b     - Recapture background reference
    c     - Recalibrate
    q     - Quit
"""

import cv2
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from android_camera import AndroidCamera
from ip_core.preprocessing import convert_to_grayscale, noise_reduction
from ip_core.calibration import (
    detect_paper_and_piano, flatten_piano, refine_piano_crop,
    iterative_tilt_correction, crop_to_content, order_points
)


# ============================================================================
# Configuration
# ============================================================================

OUTPUT_DIR = Path("captured_images")
DEVICE = "/dev/video2"


# ============================================================================
# Calibration
# ============================================================================

def compute_rotation_matrix(w, h, angle):
    """Helper to compute 3x3 rotation matrix"""
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    
    M_3x3 = np.eye(3, dtype=np.float32)
    M_3x3[:2] = M
    return M_3x3, new_w, new_h


def perform_calibration(frame):
    """Perform full calibration and return transformation matrix."""
    print("[CALIB] Starting calibration...")
    img = frame.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    try:
        paper_corners, piano_corners = detect_paper_and_piano(gray)
        
        flat, M1 = flatten_piano(img, piano_corners, return_matrix=True)
        h1, w1 = flat.shape[:2]
        
        flat, M2 = refine_piano_crop(flat, return_matrix=True)
        h2, w2 = flat.shape[:2]
        
        flat, angle = iterative_tilt_correction(flat, return_angle=True)
        M3, w3, h3 = compute_rotation_matrix(w2, h2, angle)
        
        flat, (cx, cy, cw, ch) = crop_to_content(flat, border_margin=3, return_box=True)
        M4 = np.array([
            [1, 0, -cx],
            [0, 1, -cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        M_total = M4 @ M3 @ M2 @ M1
        final_w, final_h = cw, ch
        
        print(f"[CALIB] Success! Output size: {final_w}x{final_h}")
        return M_total, (final_w, final_h)
        
    except Exception as e:
        print(f"[CALIB] Error: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def load_calibration(filepath="keys/piano_calibration.npz"):
    """Load existing calibration data."""
    if not os.path.exists(filepath):
        print(f"[WARN] Calibration file not found: {filepath}")
        return None, None
    
    data = np.load(filepath)
    if 'perspective_matrix' in data and 'target_size' in data:
        return data['perspective_matrix'], tuple(data['target_size'])
    
    return None, None


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 50)
    print("  Piano Image Capture Tool")
    print("=" * 50)
    
    # Create output directory
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"[INFO] Images will be saved to: {OUTPUT_DIR}/")
    
    # Load calibration
    print("[INFO] Loading calibration...")
    M, target_size = load_calibration()
    
    if M is None:
        print("[INFO] No calibration found. Will calibrate on first frame.")
    else:
        print(f"[INFO] Calibration loaded. Target size: {target_size}")
    
    # Open camera
    try:
        cam = AndroidCamera(device=DEVICE)
    except RuntimeError as e:
        print(f"[ERROR] Could not open camera: {e}")
        return
    
    # Create subdirectories for organized output
    raw_dir = OUTPUT_DIR / "raw"
    flat_dir = OUTPUT_DIR / "flattened"
    raw_dir.mkdir(exist_ok=True)
    flat_dir.mkdir(exist_ok=True)
    
    image_count = 0
    background_frame = None  # Store background for pairing
    
    print("\nControls:")
    print("  SPACE - Save current frame (both raw + flattened)")
    print("  b     - Capture background/reference (both versions)")
    print("  c     - Recalibrate")
    print("  q     - Quit")
    print()
    
    while True:
        frame = cam.read()
        if frame is None:
            print("[WARN] No frame")
            continue
        
        # Apply calibration if available
        warped = None
        if M is not None and target_size is not None:
            maxW, maxH = target_size
            if maxW > 0 and maxH > 0:
                warped = cv2.warpPerspective(frame, M, (maxW, maxH))
                display = warped.copy()
                
                # Add overlay text
                status = f"Saved: {image_count}"
                if background_frame is not None:
                    status += " (BG ready)"
                cv2.putText(display, f"{status} | SPACE=Save | b=BG | c=Calib | q=Quit",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                display = frame.copy()
                cv2.putText(display, "Invalid calibration. Press 'c' to recalibrate.",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            display = frame.copy()
            cv2.putText(display, "No calibration. Press 'c' to calibrate.",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.imshow("Piano Capture", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
            
        elif key == ord(' ') or key == 32:
            # Save BOTH raw and flattened images
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Always save raw (for MediaPipe)
            raw_file = raw_dir / f"pressed_{timestamp}.png"
            cv2.imwrite(str(raw_file), frame)
            print(f"[SAVED RAW] {raw_file}")
            
            # Save flattened if calibration available
            if warped is not None:
                flat_file = flat_dir / f"pressed_{timestamp}.png"
                cv2.imwrite(str(flat_file), warped)
                print(f"[SAVED FLAT] {flat_file}")
            
            image_count += 1
                
        elif key == ord('b'):
            # Save as background/reference (BOTH versions)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save raw background
            raw_bg = raw_dir / f"background_{timestamp}.png"
            cv2.imwrite(str(raw_bg), frame)
            print(f"[SAVED RAW BG] {raw_bg}")
            
            # Save flattened background
            if warped is not None:
                flat_bg = flat_dir / f"background_{timestamp}.png"
                cv2.imwrite(str(flat_bg), warped)
                background_frame = warped.copy()
                print(f"[SAVED FLAT BG] {flat_bg}")
            
            print("[INFO] Background captured! Now capture 'pressed' frames.")
                
        elif key == ord('c'):
            # Recalibrate
            new_M, new_size = perform_calibration(frame)
            if new_M is not None:
                M = new_M
                target_size = new_size
                print("[INFO] Calibration updated!")
    
    cam.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Saved {image_count} image pairs to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
