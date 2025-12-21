import cv2
import numpy as np

def threshold_otsu(diff_image):
    """
    Automatically find the cutoff between "Background" and "Finger" using Otsu's method.
    Includes a 'safety floor' to ignore shadows.
    """
    # Ensure input is uint8
    if diff_image.dtype != np.uint8:
        diff_image = diff_image.astype(np.uint8)
        
    # Calculate histogram
    hist, bin_edges = np.histogram(diff_image, bins=256, range=(0, 256))
    total_pixels = diff_image.size

    current_max_variance = 0
    threshold = 0
    sum_total = np.dot(np.arange(256), hist)
    sum_background = 0
    weight_background = 0

    # Iterate through all possible thresholds
    for t in range(256):
        weight_background += hist[t]
        if weight_background == 0:
            continue
        weight_foreground = total_pixels - weight_background
        if weight_foreground == 0:
            break

        sum_background += t * hist[t]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground

        # Between class variance
        variance_between = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2

        if variance_between > current_max_variance:
            current_max_variance = variance_between
            threshold = t

    # --- SHADOW FIX: Minimum Threshold Floor ---
    # Shadows are often gray (value ~20-40). Fingers are white (>60).
    # If Otsu picks a very low number (because the image is mostly black),
    # we force it up to 45 to ensure we kill the shadows.
    if threshold < 45:
        threshold = 45
    # -------------------------------------------

    # Create binary image based on threshold
    binary = np.where(diff_image >= threshold, 255, 0).astype(np.uint8)
    
    return binary

def morphological_ops(binary_image):
    """
    Performs Aggressive Erosion (2 passes) followed by Dilation (2 passes).
    Removes thin lines and noise spots.
    """
    binary_bool = (binary_image > 0)
    
    # Pad once to handle borders
    padded = np.pad(binary_bool, (2, 2), mode='constant', constant_values=0)
    
    # --- PASS 1: EROSION ---
    # Shift views
    p1 = padded[1:-1, 1:-1] # Center
    
    # Check neighbors for Pass 1
    # We use slices to simulate shifting
    # For a 3x3 kernel, we need to check neighbors
    # Note: Since we padded by 2, we have room to shift twice
    
    # Manual NumPy Erosion (Pass 1)
    # Checks Center, Up, Down, Left, Right
    e1 = (padded[2:-2, 2:-2] &   # Center
          padded[1:-3, 2:-2] &   # Up
          padded[3:-1, 2:-2] &   # Down
          padded[2:-2, 1:-3] &   # Left
          padded[2:-2, 3:-1])    # Right
          
    # --- PASS 2: EROSION (Aggressive) ---
    # We perform erosion again on the result of e1
    # We need to re-pad e1 or be clever with slicing.
    # Easiest way "from scratch" without complex slicing math is just to pad again locally
    # But since we padded by 2 initially, we can shift the views of e1? 
    # Actually, simpler is just to re-pad the intermediate result.
    
    e1_padded = np.pad(e1, (1, 1), mode='constant', constant_values=0)
    
    e2 = (e1_padded[1:-1, 1:-1] & 
          e1_padded[:-2, 1:-1] & 
          e1_padded[2:, 1:-1] & 
          e1_padded[1:-1, :-2] & 
          e1_padded[1:-1, 2:])
    
    # --- DILATION (Restore Size) ---
    # We eroded twice, so we dilate twice to get the size back.
    
    d1_padded = np.pad(e2, (1, 1), mode='constant', constant_values=0)
    d1 = (d1_padded[1:-1, 1:-1] | 
          d1_padded[:-2, 1:-1] | 
          d1_padded[2:, 1:-1] | 
          d1_padded[1:-1, :-2] | 
          d1_padded[1:-1, 2:])
          
    d2_padded = np.pad(d1, (1, 1), mode='constant', constant_values=0)
    d2 = (d2_padded[1:-1, 1:-1] | 
          d2_padded[:-2, 1:-1] | 
          d2_padded[2:, 1:-1] | 
          d2_padded[1:-1, :-2] | 
          d2_padded[1:-1, 2:])

    return (d2.astype(np.uint8)) * 255

def find_contours_ccl(binary_image):
    """
    Finds the largest object (the hand) and returns the fingertip coordinates.
    Includes Border Cleaning to remove warping artifacts.
    """
    h, w = binary_image.shape
    
    # --- FIX: Clean the Borders ---
    # Set the outer 30 pixels to Black (0) to remove edge noise/artifacts
    margin = 30
    binary_image[0:margin, :] = 0  # Top
    binary_image[h-margin:h, :] = 0 # Bottom
    binary_image[:, 0:margin] = 0  # Left
    binary_image[:, w-margin:w] = 0 # Right
    # -------------------------------
    
    # 1. Find contours
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
        
    # 2. Find largest contour (The Hand)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # 3. Filter by size (Ignore dust)
    if cv2.contourArea(largest_contour) < 200:
        return None

    # 4. Find Fingertip (Lowest Y point)
    points = largest_contour.reshape(-1, 2)
    lowest_point_index = np.argmax(points[:, 1])
    
    fingertip_x, fingertip_y = points[lowest_point_index]
    
    return (fingertip_x, fingertip_y)