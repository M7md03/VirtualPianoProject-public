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

def find_contours_ccl(binary_image, min_area=100):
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
        
    largest_label = max(label_counts, key=lambda k: len(label_counts[k]))
    blob_pixels = np.array(label_counts[largest_label])
    
    if len(blob_pixels) < min_area:
        return None
    
    # --- RESULT: Find Fingertip ---
    # We used to take just the lowest pixel, but that is unstable for black keys (shadows/angle).
    # New Logic: Take the average X of the bottom N pixels.
    
    # blob_pixels is [row, col]
    max_r = np.max(blob_pixels[:, 0])
    
    # Define bottom region (e.g. bottom 15 pixels)
    # Scale this if resolution changes significantly, but 15 is good for ~240p-480p relative to finger size
    bottom_threshold = max_r - 10 
    
    # Filter for pixels at the bottom
    bottom_pixels = blob_pixels[blob_pixels[:, 0] >= bottom_threshold]
    
    if len(bottom_pixels) > 0:
        # Average X (col)
        avg_c = np.mean(bottom_pixels[:, 1])
        fingertip_c = int(avg_c)
        fingertip_r = max_r
        
        # Calculate Proximity Metric: Width of the bottom section
        # A wider tip often implies a diffuse shadow (hovering), 
        # while a narrower tip implies hard contact (pressing).
        min_x = np.min(bottom_pixels[:, 1])
        max_x = np.max(bottom_pixels[:, 1])
        tip_width = max_x - min_x
    else:
        # Fallback (shouldn't happen given max_r logic)
        max_idx = np.argmax(blob_pixels[:, 0])
        fingertip_r, fingertip_c = blob_pixels[max_idx]
        tip_width = 0

    # Return as (x, y, width)
    return (fingertip_c, fingertip_r, int(tip_width))

def remove_small_blobs(binary_image, min_area=50):
    """
    Remove small speckles/noise from the binary mask using Connected Component Labeling.
    Keeps only components with size >= min_area.
    """
    # Reuse the same logic or use OpenCV's optimized function for preprocessing speed
    # Using OpenCV's connectedComponentsWithStats is much faster for this full-mask operation
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_image, connectivity=8)
    
    # stats: [x, y, w, h, area]
    # We want to keep labels where area >= min_area
    # Label 0 is background, so we usually ignore it or keep it as 0
    
    # Create output mask
    output = np.zeros_like(binary_image)
    
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            output[labels == i] = 255
            
    return output