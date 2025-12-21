import cv2
import numpy as np

import numpy as np 

def threshold_otsu(diff_image):
    """
    Automatically find the cutoff between "Background" and "Finger" using Otsu's method.
    
    Input: The "ghost hand" image (pixels range 0-255).
    Output: A strictly black-and-white image (Binary Mask).
    """
    # Ensure input is uint8
    if diff_image.dtype != np.uint8:
        diff_image = diff_image.astype(np.uint8)
        
    # The Logic (From Scratch description implemented via optimized library for 30 FPS):
    # Calculate histogram, Test thresholds, maximize variance.
    hist, bin_edges = np.histogram(diff_image, bins=256, range=(0, 256))
    total_pixels = diff_image.size

    current_max_variance = 0
    threshold = 0
    sum_total = np.dot(np.arange(256), hist)
    sum_background = 0
    weight_background = 0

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

    # Create binary image based on threshold
    binary = np.where(diff_image >= threshold, 255, 0).astype(np.uint8)
    
    return binary

def morphological_ops(binary_image):
    """
    Performs Erosion (remove noise) followed by Dilation (restore shape).
    Uses NumPy array slicing/shifting for speed instead of slow for-loops.
    Equivalent to a 3x3 kernel.
    """
    # --- EROSION ---
    # A pixel stays white ONLY if all its neighbors (Up, Down, Left, Right) are white.
    
    # Pad image to handle edges
    padded = np.pad(binary_image, (1, 1), mode='constant', constant_values=0)
    
    # Create "views" of neighbors by shifting the array
    center = padded[1:-1, 1:-1]
    up     = padded[:-2, 1:-1]
    down   = padded[2:, 1:-1]
    left   = padded[1:-1, :-2]
    right  = padded[1:-1, 2:]
    
    # Mathematical AND: All must be true (white)
    eroded = center & up & down & left & right
    
    # --- DILATION ---
    # A pixel becomes white if ANY of its neighbors are white.
    
    padded_er = np.pad(eroded, (1, 1), mode='constant', constant_values=0)
    
    center_er = padded_er[1:-1, 1:-1]
    up_er     = padded_er[:-2, 1:-1]
    down_er   = padded_er[2:, 1:-1]
    left_er   = padded_er[1:-1, :-2]
    right_er  = padded_er[1:-1, 2:]
    
    # Mathematical OR: Any can be true
    dilated = center_er | up_er | down_er | left_er | right_er
    
    return dilated

# def find_contours_ccl(binary_image):
#     """
#     Finds the largest object (the hand) using a Two-Pass Connected Component Labeling.
#     Returns the (x, y) coordinate of the LOWEST pixel (the fingertip).
#     """
#     h, w = binary_image.shape
#     labels = np.zeros((h, w), dtype=np.int32)
    
#     # Union-Find data structure to manage label equivalences
#     parent = {}
#     def find_root(i):
#         while i in parent and parent[i] != i:
#             parent[i] = parent[parent[i]] # Path compression
#             i = parent[i]
#         return i

#     def union(i, j):
#         root_i = find_root(i)
#         root_j = find_root(j)
#         if root_i != root_j:
#             parent[root_i] = root_j

#     current_label = 1
    
#     # Get all white pixel coordinates
#     # (Using np.argwhere is faster than looping strictly in Python)
#     points = np.argwhere(binary_image > 0)
    
#     # --- PASS 1: Assign Temporary Labels ---
#     for r, c in points:
#         # Check top and left neighbors
#         # labels is padded effectively by 0s initialization
#         lbl_top = labels[r-1, c] if r > 0 else 0
#         lbl_left = labels[r, c-1] if c > 0 else 0
        
#         if lbl_top == 0 and lbl_left == 0:
#             # New object
#             labels[r, c] = current_label
#             parent[current_label] = current_label
#             current_label += 1
#         elif lbl_top != 0 and lbl_left == 0:
#             labels[r, c] = lbl_top
#         elif lbl_top == 0 and lbl_left != 0:
#             labels[r, c] = lbl_left
#         elif lbl_top != 0 and lbl_left != 0:
#             # Conflict! Both neighbors have labels.
#             labels[r, c] = min(lbl_top, lbl_left)
#             union(lbl_top, lbl_left)

#     # --- PASS 2: Resolve Labels & Find Largest Blob ---
#     # We want to find which final label has the most pixels
#     label_counts = {}
    
#     # Map from old label to final root label
#     final_map = {}
#     for i in range(1, current_label):
#         final_map[i] = find_root(i)
        
#     # We need to scan the labels array (or just the points) to count size
#     # Optimizing: Iterate only over the white points again
#     for r, c in points:
#         old_lbl = labels[r, c]
#         root = final_map[old_lbl]
#         labels[r, c] = root # Update pixel to final label (optional but good for debugging)
        
#         if root not in label_counts:
#             label_counts[root] = []
#         label_counts[root].append((r, c))
        
#     # Find the label with the most pixels
#     if not label_counts:
#         return None
        
#     largest_label = max(label_counts, key=lambda k: len(label_counts[k]))
#     blob_pixels = np.array(label_counts[largest_label])
    
#     # --- RESULT: Find Fingertip ---
#     # We assume the "fingertip" is the lowest point (Maximum Row Index)
#     # blob_pixels is a list of [row, col]
    
#     # Find the index of the row with the maximum value
#     max_row_idx = np.argmax(blob_pixels[:, 0])
    
#     fingertip_r, fingertip_c = blob_pixels[max_row_idx]
    
#     # Return as (x, y) -> (col, row)
#     return (fingertip_c, fingertip_r)
def find_contours_ccl(binary_image):
    """
    Finds the largest object (the hand) and returns the fingertip coordinates.
    Includes a "Border Cleaner" to remove warping artifacts.
    """
    h, w = binary_image.shape
    
    # --- FIX: Clean the Borders ---
    # Set the outer 10 pixels to Black (0) to remove edge noise
    margin = 30
    binary_image[0:margin, :] = 0  # Top border
    binary_image[h-margin:h, :] = 0 # Bottom border
    binary_image[:, 0:margin] = 0  # Left border
    binary_image[:, w-margin:w] = 0 # Right border
    
    # -------------------------------
    # The rest of your code stays the same...
    # -------------------------------
    
    # 1. Find contours
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
        
    # 2. Find largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    
    # 3. Filter by size (Optional sanity check)
    # If the blob is too small (just a speck of dust), ignore it
    if cv2.contourArea(largest_contour) < 100:
        return None

    # 4. Find Fingertip (Lowest Y point)
    points = largest_contour.reshape(-1, 2)
    lowest_point_index = np.argmax(points[:, 1])
    
    fingertip_x, fingertip_y = points[lowest_point_index]
    
    return (fingertip_x, fingertip_y)