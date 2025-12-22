import cv2
import numpy as np

def threshold_otsu(diff_image):
    """
    Automatically find the cutoff between "Background" and "Finger" using Otsu's method.
    Includes a 'safety floor' to ignore shadows.
    """
    if diff_image.dtype != np.uint8:
        diff_image = diff_image.astype(np.uint8)
        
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

        variance_between = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2

        if variance_between > current_max_variance:
            current_max_variance = variance_between
            threshold = t

    if threshold < 50:
        threshold = 50
    binary = np.where(diff_image >= threshold, 255, 0).astype(np.uint8)
    
    return binary

def morphological_ops(binary_image):
    """
    Performs Aggressive Erosion (2 passes) followed by Dilation (2 passes).
    Removes thin lines and noise spots.
    """
    binary_bool = (binary_image > 0)
    
    padded = np.pad(binary_bool, (2, 2), mode='constant', constant_values=0)
    
    center = padded[2:-2, 2:-2]
    up     = padded[1:-3, 2:-2]
    down   = padded[3:-1, 2:-2]
    left   = padded[2:-2, 1:-3]
    right  = padded[2:-2, 3:-1]
    
    e1 = (center & up & down & left & right)
          
    e1_padded = np.pad(e1, (1, 1), mode='constant', constant_values=0)
    
    e2 = (e1_padded[1:-1, 1:-1] & 
          e1_padded[:-2, 1:-1] & 
          e1_padded[2:, 1:-1] & 
          e1_padded[1:-1, :-2] & 
          e1_padded[1:-1, 2:])
    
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
    
    margin = 5
    binary_image[0:margin, :] = 0
    binary_image[h-margin:h, :] = 0
    binary_image[:, 0:margin] = 0
    binary_image[:, w-margin:w] = 0
    
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
        
    largest_contour = max(contours, key=cv2.contourArea)
    
    if cv2.contourArea(largest_contour) < min_area:
        return None
    
    pts = largest_contour.reshape(-1, 2)
    
    max_y = np.max(pts[:, 1])
    bottom_threshold = max_y - 10 
    
    bottom_pixels = pts[pts[:, 1] >= bottom_threshold]
    
    if len(bottom_pixels) > 0:
        avg_x = np.mean(bottom_pixels[:, 0])
        fingertip_x = int(avg_x)
        fingertip_y = max_y
        
        min_x = np.min(bottom_pixels[:, 0])
        max_x = np.max(bottom_pixels[:, 0])
        tip_width = max_x - min_x
    else:
        max_idx = np.argmax(pts[:, 1])
        fingertip_x, fingertip_y = pts[max_idx]
        tip_width = 0

    return (fingertip_x, fingertip_y, int(tip_width))

def remove_small_blobs(binary_image, min_area=50):
    """
    Remove small speckles/noise from the binary mask using Connected Component Labeling.
    Keeps only components with size >= min_area.
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_image, connectivity=8)

    output = np.zeros_like(binary_image)
    
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            output[labels == i] = 255
            
    return output