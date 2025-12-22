import cv2
import numpy as np


def order_points(points):
    pts = np.array(points, dtype=np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

def refine_separators(xs, edge_image, gray_image=None, search_radius=6, bottom_ratio=0.45):
    """Snap separator positions to local edge-energy maxima near key gaps."""
    # Convert to plain integers
    xs_int = [int(x) for x in xs]
    
    if len(xs_int) <= 2:
        return xs_int

    h, w = edge_image.shape[:2]
    xs_sorted = sorted(set(max(0, min(w-1, x)) for x in xs_int))

    start_y = int((1.0 - bottom_ratio) * h)
    start_y = max(0, min(h - 1, start_y))
    roi = edge_image[start_y:, :].astype(np.float32)

    if roi.size == 0:
        return xs_sorted

    column_energy = np.sum(roi, axis=0)
    kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
    column_energy = np.convolve(column_energy, kernel / kernel.sum(), mode="same")

    refined = [xs_sorted[0]]
    for x in xs_sorted[1:-1]:
        left = max(0, x - search_radius)
        right = min(w - 1, x + search_radius)
        if left >= right:
            refined.append(x)
            continue
        window = column_energy[left : right + 1]
        if window.size == 0:
            refined.append(x)
            continue
        best_offset = int(np.argmax(window))
        refined.append(int(left + best_offset))

    refined.append(xs_sorted[-1])
    return sorted(refined)

def _approximate_quadrilateral(contour):
    perimeter = cv2.arcLength(contour, True)
    best_extra = None

    for ratio in np.linspace(0.01, 0.08, 12):
        approx = cv2.approxPolyDP(contour, ratio * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
        if len(approx) > 4:
            best_extra = approx

    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)

    for ratio in np.linspace(0.01, 0.12, 12):
        approx = cv2.approxPolyDP(hull, ratio * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
        if len(approx) > 4:
            best_extra = approx

    if best_extra is not None and len(best_extra) >= 4:
        pts = best_extra.reshape(-1, 2).astype(np.float32)
        center = pts.mean(axis=0)
        order = np.argsort(np.linalg.norm(pts - center, axis=1))
        idx = order[-4:]
        return pts[idx]

    rect = cv2.minAreaRect(contour)
    return cv2.boxPoints(rect).astype(np.float32)


def _extract_largest_contour(binary_mask):
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No contours found")
    return max(contours, key=cv2.contourArea)


def find_paper_bbox(gray):
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    kernel = np.ones((13, 13), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contour = _extract_largest_contour(binary)
    x, y, w, h = cv2.boundingRect(contour)
    return x, y, w, h


def find_paper_corners(gray):
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    kernel = np.ones((13, 13), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contour = _extract_largest_contour(binary)
    corners = _approximate_quadrilateral(contour)
    return order_points(corners)


def find_piano_bbox_inside_paper(gray_paper):
    T = np.percentile(gray_paper, 35)
    mask = gray_paper < T
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise RuntimeError("Piano not found inside paper")
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    pad = 5
    return (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(gray_paper.shape[1] - 1, x1 + pad) - max(0, x0 - pad),
        min(gray_paper.shape[0] - 1, y1 + pad) - max(0, y0 - pad),
    )


def _find_piano_corners_warped(warped_gray):
    """
    Find the inner piano rectangle (keyboard area only) within the warped paper.
    Uses dark region detection to find the black keys and determine the keyboard extent.
    """
    h, w = warped_gray.shape[:2]
    
    # Method 1: Find keyboard by detecting dark regions (black keys)
    # Black keys are the darkest parts of the keyboard
    blur = cv2.GaussianBlur(warped_gray, (5, 5), 0)
    
    # Use a low threshold to find dark regions (black keys and borders)
    dark_thresh = np.percentile(blur, 25)
    dark_mask = blur < dark_thresh
    
    # Find vertical strips of darkness (black keys are vertical)
    # Apply morphological operations to connect black keys
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
    dark_mask_uint8 = (dark_mask * 255).astype(np.uint8)
    dark_connected = cv2.morphologyEx(dark_mask_uint8, cv2.MORPH_CLOSE, kernel_v)
    
    # Find bounding box of dark regions
    ys, xs = np.where(dark_connected > 0)
    
    if len(xs) > 100:  # Enough dark pixels found
        # Get the extent of dark regions
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        
        # The keyboard should span most of the width where black keys exist
        # Add some padding and ensure we capture the full keyboard width
        
        # Find the vertical extent more precisely by looking for consistent dark columns
        col_sums = np.sum(dark_connected, axis=0)
        threshold = np.percentile(col_sums[col_sums > 0], 30) if np.any(col_sums > 0) else 0
        
        dark_cols = np.where(col_sums > threshold)[0]
        if len(dark_cols) > 10:
            # Find leftmost and rightmost significant dark columns
            left_x = dark_cols[0]
            right_x = dark_cols[-1]
            
            # The keyboard likely extends a bit beyond the black keys
            # Find the actual right edge by looking for the keyboard border
            key_width_estimate = (right_x - left_x) / 5  # Rough estimate of one key width
            
            # For left side, add a small margin
            left_x = max(0, int(left_x - key_width_estimate * 0.5))
            
            # For right side, find the actual vertical border using edge detection
            # Look for a strong vertical edge to the right of the last black key
            edges = cv2.Canny(blur, 50, 150)
            
            search_start = right_x
            search_end = min(w - 1, right_x + int(key_width_estimate * 1.5))
            
            # Sum up vertical edge strength in each column
            # The keyboard border should show as a strong vertical edge
            best_right = search_end  # Default to search end
            max_edge_strength = 0
            
            for scan_x in range(search_start, search_end):
                # Count edge pixels in this column (in the vertical key region)
                col_edges = edges[y_min:y_max, scan_x]
                edge_strength = np.sum(col_edges)
                
                # The keyboard border is a strong vertical line - find it
                if edge_strength > max_edge_strength:
                    max_edge_strength = edge_strength
                    best_right = scan_x
            
            # Use the detected border, but don't go past it
            right_x = best_right
        else:
            left_x, right_x = x_min, x_max
        
        # For vertical extent, find where dark regions consistently appear
        row_sums = np.sum(dark_connected, axis=1)
        dark_rows = np.where(row_sums > np.max(row_sums) * 0.1)[0]
        if len(dark_rows) > 5:
            top_y = dark_rows[0]
            bottom_y = dark_rows[-1]
            
            # Add small margin for the white key bases
            bottom_y = min(h - 1, bottom_y + 10)
        else:
            top_y, bottom_y = y_min, y_max
        
        # Ensure valid rectangle
        if right_x > left_x + 50 and bottom_y > top_y + 30:
            return order_points(np.array([
                [left_x, top_y],
                [right_x, top_y],
                [right_x, bottom_y],
                [left_x, bottom_y]
            ], dtype=np.float32))
    
    # Method 2: Edge detection fallback
    edges = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    # Find all contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find rectangular contours that could be the piano border
        best_rect = None
        best_score = 0
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.15 * w * h:
                continue
            
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect)
            rect_area = rect[1][0] * rect[1][1]
            if rect_area > 0:
                rectangularity = area / rect_area
                score = area * rectangularity
                if score > best_score:
                    best_score = score
                    best_rect = box
        
        if best_rect is not None:
            return order_points(best_rect.astype(np.float32))
    
    # Method 3: Use Hough lines to find the piano border
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                            minLineLength=int(0.2 * min(h, w)), maxLineGap=20)
    
    if lines is not None:
        h_lines = []
        v_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            
            if angle < 20 or angle > 160:
                h_lines.append((min(y1, y2), min(x1, x2), max(x1, x2)))
            elif 70 < angle < 110:
                v_lines.append((min(x1, x2), min(y1, y2), max(y1, y2)))
        
        if h_lines:
            h_lines.sort(key=lambda l: l[0])
            top_y = h_lines[0][0]
            bottom_y = h_lines[-1][0]
        else:
            top_y, bottom_y = 0, h - 1
            
        if v_lines:
            v_lines.sort(key=lambda l: l[0])
            left_x = v_lines[0][0]
            right_x = v_lines[-1][0]
        else:
            left_x, right_x = 0, w - 1
        
        if right_x > left_x + 50 and bottom_y > top_y + 30:
            return order_points(np.array([
                [left_x, top_y],
                [right_x, top_y],
                [right_x, bottom_y],
                [left_x, bottom_y]
            ], dtype=np.float32))
    
    # Final fallback: use dark region bounding box or full image
    x, y, bw, bh = find_piano_bbox_inside_paper(warped_gray)
    return order_points(np.array([
        [x, y],
        [x + bw, y],
        [x + bw, y + bh],
        [x, y + bh]
    ], dtype=np.float32))




def find_piano_corners(gray_piano):
    return _find_piano_corners_warped(gray_piano)


def detect_paper_and_piano(gray):
    if len(gray.shape) == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    paper_rect = find_paper_corners(gray)

    widthA = np.linalg.norm(paper_rect[2] - paper_rect[3])
    widthB = np.linalg.norm(paper_rect[1] - paper_rect[0])
    heightA = np.linalg.norm(paper_rect[1] - paper_rect[2])
    heightB = np.linalg.norm(paper_rect[0] - paper_rect[3])
    maxWidth = int(max(widthA, widthB))
    maxHeight = int(max(heightA, heightB))
    maxWidth = max(maxWidth, 1)
    maxHeight = max(maxHeight, 1)

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(paper_rect, dst)
    warped_gray = cv2.warpPerspective(gray, M, (maxWidth, maxHeight))

    piano_rect_warp = _find_piano_corners_warped(warped_gray)
    warped_area = warped_gray.shape[0] * warped_gray.shape[1]
    poly_area = cv2.contourArea(piano_rect_warp.reshape(-1, 1, 2))
    unique_pts = np.unique(np.round(piano_rect_warp, 2), axis=0)

    if unique_pts.shape[0] < 4 or poly_area < 0.1 * warped_area:
        x, y, w, h = find_piano_bbox_inside_paper(warped_gray)
        piano_rect_warp = order_points(np.array([
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h],
        ], dtype=np.float32))

    invM = cv2.getPerspectiveTransform(dst, paper_rect)
    piano_rect = cv2.perspectiveTransform(piano_rect_warp.reshape(-1, 1, 2), invM)
    piano_rect = piano_rect.reshape(4, 2).astype(np.float32)

    return order_points(paper_rect), order_points(piano_rect)


def flatten_piano(image, corners, return_matrix=False):
    rect = order_points(corners)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    maxWidth = max(maxWidth, 1)
    maxHeight = max(maxHeight, 1)

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    
    if return_matrix:
        return warped, M
    return warped


def detect_tilt_angle(gray_img):
    """
    Detect the tilt angle of the piano by analyzing both horizontal and vertical lines.
    Returns the angle in degrees that needs to be corrected.
    """
    h, w = gray_img.shape[:2]
    
    # Edge detection
    blur = cv2.GaussianBlur(gray_img, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    # Find lines using HoughLinesP
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80,
                            minLineLength=int(min(h, w) * 0.2), maxLineGap=15)
    
    if lines is None:
        return 0.0
    
    h_angles = []  # Angles of horizontal lines (should be 0)
    v_angles = []  # Angles of vertical lines (should be 90)
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
        
        # Calculate angle from horizontal
        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
        
        # Classify as horizontal or vertical
        if abs(angle) < 30 or abs(angle) > 150:  # Near horizontal
            # Normalize to -30 to 30 range
            if angle > 150:
                angle -= 180
            elif angle < -150:
                angle += 180
            h_angles.append((angle, length))
        elif 60 < abs(angle) < 120:  # Near vertical
            # Convert to deviation from 90
            if angle > 0:
                angle = angle - 90
            else:
                angle = angle + 90
            v_angles.append((angle, length))
    
    # Weight angles by line length
    total_angle = 0.0
    total_weight = 0.0
    
    for angle, length in h_angles:
        total_angle += angle * length
        total_weight += length
    
    for angle, length in v_angles:
        total_angle += angle * length
        total_weight += length
    
    if total_weight > 0:
        return total_angle / total_weight
    
    return 0.0


def rotate_image(image, angle, border_color=(255, 255, 255)):
    """
    Rotate image by given angle (in degrees) around its center.
    """
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    
    # Get rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Calculate new image bounds
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    
    # Adjust rotation matrix for new bounds
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    
    # Perform rotation
    if len(image.shape) == 3:
        rotated = cv2.warpAffine(image, M, (new_w, new_h), 
                                  borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=border_color)
    else:
        rotated = cv2.warpAffine(image, M, (new_w, new_h),
                                  borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=border_color[0] if isinstance(border_color, tuple) else border_color)
    
    return rotated


def iterative_tilt_correction(image, max_iterations=5, angle_threshold=0.3, return_angle=False):
    """
    Iteratively correct tilt until lines are horizontal/vertical.
    
    Args:
        image: Input image (color or grayscale)
        max_iterations: Maximum number of correction iterations
        angle_threshold: Stop when angle is below this (in degrees)
    
    Returns:
        Corrected image
    """
    corrected = image.copy()
    total_angle = 0.0
    
    for i in range(max_iterations):
        # Get grayscale for analysis
        if len(corrected.shape) == 3:
            gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
        else:
            gray = corrected
        
        # Detect tilt
        angle = detect_tilt_angle(gray)
        
        print(f"  [TILT] Iteration {i+1}: detected angle = {angle:.2f}°")
        
        # Check if we're done
        if abs(angle) < angle_threshold:
            print(f"  [TILT] Converged! Final angle < {angle_threshold}°")
            break
        
        # Apply rotation correction
        corrected = rotate_image(corrected, angle)
        total_angle += angle
    
    print(f"  [TILT] Total rotation applied: {total_angle:.2f}°")
    
    print(f"  [TILT] Total rotation applied: {total_angle:.2f}°")
    
    if return_angle:
        return corrected, total_angle
    return corrected


def crop_to_content(image, border_margin=5, return_box=False):
    """
    Crop image to remove white/empty borders, keeping only the content.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Find non-white pixels (content)
    # Use a threshold slightly below white
    _, binary = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
    
    # Find bounding box of content
    coords = cv2.findNonZero(binary)
    if coords is None:
        return image
    
    x, y, w, h = cv2.boundingRect(coords)
    
    # Add small margin
    x = max(0, x - border_margin)
    y = max(0, y - border_margin)
    w = min(image.shape[1] - x, w + 2 * border_margin)
    h = min(image.shape[0] - y, h + 2 * border_margin)
    
    if return_box:
        return image[y:y+h, x:x+w], (x, y, w, h)
    return image[y:y+h, x:x+w]


def find_keyboard_corners(gray_img):
    """
    Find the 4 corners of the actual piano keyboard rectangle.
    Detects the inner border containing just the piano keys.
    
    Returns: 4 corner points as numpy array [TL, TR, BR, BL], or None if not found
    """
    h, w = gray_img.shape[:2]
    
    # Edge detection with multiple thresholds for robustness
    blur = cv2.GaussianBlur(gray_img, (5, 5), 0)
    
    # Use adaptive threshold to find dark lines on light background
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 21, 5)
    
    # Also get Canny edges
    edges = cv2.Canny(blur, 30, 100)
    
    # Combine both
    combined = cv2.bitwise_or(thresh, edges)
    
    # Morphological operations to connect lines
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    
    horizontal = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_h)
    vertical = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_v)
    combined = cv2.bitwise_or(horizontal, vertical)
    
    # Find contours - the keyboard should be the largest rectangular contour
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_corners = None
    best_score = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.1 * w * h:  # Skip small contours
            continue
        
        # Approximate to polygon
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        
        if len(approx) == 4:
            # Check if it's roughly rectangular (not too skewed)
            pts = approx.reshape(4, 2)
            corners = order_points(pts.astype(np.float32))
            
            # Calculate aspect ratio - piano should be wider than tall
            width = np.linalg.norm(corners[1] - corners[0])
            height = np.linalg.norm(corners[3] - corners[0])
            
            if width > height * 1.5:  # Piano is wider than tall
                score = area
                if score > best_score:
                    best_score = score
                    best_corners = corners
    
    if best_corners is not None:
        print(f"  [CORNER] Found keyboard rectangle from contour")
        return best_corners
    
    # Fallback: Use line detection
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50,
                            minLineLength=int(0.15 * min(h, w)), maxLineGap=15)
    
    if lines is None:
        return None
    
    # Collect vertical and horizontal lines
    v_lines = []  # (x_avg, y_min, y_max, angle, length)
    h_lines = []  # (y_avg, x_min, x_max, angle, length)
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
        if length < 30:
            continue
            
        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
        
        if 60 < abs(angle) < 120:  # Vertical
            x_avg = (x1 + x2) / 2
            y_min, y_max = min(y1, y2), max(y1, y2)
            v_lines.append((x_avg, y_min, y_max, angle, length))
        elif abs(angle) < 30 or abs(angle) > 150:  # Horizontal
            y_avg = (y1 + y2) / 2
            x_min, x_max = min(x1, x2), max(x1, x2)
            # Normalize angle to -30 to 30 range
            if angle > 150:
                angle -= 180
            elif angle < -150:
                angle += 180
            h_lines.append((y_avg, x_min, x_max, angle, length))
    
    # Find left border (first strong vertical line from left, but not at edge)
    v_lines.sort(key=lambda l: l[0])
    left_x, left_y_min, left_y_max = 0, 0, h-1
    for x_avg, y_min, y_max, angle, length in v_lines:
        if x_avg < w * 0.08:  # Skip lines at very left edge
            continue
        if length > h * 0.4 or (y_max - y_min) > h * 0.4:
            left_x = int(x_avg)
            left_y_min, left_y_max = int(y_min), int(y_max)
            break
    
    # Find right border - look for the ACTUAL right edge, not internal separators
    # The right edge should be close to the image boundary
    right_x, right_y_min, right_y_max = w-1, 0, h-1
    
    # First, look for a vertical line very close to the right edge (the actual border)
    for x_avg, y_min, y_max, angle, length in reversed(v_lines):
        # Look for lines in the rightmost 10% of the image
        if x_avg > w * 0.90 and (length > h * 0.3 or (y_max - y_min) > h * 0.3):
            right_x = int(x_avg)
            right_y_min, right_y_max = int(y_min), int(y_max)
            print(f"  [CORNER] Found right border at x={right_x} (near edge)")
            break
    else:
        # If no line found near edge, just use the image width minus small margin
        # This ensures we don't cut off the rightmost key
        right_x = w - 5
        print(f"  [CORNER] Using image edge as right border: x={right_x}")
    
    # Find top and bottom borders WITH their angles
    h_lines.sort(key=lambda l: l[0])
    
    top_y, top_angle = 0, 0
    for y_avg, x_min, x_max, angle, length in h_lines:
        if y_avg < h * 0.03:
            continue
        if length > w * 0.25 or (x_max - x_min) > w * 0.25:
            top_y = int(y_avg)
            top_angle = angle
            break
    
    bottom_y, bottom_angle = h-1, 0
    for y_avg, x_min, x_max, angle, length in reversed(h_lines):
        if y_avg > h * 0.97:
            continue
        if length > w * 0.25 or (x_max - x_min) > w * 0.25:
            bottom_y = int(y_avg)
            bottom_angle = angle
            break
    
    # Calculate corner positions considering the tilt
    # Top line tilt affects top-left and top-right y positions
    top_tilt = np.tan(np.radians(top_angle)) if abs(top_angle) > 0.1 else 0
    bottom_tilt = np.tan(np.radians(bottom_angle)) if abs(bottom_angle) > 0.1 else 0
    
    # Calculate y positions at left_x and right_x
    mid_x = (left_x + right_x) / 2
    
    tl_y = top_y + top_tilt * (left_x - mid_x)
    tr_y = top_y + top_tilt * (right_x - mid_x)
    bl_y = bottom_y + bottom_tilt * (left_x - mid_x)
    br_y = bottom_y + bottom_tilt * (right_x - mid_x)
    
    corners = np.array([
        [left_x, tl_y],    # Top-left
        [right_x, tr_y],   # Top-right
        [right_x, br_y],   # Bottom-right
        [left_x, bl_y]     # Bottom-left
    ], dtype=np.float32)
    
    print(f"  [CORNER] Line-based: L={left_x}, R={right_x}, T={top_y}, B={bottom_y}")
    print(f"  [CORNER] Top tilt: {top_angle:.2f}°, Bottom tilt: {bottom_angle:.2f}°")
    
    return order_points(corners)


def refine_piano_crop(flat_img, return_matrix=False):
    """
    Refine the flattened piano image to crop out decorative elements
    and get just the keyboard area with proper straightening.
    Applies perspective transform to make the keyboard perfectly rectangular.
    """
    if len(flat_img.shape) == 3:
        gray = cv2.cvtColor(flat_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = flat_img.copy()
        flat_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    h, w = gray.shape[:2]
    
    # Try to find the keyboard corners
    corners = find_keyboard_corners(gray)
    
    if corners is not None:
        # Check if corners form a valid quadrilateral
        area = cv2.contourArea(corners.reshape(-1, 1, 2))
        if area > 0.1 * w * h:
            # Calculate output dimensions
            tl, tr, br, bl = corners
            
            width_top = np.linalg.norm(tr - tl)
            width_bottom = np.linalg.norm(br - bl)
            height_left = np.linalg.norm(bl - tl)
            height_right = np.linalg.norm(br - tr)
            
            out_w = int(max(width_top, width_bottom))
            out_h = int(max(height_left, height_right))
            
            if out_w > 100 and out_h > 50:
                # Destination points (perfect rectangle)
                dst = np.array([
                    [0, 0],
                    [out_w - 1, 0],
                    [out_w - 1, out_h - 1],
                    [0, out_h - 1]
                ], dtype=np.float32)
                
                # Apply perspective transform
                M = cv2.getPerspectiveTransform(corners, dst)
                result = cv2.warpPerspective(flat_img, M, (out_w, out_h))
                
                print(f"  [CROP] Applied perspective transform: {w}x{h} -> {out_w}x{out_h}")
                print(f"  [CROP] Applied perspective transform: {w}x{h} -> {out_w}x{out_h}")
                if return_matrix:
                    return result, M
                return result
    
    # Fallback: simple edge-based cropping
    print("  [CROP] Using fallback edge-based cropping")
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 100)
    
    # Find vertical lines
    lines_v = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50,
                              minLineLength=int(0.3 * h), maxLineGap=20)
    
    left_x, right_x = 0, w - 1
    
    if lines_v is not None:
        v_lines = []
        for line in lines_v:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            if 70 < angle < 110:
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                x_avg = (x1 + x2) / 2
                v_lines.append((x_avg, length))
        
        if v_lines:
            v_lines.sort(key=lambda l: l[0])
            for x, length in v_lines:
                if x > 0.1 * w and length > 0.4 * h:
                    left_x = int(x) - 3
                    break
            for x, length in reversed(v_lines):
    


                if x < 0.95 * w and length > 0.4 * h:
                    right_x = int(x) + 3
                    break
    
    left_x = max(0, left_x)
    right_x = min(w - 1, right_x)
    
    cropped = flat_img[:, left_x:right_x]
    
    if return_matrix:
        # Translation matrix for cropping x
        M = np.array([
            [1, 0, -left_x],
            [0, 1, 0],
            [0, 0, 1]
        ], dtype=np.float32)
        return cropped, M
    return cropped


def estimate_horizontal_tilt(gray_img):
    edges = cv2.Canny(gray_img, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
    if lines is None:
        return 0.0

    angles = []
    for line in lines:
        rho, theta = line[0]
        if abs(theta - np.pi / 2) < np.deg2rad(5):
            angles.append(theta - np.pi / 2)

    if not angles:
        return 0.0

    return np.degrees(np.mean(angles))

def edge_detection_sobel(gray_image, blur_size=5, alpha=0.6):
    """Detect Sobel edges with gentle smoothing and x-gradient emphasis."""
    if gray_image.ndim == 3:
        gray = cv2.cvtColor(gray_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_image

    if blur_size and blur_size % 2 == 1:
        gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)

    mag_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    mag_norm = mag_norm.astype(np.float32)

    abs_gx = cv2.convertScaleAbs(gx)
    abs_gx = cv2.normalize(abs_gx, None, 0.0, 1.0, cv2.NORM_MINMAX)

    # Boost responses where the gradient is predominantly horizontal (vertical edges)
    weight = (1.0 - alpha) + alpha * abs_gx
    weighted = (mag_norm * weight).clip(0, 255)

    return weighted.astype(np.uint8)


def find_hough_lines(
    edge_image,
    angle_window=8,
    angle_step=1,
    min_votes_ratio=0.08,
    max_lines=28,
    bottom_ratio=0.4,
):
    """Custom Hough accumulator tuned for near-vertical piano key lines."""
    if edge_image.ndim != 2:
        raise ValueError("edge_image must be 2-D")

    h, w = edge_image.shape
    diag_len = int(np.ceil(np.hypot(h, w)))
    offsets = np.arange(-angle_window, angle_window + angle_step, angle_step, dtype=np.float32)
    thetas = np.deg2rad(offsets)
    thetas = np.concatenate([thetas, np.pi + thetas])

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    accumulator = np.zeros((len(thetas), 2 * diag_len + 1), dtype=np.uint32)

    ys, xs = np.nonzero(edge_image > 0)
    if len(xs) == 0:
        return []

    roi_min_y = int((1.0 - bottom_ratio) * h)
    mask = ys >= roi_min_y
    if np.count_nonzero(mask) > 0:
        xs = xs[mask]
        ys = ys[mask]

    for x, y in zip(xs, ys):
        rhos = x * cos_t + y * sin_t
        rho_idx = np.round(rhos + diag_len).astype(int)
        accumulator[np.arange(len(thetas)), rho_idx] += 1

    min_votes = max(int(min_votes_ratio * h), 30)
    flat_indices = np.argsort(accumulator.ravel())[::-1]

    lines = []
    selected_xs = []
    for idx in flat_indices:
        votes = accumulator.ravel()[idx]
        if votes < min_votes:
            break

        theta_idx, rho_idx = np.unravel_index(idx, accumulator.shape)
        theta = thetas[theta_idx]
        cos_val = cos_t[theta_idx]
        if abs(cos_val) < 1e-4:
            continue

        rho = rho_idx - diag_len
        y0, y1 = 0, h - 1
        x0 = (rho - y0 * sin_t[theta_idx]) / cos_val
        x1 = (rho - y1 * sin_t[theta_idx]) / cos_val
        x_mid = (x0 + x1) * 0.5

        if x_mid < -w or x_mid > 2 * w:
            continue

        x_mid_int = int(round(x_mid))
        if any(abs(x_mid_int - prev) < 12 for prev in selected_xs):
            continue

        lines.append({
            "rho": float(rho),
            "theta": float(theta),
            "votes": int(votes),
            "points": ((int(round(x0)), y0), (int(round(x1)), y1)),
            "x": x_mid_int,
        })
        selected_xs.append(x_mid_int)

        if len(lines) >= max_lines:
            break

    lines.sort(key=lambda item: item["x"])
    return lines


def find_vertical_separators(edge_image, gray_image=None, expected_keys=8):
    """
    Find vertical key separators by detecting thin dark vertical lines.
    Uses morphological operations to isolate vertical lines.
    """
    h, w = edge_image.shape[:2]
    
    if gray_image is None:
        gray_image = edge_image
    
    # Step 1: Threshold to find dark pixels (the black lines)
    # The separator lines are dark (black) on white background
    _, binary = cv2.threshold(gray_image, 150, 255, cv2.THRESH_BINARY_INV)
    
    # Step 2: Use morphological operations to isolate VERTICAL lines
    # Create a tall, thin kernel that will only keep vertical structures
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 4))
    
    # Erode then dilate (opening) - removes horizontal structures, keeps vertical
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    
    # Dilate slightly to make lines more visible
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    vertical_lines = cv2.dilate(vertical_lines, dilate_kernel, iterations=1)
    
    # Save debug image
    cv2.imwrite("debug_vertical_lines.png", vertical_lines)
    
    # Step 3: Find the x-positions of vertical lines by column projection
    column_sum = np.sum(vertical_lines > 0, axis=0)
    
    # Normalize
    if column_sum.max() > 0:
        column_sum = column_sum / column_sum.max()
    
    # Step 4: Find peaks (columns with strong vertical lines)
    separators = []
    min_spacing = w // (expected_keys + 2)  # Minimum space between separators
    threshold = 0.3  # At least 30% of max response
    
    # Find local maxima
    for x in range(5, w - 5):
        if column_sum[x] > threshold:
            # Check if local maximum in window
            window = 10
            left = max(0, x - window)
            right = min(w, x + window + 1)
            
            if column_sum[x] >= np.max(column_sum[left:right]):
                # Check minimum spacing
                if not separators or (x - separators[-1]) >= min_spacing:
                    separators.append(x)
                elif column_sum[x] > column_sum[separators[-1]]:
                    separators[-1] = x
    
    print(f"  [SEP] Detected {len(separators)} vertical lines at: {separators}")
    
    return separators


def segment_keys_from_lines(lines, img_shape, expected_white_keys=7, min_width=18):
    """Convert detected Hough lines into key rectangles."""
    if not lines:
        return []

    xs = [line["x"] for line in lines]
    return segment_keys_from_separators(xs, img_shape, expected_white_keys, min_width=min_width)


def segment_keys_from_separators(xs, img_shape, expected_white_keys=7, min_width=18):
    """
    Convert vertical separator x-positions into key rectangles.
    Returns list of (x, y, w, h)
    """
    h, w = img_shape[:2]

    if len(xs) < 2:
        return []

    xs = np.array(sorted(set(int(np.clip(x, 0, w - 1)) for x in xs)), dtype=np.int32)

    if xs.size > 1:
        gaps = np.diff(xs)
        median_gap = np.median(gaps)
        dedup_dist = max(12, int(0.4 * median_gap))
        clean = [int(xs[0])]
        for x in xs[1:]:
            if x - clean[-1] >= dedup_dist:
                clean.append(int(x))
        xs = np.array(clean, dtype=np.int32)

    if xs.size == 0:
        xs = np.array([0, w - 1], dtype=np.int32)

    if xs[0] > 5:
        xs = np.insert(xs, 0, 0)
    if xs[-1] < w - 5:
        xs = np.append(xs, w - 1)

    target = expected_white_keys + 1
    while xs.size > target:
        widths = np.diff(xs)
        idx = int(np.argmin(widths))
        xs = np.delete(xs, idx + 1)

    while xs.size < target:
        widths = np.diff(xs)
        idx = int(np.argmax(widths))
        new_x = int(round((xs[idx] + xs[idx + 1]) / 2))
        xs = np.insert(xs, idx + 1, new_x)
        xs = np.unique(xs)

    xs = np.clip(xs, 0, w - 1)

    keys = []
    for i in range(xs.size - 1):
        x0 = int(xs[i])
        x1 = int(xs[i + 1])
        width = x1 - x0

        if width >= min_width:
            keys.append((x0, 0, width, h))

    return keys

def detect_black_keys(gray_image, white_keys, black_key_pattern=None):
    """
    Detect black keys by finding dark rectangular regions.
    Uses contour detection on a binary threshold image.
    
    Args:
        gray_image: Grayscale image of the flattened keyboard
        white_keys: List of (x, y, w, h) tuples for white keys (used for size reference)
        black_key_pattern: Not used - we detect actual black regions
    
    Returns:
        List of (x, y, w, h) tuples for black keys
    """
    if len(white_keys) < 2:
        return []
    
    h, w = gray_image.shape[:2]
    avg_white_width = np.mean([wk[2] for wk in white_keys])
    
    # Black keys - search from 40% to 95% of the image height
    roi_top = int(h * 0.40)
    roi_bottom = int(h * 0.95)
    roi = gray_image[roi_top:roi_bottom, :]
    roi_h = roi.shape[0]
    
    print(f"  [BLACK] ROI: y={roi_top}-{roi_bottom}, height={roi_h}")
    
    # Use a strict threshold - black keys are very dark (< 80)
    filtered = cv2.bilateralFilter(roi, 9, 75, 75)
    _, binary = cv2.threshold(filtered, 80, 255, cv2.THRESH_BINARY_INV)
    
    # Clean up with morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # Save debug image
    cv2.imwrite("debug_black_keys_binary.png", binary)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"  [BLACK] Found {len(contours)} contours in ROI (y={roi_top}-{roi_bottom})")
    
    # Expected dimensions for black keys
    min_bk_width = avg_white_width * 0.30
    max_bk_width = avg_white_width * 0.80
    min_bk_height = 20  # At least 20 pixels tall
    
    print(f"  [BLACK] Expected: width {min_bk_width:.0f}-{max_bk_width:.0f}, min_height {min_bk_height}")
    
    black_keys = []
    
    for contour in contours:
        x, y_roi, bw, bh = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        rect_area = bw * bh
        fill_ratio = area / rect_area if rect_area > 0 else 0
        aspect = bh / bw if bw > 0 else 0
        
        # Convert y from ROI coordinates to full image coordinates
        y_full = y_roi + roi_top
        
        print(f"  [BLACK] Contour: x={x}, y_full={y_full}, size={bw}x{bh}, fill={fill_ratio:.2f}")
        
        # Filter by dimensions
        if bw < min_bk_width or bw > max_bk_width:
            continue
        if bh < min_bk_height:
            continue
        
        # Should be roughly rectangular - allow lower fill due to shadows
        if fill_ratio < 0.30:
            continue
        
        # Aspect ratio check (taller than wide)
        if aspect < 0.5:
            continue
        
        black_keys.append((x, y_full, bw, bh))
    
    # Sort by x position
    black_keys.sort(key=lambda k: k[0])
    
    print(f"  [BLACK] Detected {len(black_keys)} black keys")
    return black_keys


def refine_black_key_positions(gray_image, black_keys, search_radius=15):
    """
    Refine black key positions by finding the exact edges of the dark rectangles.
    """
    if not black_keys:
        return black_keys
    
    h, w = gray_image.shape[:2]
    refined = []
    
    for (bk_x, bk_y, bk_w, bk_h) in black_keys:
        # Sample region in the middle of the key for edge detection
        sample_y_start = bk_y + int(bk_h * 0.2)
        sample_y_end = bk_y + int(bk_h * 0.8)
        sample_y_start = max(0, min(h-1, sample_y_start))
        sample_y_end = max(sample_y_start+1, min(h, sample_y_end))
        
        # Use intensity threshold to find precise edges
        threshold = 100  # Values below this are considered black key
        
        # Find left edge - scan from left until we find dark pixels
        best_left = bk_x
        for x in range(max(0, bk_x - search_radius), min(w, bk_x + bk_w // 2)):
            col_val = np.mean(gray_image[sample_y_start:sample_y_end, x])
            if col_val < threshold:
                best_left = x
                break
        
        # Find right edge - scan from right until we find dark pixels
        best_right = bk_x + bk_w
        for x in range(min(w-1, bk_x + bk_w + search_radius), max(0, bk_x + bk_w // 2), -1):
            col_val = np.mean(gray_image[sample_y_start:sample_y_end, x])
            if col_val < threshold:
                best_right = x + 1
                break
        
        # Find top edge
        sample_x_mid = (best_left + best_right) // 2
        sample_x_start = max(0, sample_x_mid - 15)
        sample_x_end = min(w, sample_x_mid + 15)
        
        best_top = bk_y
        for y in range(max(0, bk_y - 10), min(h, bk_y + bk_h // 3)):
            row_val = np.mean(gray_image[y, sample_x_start:sample_x_end])
            if row_val < threshold:
                best_top = y
                break
        
        # Find bottom edge
        best_bottom = bk_y + bk_h
        for y in range(min(h-1, bk_y + bk_h + 10), max(0, bk_y + bk_h // 2), -1):
            row_val = np.mean(gray_image[y, sample_x_start:sample_x_end])
            if row_val < threshold:
                best_bottom = y + 1
                break
        
        new_w = best_right - best_left
        new_h = best_bottom - best_top
        
        if new_w > 20 and new_h > 30:
            refined.append((best_left, best_top, new_w, new_h))
        else:
            refined.append((bk_x, bk_y, bk_w, bk_h))
    
    return refined


def regularize_separators(xs, img_width, expected_white_keys=8):
    """
    Ensure we have exactly expected_white_keys + 1 separators (including edges).
    Preserves detected positions as much as possible, only adding missing ones.
    """
    xs = sorted(set(int(max(0, min(img_width - 1, x))) for x in xs))

    if not xs:
        # No separators detected - create evenly spaced
        key_width = img_width // expected_white_keys
        return [i * key_width for i in range(expected_white_keys + 1)]

    # Remove duplicates that are too close together
    if len(xs) > 1:
        gaps = np.diff(xs)
        if len(gaps) > 0:
            median_gap = np.median(gaps)
            min_gap = max(20, median_gap * 0.4)
            
            compact = [xs[0]]
            for x in xs[1:]:
                if x - compact[-1] >= min_gap:
                    compact.append(x)
            xs = compact

    # Calculate expected key width from detected separators
    if len(xs) >= 2:
        estimated_key_width = (xs[-1] - xs[0]) / max(1, len(xs) - 1)
    else:
        estimated_key_width = img_width // expected_white_keys

    # Add edge separators if needed, but use actual edge positions
    # Left edge: should be at 0 or within a small margin
    if xs[0] > estimated_key_width * 0.5:
        # Look for an edge near the start - use 0 as default
        xs.insert(0, 0)
    elif xs[0] > 10:
        # Small margin - snap to 0
        xs[0] = 0
    
    # Right edge: should be at img_width - 1 or within a small margin
    if img_width - 1 - xs[-1] > estimated_key_width * 0.5:
        # Look for an edge near the end - use img_width - 1 as default
        xs.append(img_width - 1)
    elif img_width - 1 - xs[-1] > 10:
        # Small margin - snap to end
        xs[-1] = img_width - 1

    target = expected_white_keys + 1  # 9 separators for 8 keys
    
    # If we have too many separators, remove the weakest ones
    # (the ones that create the smallest gaps)
    while len(xs) > target:
        gaps = np.diff(xs)
        # Find the smallest gap and remove the right separator of that gap
        idx = int(np.argmin(gaps))
        # Don't remove edge separators
        if idx + 1 < len(xs) - 1:
            xs.pop(idx + 1)
        elif idx > 0:
            xs.pop(idx)
        else:
            break

    # If we have too few separators, add them in the largest gaps
    while len(xs) < target:
        gaps = np.diff(xs)
        idx = int(np.argmax(gaps))
        # Add a separator in the middle of the largest gap
        new_x = int(round((xs[idx] + xs[idx + 1]) / 2))
        xs.insert(idx + 1, new_x)
        xs = sorted(set(xs))

    return sorted(xs)

