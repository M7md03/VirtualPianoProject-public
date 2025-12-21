import cv2
import numpy as np

from ip_core.calibration import (
    detect_paper_and_piano,
    flatten_piano,
    refine_piano_crop,
    iterative_tilt_correction,
    crop_to_content,
    order_points,
    edge_detection_sobel,
    find_hough_lines,
    find_vertical_separators,
    segment_keys_from_lines,
    segment_keys_from_separators,
    regularize_separators,
    refine_separators,
    detect_black_keys,
    refine_black_key_positions,
)


EXPECTED_WHITE_KEYS = 8  # C D E F G A B C (one octave)


# -------------------------------------------------
# Helper: draw quadrilateral
# -------------------------------------------------
def draw_detected_quadrilateral(image, corners, color):
    overlay = image.copy()
    pts = order_points(corners)
    for i in range(4):
        p1 = tuple(pts[i].astype(int))
        p2 = tuple(pts[(i + 1) % 4].astype(int))
        cv2.line(overlay, p1, p2, color, 2)
    return overlay


def draw_hough_lines(image, lines, color):
    overlay = image.copy()
    for line in lines:
        (x0, y0), (x1, y1) = line["points"]
        cv2.line(overlay, (x0, y0), (x1, y1), color, 1)
    return overlay


# -------------------------------------------------
# Main calibration
# -------------------------------------------------
def main():
    # 1. Load image
    img = cv2.imread(".\\Sample-Images\\Outbound-in-1.png")
    if img is None:
        raise RuntimeError("Not found")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Detect paper and piano
    paper_corners, piano_corners = detect_paper_and_piano(gray)

    overlay = draw_detected_quadrilateral(img, paper_corners, (0, 165, 255))
    overlay = draw_detected_quadrilateral(overlay, piano_corners, (0, 255, 0))

    # 3. Flatten piano (initial perspective transform)
    flat = flatten_piano(img, piano_corners)
    cv2.imwrite("flat_piano_initial.png", flat)
    print(f"[INFO] Initial flatten: {flat.shape}")

    # 4. Refine crop to get just the keyboard area (like document scanning)
    flat = refine_piano_crop(flat)
    print(f"[INFO] After crop: {flat.shape}")

    # 5. ITERATIVE TILT CORRECTION - keep rotating until lines are straight
    print("[INFO] Starting iterative tilt correction...")
    flat = iterative_tilt_correction(flat, max_iterations=5, angle_threshold=0.5)
    
    # 6. Crop to remove any white borders added during rotation
    flat = crop_to_content(flat, border_margin=3)
    
    cv2.imwrite("flat_piano.png", flat)
    print(f"[INFO] Final corrected size: {flat.shape}")

    # 7. Sobel edge detection
    flat_gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    edges = edge_detection_sobel(flat_gray)
    cv2.imwrite("edges_sobel.png", edges)

    # 8. Binary threshold
    thresh_level = max(35, int(np.percentile(edges, 85)))
    _, edges_bin = cv2.threshold(edges, thresh_level, 255, cv2.THRESH_BINARY)
    cv2.imwrite("edges_binary.png", edges_bin)

    # 9. Vertical morphology to connect key separator lines
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 31))
    edges_connected = cv2.morphologyEx(edges_bin, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    edges_connected = cv2.erode(edges_connected, kernel_erode, iterations=1)
    cv2.imwrite("edges_connected.png", edges_connected)

    # 10. Detect separators - directly detect dark vertical lines
    print("[INFO] Detecting key separators...")
    xs_raw = find_vertical_separators(edges_connected, gray_image=flat_gray, expected_keys=EXPECTED_WHITE_KEYS)
    
    print(f"[INFO] Raw separators: {len(xs_raw)} at {xs_raw}")

    # Regularize to expected number of keys
    xs = regularize_separators(xs_raw, flat.shape[1], expected_white_keys=EXPECTED_WHITE_KEYS)
    
    # Refine positions to snap to actual edges
    xs = refine_separators(xs, edges_connected, flat_gray)
    
    print(f"[INFO] Final separators: {len(xs)} at {xs}")

    # Visualize separators
    sep_vis = flat.copy()
    for x in xs:
        cv2.line(sep_vis, (x, 0), (x, sep_vis.shape[0]), (0, 255, 0), 2)
    cv2.imwrite("detected_separators.png", sep_vis)

    # 11. Segment keys
    keys = segment_keys_from_separators(
        xs,
        flat.shape,
        expected_white_keys=EXPECTED_WHITE_KEYS,
    )
    
    print(f"[OK] Segmented {len(keys)} white keys")

    key_vis = flat.copy()
    for (x, y, w, h) in keys:
        cv2.rectangle(key_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imwrite("key_segments.png", key_vis)

    # 12. Detect black keys
    print("[INFO] Detecting black keys...")
    black_keys = detect_black_keys(flat_gray, keys)
    black_keys = refine_black_key_positions(flat_gray, black_keys)
    
    print(f"[OK] Detected {len(black_keys)} black keys")

    # Draw both white and black keys
    full_vis = flat.copy()
    for (x, y, w, h) in keys:
        cv2.rectangle(full_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Green for white keys
    for (x, y, w, h) in black_keys:
        cv2.rectangle(full_vis, (x, y), (x + w, y + h), (255, 0, 255), 2)  # Magenta for black keys
    cv2.imwrite("all_keys.png", full_vis)

    # 13. Show results
    cv2.imshow("Detected Paper & Piano", overlay)
    cv2.imshow("Flat Piano", flat)
    cv2.imshow("Detected Separators", sep_vis)
    cv2.imshow("Key Segmentation", key_vis)
    cv2.imshow("All Keys (White + Black)", full_vis)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 14. Save calibration output to 'keys' folder
    import os
    keys_folder = "keys"
    os.makedirs(keys_folder, exist_ok=True)
    
    np.save(os.path.join(keys_folder, "key_regions.npy"), np.array(keys))
    np.save(os.path.join(keys_folder, "black_key_regions.npy"), np.array(black_keys))
    np.savez(
        os.path.join(keys_folder, "piano_calibration.npz"),
        piano=order_points(piano_corners),
        paper=order_points(paper_corners),
        white_keys=np.array(keys),
        black_keys=np.array(black_keys),
    )

    print("[OK] Calibration complete")
    print(f"[OK] {len(keys)} white keys saved to {os.path.join(keys_folder, 'key_regions.npy')}")
    print(f"[OK] {len(black_keys)} black keys saved to {os.path.join(keys_folder, 'black_key_regions.npy')}")


if __name__ == "__main__":
    main()
