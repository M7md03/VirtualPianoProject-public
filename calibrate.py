import cv2
import numpy as np

from ip_core.calibration import (
    detect_paper_and_piano,
    flatten_piano,
    order_points,
    edge_detection_sobel,   # ✅ NEW
)


def draw_detected_quadrilateral(image, corners, color):
    overlay = image.copy()
    pts = order_points(corners)
    for i in range(4):
        p1 = tuple(pts[i].astype(int))
        p2 = tuple(pts[(i + 1) % 4].astype(int))
        cv2.line(overlay, p1, p2, color, 2)
    return overlay


def main():
    # -------------------------------------------------
    # 1. Load image
    # -------------------------------------------------
    img = cv2.imread("piano_test.png")
    if img is None:
        raise RuntimeError("piano_test.png not found")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # -------------------------------------------------
    # 2. Detect paper and piano
    # -------------------------------------------------
    paper_corners, piano_corners = detect_paper_and_piano(gray)

    overlay = draw_detected_quadrilateral(img, paper_corners, (0, 165, 255))
    overlay = draw_detected_quadrilateral(overlay, piano_corners, (0, 255, 0))

    # -------------------------------------------------
    # 3. Flatten piano (this is your finished calibration)
    # -------------------------------------------------
    flat = flatten_piano(img, piano_corners)
    cv2.imwrite("flat_piano.png", flat)
    print("Saved flat_piano.png")

    # -------------------------------------------------
    # 4. Sobel edge detection (NEW STEP)
    # -------------------------------------------------
    flat_gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)

    edges = edge_detection_sobel(flat_gray)
    cv2.imwrite("edges_sobel.png", edges)
    print("Saved edges_sobel.png")

    # -------------------------------------------------
    # 5. Visualization
    # -------------------------------------------------
    cv2.imshow("Detected Paper & Piano", overlay)
    cv2.imshow("Flat Piano", flat)
    cv2.imshow("Sobel Edges (KEY SEPARATORS)", edges)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # -------------------------------------------------
    # 6. Save calibration data (unchanged)
    # -------------------------------------------------
    np.savez(
        "piano_calibration.npz",
        piano=order_points(piano_corners),
        paper=order_points(paper_corners),
    )
    np.save("piano_corners.npy", order_points(piano_corners))
    print("Calibration saved")


if __name__ == "__main__":
    main()
