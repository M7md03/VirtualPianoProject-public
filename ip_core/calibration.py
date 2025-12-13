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
    blur = cv2.GaussianBlur(warped_gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7,
    )

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    ys, xs = np.where(closed > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise RuntimeError("No piano mask detected")

    pad = max(3, int(0.01 * max(warped_gray.shape)))
    x0, x1 = max(0, xs.min() - pad), min(warped_gray.shape[1] - 1, xs.max() + pad)
    y0, y1 = max(0, ys.min() - pad), min(warped_gray.shape[0] - 1, ys.max() + pad)
    bbox_quad = np.array([
        [x0, y0],
        [x1, y0],
        [x1, y1],
        [x0, y1],
    ], dtype=np.float32)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return order_points(bbox_quad)

    warped_area = warped_gray.shape[0] * warped_gray.shape[1]
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(cnt)
        if area < 0.18 * warped_area or area > 0.9 * warped_area:
            continue
        quad = _approximate_quadrilateral(cnt)
        if quad is not None and len(quad) == 4:
            return order_points(quad)

    cnt = max(contours, key=cv2.contourArea)
    quad = _approximate_quadrilateral(cnt)
    if quad is not None and len(quad) == 4:
        return order_points(quad)

    return order_points(bbox_quad)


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


def flatten_piano(image, corners):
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
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))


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

def edge_detection_sobel(gray_image):
    """
    Detect edges using Sobel operator.
    Input: grayscale flattened piano image
    Output: uint8 edge magnitude image
    """
    gx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)

    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    magnitude = np.clip(
        magnitude / magnitude.max() * 255, 0, 255
    ).astype(np.uint8)

    return magnitude
