import matplotlib.pyplot as plt
import cv2
import numpy as np
from ip_core.preprocessing import convert_to_grayscale, noise_reduction, scale_down, background_subtraction
from ip_core.detection import threshold_otsu, morphological_ops, find_contours_ccl

image =  cv2.imread(r'.\Sample-Images\Pressed\Do-pressed.png', 0)
image2 = cv2.imread(r'Outbound-in-1.png')

scaled_image = scale_down(image, scale_factor=2)
gray_image2 = convert_to_grayscale(image2)
scaled_image2 = scale_down(gray_image2, scale_factor=2)

clean_scaled_image = noise_reduction(scaled_image)
clean_scaled_image2 = noise_reduction(scaled_image2)

diff_image = background_subtraction(clean_scaled_image, clean_scaled_image2)
binary_image = threshold_otsu(diff_image)
clean_binary_image = morphological_ops(binary_image)
fingers = find_contours_ccl(clean_binary_image)
cv2.imshow('Scaled Image', scaled_image)
cv2.imshow('ScaledImage2', scaled_image2)

result_view = cv2.cvtColor(clean_scaled_image, cv2.COLOR_GRAY2BGR)

if fingers:
    fx, fy = fingers
    print(f"Fingertip found at: {fx}, {fy}")
    # Draw circle: (image, center, radius, color, thickness)
    cv2.circle(result_view, (fx, fy), 5, (0, 0, 255), -1) 
else:
    print("No fingertip detected.")

# # Show all steps
cv2.imshow('1. Difference', diff_image)
cv2.imshow('2. Binary', binary_image)
cv2.imshow('3. Morphological Operations', clean_binary_image)
cv2.imshow('4. Final Result', result_view)

cv2.waitKey(0)
cv2.destroyAllWindows()
