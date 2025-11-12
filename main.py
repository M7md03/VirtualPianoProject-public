import cv2
import numpy as np
from ip_core.preprocessing import convert_to_grayscale, noise_reduction

image =  cv2.imread('./test_cases/Yamaha_piano_player_(Unsplash).jpg')
gray_image = convert_to_grayscale(image)

denoised_image = noise_reduction(gray_image, 3)
denoised_image2 = noise_reduction(gray_image, 5)


cv2.imshow('Denoised Image (3x3)', denoised_image)
cv2.imshow('Denoised Image (5x5)', denoised_image2)
cv2.waitKey(0)
cv2.destroyAllWindows()