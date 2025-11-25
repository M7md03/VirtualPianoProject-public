import matplotlib.pyplot as plt
import cv2
import numpy as np
from ip_core.preprocessing import convert_to_grayscale, noise_reduction, scale_down

image =  cv2.imread(r'.\Samples\Pressed\Do-pressed.png', 0)
image2 = cv2.imread(r'.\Samples\Pressed\Do-pressed.png')

scaled_image = scale_down(image, scale_factor=2)
gray_image2 = convert_to_grayscale(image2)
scaled_image2 = scale_down(gray_image2, scale_factor=2)


cv2.imshow('Scaled Image', scaled_image)
cv2.imshow('Scaled Image2', scaled_image2)
cv2.waitKey(0)