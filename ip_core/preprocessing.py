import numpy as np
from numpy.lib.stride_tricks import as_strided

def convert_to_grayscale(frame):
    """
    Convert a color image frame to grayscale using the luminosity method.
    
    Parameters:
    frame (numpy.ndarray): A 3D numpy array representing the color image (height x width x 3).
    
    Returns:
    numpy.ndarray: A 2D numpy array representing the grayscale image (height x width).
    """
    
    gray_frame = (0.299 * frame[:, :, 2] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 0]).astype(np.uint8)
    
    return gray_frame

def noise_reduction(frame, size=5):
    """
    Apply noise reduction using median filtering.
    
    Parameters:
    frame (numpy.ndarray): A 2D numpy array representing the grayscale image.
    size (int): The size of the median filter kernel. Must be an odd integer.
    
    Returns:
    numpy.ndarray: A 2D numpy array representing the denoised grayscale image.
    """
    
    height, width = frame.shape
    pad = size // 2
    
    # Pad the image to handle borders
    padded_frame = np.pad(frame, pad, mode='edge')
    
    # Create sliding windows view (more efficient)
    shape = (height, width, size, size)
    strides = padded_frame.strides + padded_frame.strides
    windows = as_strided(padded_frame, shape=shape, strides=strides)
    
    # Apply median across the window dimensions
    denoised_frame = np.median(windows, axis=(2, 3)).astype(np.uint8)
    
    return denoised_frame

def scale_down(frame, scale_factor=2):
    """
    Scale down a grayscale image by reducing its resolution.
    
    Parameters:
    frame (numpy.ndarray): A 2D numpy array representing the grayscale image.
    scale_factor (int or float): Factor by which to reduce the image size. 
                                 For example, scale_factor=2 reduces dimensions by half.
                                 Can also be a tuple (scale_y, scale_x) for different scaling in each dimension.
    
    Returns:
    numpy.ndarray: The scaled down grayscale image.
    """
    
    if isinstance(scale_factor, (int, float)):
        scale_y = scale_x = scale_factor
    else:
        scale_y, scale_x = scale_factor
    
    # Downsample by taking every nth pixel
    scaled_frame = frame[::int(scale_y), ::int(scale_x)]
    
    return scaled_frame

def background_subtraction(current_frame, background_frame, threshold=10):
    """
    Perform background subtraction to detect moving objects (hand).
    
    Parameters:
    current_frame (numpy.ndarray): The current grayscale frame.
    background_frame (numpy.ndarray): The reference background grayscale frame.
    threshold (int): minimal difference to be considered.
    
    Returns:
    numpy.ndarray: The difference image.
    """
    
    # Calculate absolute difference
    # Use int16 to avoid overflow/underflow during subtraction before absolute value
    diff = np.abs(current_frame.astype(np.int16) - background_frame.astype(np.int16)).astype(np.uint8)
    
    # Apply thresholding to remove shadows/noise
    # Logic: If diff < threshold, set to 0
    diff[diff < threshold] = 0
    
    return diff