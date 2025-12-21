"""
Android Camera Capture Module
=============================
Capture frames from Android phone camera connected via USB using scrcpy.

Requirements:
    - Run ./start_camera.sh in a terminal first
    - Phone connected via USB with debugging enabled

Usage:
    from android_camera import AndroidCamera
    
    cam = AndroidCamera()
    frame = cam.read()
    cam.release()
"""

import cv2
import numpy as np
import subprocess
import os
from typing import Optional, Tuple


class AndroidCamera:
    """
    Capture frames from Android camera via v4l2loopback virtual device.
    
    The camera stream must be started separately using start_camera.sh
    before instantiating this class.
    """
    
    DEFAULT_DEVICE = "/dev/video2"
    
    def __init__(
        self,
        device: Optional[str] = None,
        width: int = 1920,
        height: int = 1080,
        auto_detect: bool = True
    ):
        """
        Initialize Android camera capture.
        
        Args:
            device: Video device path (e.g., "/dev/video2"). If None, auto-detects.
            width: Capture width (should match start_camera.sh resolution)
            height: Capture height (should match start_camera.sh resolution)
            auto_detect: If True, attempts to find the v4l2loopback device
        """
        self.width = width
        self.height = height
        self.cap = None
        
        # Find the device
        if device is None and auto_detect:
            device = self._find_device()
        elif device is None:
            device = self.DEFAULT_DEVICE
            
        self.device = device
        self._open(device)
    
    def _find_device(self) -> str:
        """Auto-detect the v4l2loopback virtual camera device."""
        # Check common device paths
        for dev in ["/dev/video2", "/dev/video0", "/dev/video1", "/dev/video3"]:
            if os.path.exists(dev):
                try:
                    # Try to identify v4l2loopback device
                    result = subprocess.run(
                        ["v4l2-ctl", "-d", dev, "--info"],
                        capture_output=True,
                        text=True,
                        timeout=2
                    )
                    if "Android_Camera" in result.stdout or "v4l2loopback" in result.stdout.lower():
                        print(f"[AndroidCamera] Found device: {dev}")
                        return dev
                except (subprocess.TimeoutExpired, FileNotFoundError):
                    pass
        
        # Fallback to default
        print(f"[AndroidCamera] Using default device: {self.DEFAULT_DEVICE}")
        return self.DEFAULT_DEVICE
    
    def _open(self, device: str) -> None:
        """Open the video capture device."""
        self.cap = cv2.VideoCapture(device)
        
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Failed to open camera device: {device}\n"
                "Make sure:\n"
                "  1. start_camera.sh is running in another terminal\n"
                "  2. Phone is connected with camera streaming active\n"
                "  3. v4l2loopback module is loaded"
            )
        
        # Set capture properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer for low latency
        
        print(f"[AndroidCamera] Opened {device} at {self.width}x{self.height}")
    
    def read(self) -> Optional[np.ndarray]:
        """
        Read a single frame from the camera.
        
        Returns:
            numpy.ndarray: BGR image frame, or None if read failed
        """
        if self.cap is None:
            return None
            
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def read_rgb(self) -> Optional[np.ndarray]:
        """
        Read a single frame in RGB format.
        
        Returns:
            numpy.ndarray: RGB image frame, or None if read failed
        """
        frame = self.read()
        if frame is not None:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None
    
    def read_gray(self) -> Optional[np.ndarray]:
        """
        Read a single frame in grayscale.
        
        Returns:
            numpy.ndarray: Grayscale image frame, or None if read failed
        """
        frame = self.read()
        if frame is not None:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return None
    
    def get_frame_size(self) -> Tuple[int, int]:
        """Get the actual frame dimensions being captured."""
        if self.cap is None:
            return (0, 0)
        return (
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        )
    
    def is_opened(self) -> bool:
        """Check if the camera device is open."""
        return self.cap is not None and self.cap.isOpened()
    
    def release(self) -> None:
        """Release the camera device."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            print("[AndroidCamera] Released")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False


def live_preview():
    """Display a live preview window from the Android camera."""
    print("Starting Android Camera Preview...")
    print("Press 'q' to quit, 's' to save a frame")
    print("")
    
    try:
        cam = AndroidCamera()
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        return
    
    frame_count = 0
    save_count = 0
    
    try:
        while True:
            frame = cam.read()
            
            if frame is None:
                print("[WARNING] Failed to read frame")
                continue
            
            frame_count += 1
            
            # Add frame counter overlay
            cv2.putText(
                frame, 
                f"Frame: {frame_count}", 
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 0), 
                2
            )
            
            cv2.imshow("Android Camera Preview", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"capture_{save_count:04d}.png"
                cv2.imwrite(filename, frame)
                print(f"[*] Saved: {filename}")
                save_count += 1
                
    except KeyboardInterrupt:
        print("\n[*] Interrupted by user")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        print(f"[*] Captured {frame_count} frames, saved {save_count}")


if __name__ == "__main__":
    live_preview()
