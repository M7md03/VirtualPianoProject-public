#!/bin/bash
# ============================================================================
# Android Camera Streaming Script
# Starts low-latency camera stream from Android phone via USB
# ============================================================================

# Configuration - adjust these as needed
CAMERA_FACING="back"          # "back" or "front"
RESOLUTION="1920x1080"        # Camera resolution
VIDEO_DEVICE="/dev/video2"    # Virtual camera device
MAX_FPS="30"                  # Maximum frame rate

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --front)
            CAMERA_FACING="front"
            shift
            ;;
        --back)
            CAMERA_FACING="back"
            shift
            ;;
        --resolution)
            RESOLUTION="$2"
            shift 2
            ;;
        --device)
            VIDEO_DEVICE="$2"
            shift 2
            ;;
        --fps)
            MAX_FPS="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --front           Use front camera"
            echo "  --back            Use back camera (default)"
            echo "  --resolution WxH  Set resolution (default: 1920x1080)"
            echo "  --device PATH     Virtual device path (default: /dev/video2)"
            echo "  --fps N           Maximum FPS (default: 30)"
            echo "  --help            Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "============================================"
echo "  Android Camera Stream"
echo "============================================"
echo ""
echo "Camera: $CAMERA_FACING"
echo "Resolution: $RESOLUTION"
echo "Device: $VIDEO_DEVICE"
echo "Max FPS: $MAX_FPS"
echo ""

# Check if v4l2loopback is loaded but device is missing (improper configuration)
if lsmod | grep -q v4l2loopback && [ ! -e "$VIDEO_DEVICE" ]; then
    echo "[*] Unloading improperly configured v4l2loopback module..."
    if sudo modprobe -r v4l2loopback; then
        echo "[OK] Module unloaded"
        sleep 1
    else
        echo "[ERROR] Failed to unload v4l2loopback. Is it in use?"
        echo "Try closing other applications using the camera."
        exit 1
    fi
fi

# Check if v4l2loopback is loaded
if ! lsmod | grep -q v4l2loopback; then
    echo "[*] Loading v4l2loopback kernel module..."
    sudo modprobe v4l2loopback exclusive_caps=1 card_label="Android_Camera" video_nr=2
    sleep 1
fi

# Check if device exists
if [ ! -e "$VIDEO_DEVICE" ]; then
    echo "[ERROR] Virtual device $VIDEO_DEVICE not found!"
    echo "Try running: sudo modprobe v4l2loopback exclusive_caps=1 video_nr=2"
    exit 1
fi

# Check for connected Android device
echo "[*] Checking for Android device..."
if ! adb devices | grep -q "\bdevice\b"; then
    echo "[ERROR] No Android device detected!"
    echo ""
    echo "Make sure:"
    echo "  1. Phone is connected via USB"
    echo "  2. USB debugging is enabled"
    echo "  3. You accepted the debugging prompt on phone"
    echo ""
    echo "Run 'adb devices' to check connection status"
    exit 1
fi

DEVICE_NAME=$(adb devices -l | grep "device " | head -1 | awk '{print $4}' | cut -d: -f2)
echo "[OK] Device connected: $DEVICE_NAME"
echo ""

echo "[*] Starting camera stream..."
echo "    Press Ctrl+C to stop"
echo ""

# Check for scrcpy
if ! command -v scrcpy &> /dev/null; then
    echo "[ERROR] scrcpy not found! Run ./setup_android_camera.sh first."
    exit 1
fi

# Start scrcpy with camera source
# --video-source=camera: Use phone camera instead of screen
# --v4l2-sink: Output to virtual webcam
# --no-audio: Disable audio for lower latency
# --camera-facing: Select front or back camera
# --camera-size: Set resolution
# --max-fps: Limit framerate
scrcpy \
    --video-source=camera \
    --v4l2-sink="$VIDEO_DEVICE" \
    --camera-facing="$CAMERA_FACING" \
    --camera-size="$RESOLUTION" \
    --max-fps="$MAX_FPS" \
    --no-audio \
    --no-video-playback

echo ""
echo "[*] Camera stream stopped."
