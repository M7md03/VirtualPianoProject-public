#!/bin/bash
# ============================================================================
# Android Camera USB Setup Script
# Installs dependencies for low-latency Android camera streaming via USB
# ============================================================================

set -e

echo "============================================"
echo "  Android Camera USB Setup"
echo "============================================"
echo ""

# Check if running as root for package installation
if [ "$EUID" -ne 0 ]; then
    echo "[!] Some commands require sudo. You may be prompted for password."
fi

# Detect package manager
if command -v apt &> /dev/null; then
    PKG_MANAGER="apt"
    INSTALL_CMD="sudo apt install -y"
    UPDATE_CMD="sudo apt update"
elif command -v pacman &> /dev/null; then
    PKG_MANAGER="pacman"
    INSTALL_CMD="sudo pacman -S --noconfirm"
    UPDATE_CMD="sudo pacman -Sy"
elif command -v dnf &> /dev/null; then
    PKG_MANAGER="dnf"
    INSTALL_CMD="sudo dnf install -y"
    UPDATE_CMD="sudo dnf check-update || true"
else
    echo "[ERROR] Unsupported package manager. Please install manually:"
    echo "  - adb (android-tools)"
    echo "  - scrcpy (via flatpak)"
    echo "  - v4l2loopback"
    exit 1
fi

echo "[1/5] Updating package lists..."
$UPDATE_CMD

echo ""
echo "[2/5] Installing ADB (Android Debug Bridge)..."
if command -v adb &> /dev/null; then
    echo "[OK] ADB already installed"
else
    case $PKG_MANAGER in
        apt)
            $INSTALL_CMD adb
            ;;
        pacman)
            $INSTALL_CMD android-tools
            ;;
        dnf)
            $INSTALL_CMD android-tools
            ;;
    esac
fi

echo ""
echo "[3/5] Installing scrcpy..."
if command -v scrcpy &> /dev/null; then
    echo "[OK] scrcpy already installed"
elif command -v flatpak &> /dev/null && flatpak list 2>/dev/null | grep -q scrcpy; then
    echo "[OK] scrcpy already installed via Flatpak"
else
    case $PKG_MANAGER in
        apt)
            $INSTALL_CMD scrcpy
            ;;
        pacman)
            $INSTALL_CMD scrcpy
            ;;
        dnf)
            # scrcpy not in Fedora repos, use COPR
            echo "[*] scrcpy not in Fedora repos, installing via COPR (zeno/scrcpy)..."
            sudo dnf copr enable -y zeno/scrcpy
            sudo dnf install -y scrcpy
            echo "[OK] scrcpy installed from COPR"
            ;;
    esac
fi

echo ""
echo "[4/5] Installing v4l2loopback kernel module..."
if lsmod | grep -q v4l2loopback; then
    echo "[OK] v4l2loopback already loaded"
elif [ -f /lib/modules/$(uname -r)/kernel/drivers/media/v4l2-core/v4l2loopback.ko* ] 2>/dev/null; then
    echo "[OK] v4l2loopback already installed"
else
    case $PKG_MANAGER in
        apt)
            $INSTALL_CMD v4l2loopback-dkms v4l2loopback-utils
            ;;
        pacman)
            $INSTALL_CMD v4l2loopback-dkms
            ;;
        dnf)
            # Install kernel headers first for DKMS
            $INSTALL_CMD kernel-devel kernel-headers dkms
            # Try akmod (rpmfusion) or build manually
            if sudo dnf install -y akmod-v4l2loopback 2>/dev/null; then
                echo "[OK] Installed v4l2loopback via akmod"
            else
                echo "[*] Installing v4l2loopback from source..."
                TEMP_DIR=$(mktemp -d)
                cd "$TEMP_DIR"
                git clone https://github.com/umlaeute/v4l2loopback.git
                cd v4l2loopback
                make
                sudo make install
                sudo depmod -a
                cd -
                rm -rf "$TEMP_DIR"
                echo "[OK] v4l2loopback built from source"
            fi
            ;;
    esac
fi

echo ""
echo "[5/5] Loading v4l2loopback module..."
if lsmod | grep -q v4l2loopback; then
    echo "[OK] v4l2loopback already loaded"
else
    sudo modprobe v4l2loopback exclusive_caps=1 card_label="Android_Camera" video_nr=2
    echo "[OK] v4l2loopback loaded"
fi

# Verify installation
echo ""
echo "============================================"
echo "  Verifying Installation"
echo "============================================"
echo ""

SCRCPY_CMD="scrcpy"
if command -v scrcpy &> /dev/null; then
    echo "[OK] scrcpy: $(which scrcpy)"
else
    echo "[WARN] scrcpy not found!"
fi

command -v adb &> /dev/null && echo "[OK] adb: $(which adb)" || echo "[WARN] adb not found!"
ls /dev/video* 2>/dev/null | head -3 | while read dev; do echo "[OK] Device: $dev"; done

echo ""
echo "============================================"
echo "  Setup Complete!"
echo "============================================"
echo ""
echo "Next steps:"
echo ""
echo "1. On your Android phone:"
echo "   - Go to Settings -> About Phone"
echo "   - Tap 'Build Number' 7 times to enable Developer Mode"
echo "   - Go to Settings -> Developer Options"
echo "   - Enable 'USB Debugging'"
echo ""
echo "2. Connect your phone via USB cable"
echo ""
echo "3. Accept the USB debugging prompt on your phone"
echo ""
echo "4. Run: ./start_camera.sh"
echo ""
echo "Virtual camera device: /dev/video2"
echo ""
