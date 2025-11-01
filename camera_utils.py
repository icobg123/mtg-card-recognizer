#!/usr/bin/env python3
"""
Camera Detection and Management Utilities

This module provides utilities for detecting, configuring, and managing cameras
for the MTG card recognition system, with special support for the Logitech Webcam C930e.

Usage:
    from camera_utils import CameraManager, find_c930e_camera, list_available_cameras

    # List all cameras
    cameras = list_available_cameras()

    # Find C930e specifically
    c930e_index = find_c930e_camera()

    # Use camera manager
    manager = CameraManager()
    best_camera = manager.get_best_camera()
"""

import cv2
import logging
from typing import List, Dict, Optional, Tuple
import platform
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CameraInfo:
    """Information about a detected camera."""

    def __init__(self, index: int, name: str = "Unknown", width: int = 0, height: int = 0, fps: float = 0.0):
        self.index = index
        self.name = name
        self.width = width
        self.height = height
        self.fps = fps
        self.is_c930e = "c930e" in name.lower() or "logitech" in name.lower()
        self.backend = None
        self.capabilities = {}

    def __str__(self):
        return f"Camera {self.index}: {self.name} ({self.width}x{self.height}@{self.fps}fps)"

    def __repr__(self):
        return f"CameraInfo(index={self.index}, name='{self.name}', resolution={self.width}x{self.height})"


def list_available_cameras(max_cameras: int = 10) -> List[CameraInfo]:
    """
    List all available cameras on the system.

    Args:
        max_cameras: Maximum number of camera indices to check

    Returns:
        List of CameraInfo objects for available cameras
    """
    cameras = []

    logger.info("Scanning for available cameras...")

    for index in range(max_cameras):
        try:
            # Try to open camera
            cap = cv2.VideoCapture(index)

            if cap.isOpened():
                # Get camera properties
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)

                # Try to get camera name (platform-specific)
                name = get_camera_name(index, cap)

                # Create camera info
                camera_info = CameraInfo(index, name, width, height, fps)

                # Try to get additional capabilities
                camera_info.capabilities = get_camera_capabilities(cap)

                cameras.append(camera_info)
                logger.info(f"Found: {camera_info}")

                cap.release()
            else:
                # Stop scanning when we hit the first unavailable camera
                # (assumes cameras are indexed sequentially)
                break

        except Exception as e:
            logger.debug(f"Error checking camera {index}: {e}")
            continue

    logger.info(f"Found {len(cameras)} available camera(s)")
    return cameras


def get_camera_name(index: int, cap: cv2.VideoCapture) -> str:
    """
    Get the name of a camera (platform-specific implementation).

    Args:
        index: Camera index
        cap: OpenCV VideoCapture object

    Returns:
        Camera name or default description
    """
    try:
        # Try to get backend info
        backend = cap.getBackendName()

        # Platform-specific camera name detection
        if platform.system() == "Darwin":  # macOS
            # On macOS, try to identify common camera types
            if index == 0:
                return "Built-in Camera (FaceTime HD)"
            else:
                # For external cameras, we need to test properties to identify
                # Set a test resolution to see how the camera responds
                original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                # Test C930e native resolution
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

                test_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                test_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                # Restore original resolution
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, original_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, original_height)

                # If it supports 1920x1080, likely to be C930e or similar high-end webcam
                if test_width == 1920 and test_height == 1080:
                    return f"External Webcam (likely Logitech C930e) [{backend}]"
                else:
                    return f"External Camera [{backend}]"

        elif platform.system() == "Linux":
            # On Linux, try to read from v4l2
            try:
                import subprocess
                result = subprocess.run(['v4l2-ctl', '--list-devices'],
                                      capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    lines = result.stdout.split('\n')
                    for i, line in enumerate(lines):
                        if f'/dev/video{index}' in line and i > 0:
                            return lines[i-1].strip().split('(')[0].strip()
            except:
                pass

            return f"Camera {index} [{backend}]"

        elif platform.system() == "Windows":
            # On Windows, the backend might provide some info
            return f"Camera {index} [{backend}]"

        else:
            return f"Camera {index} [{backend}]"

    except Exception as e:
        logger.debug(f"Error getting camera name for index {index}: {e}")
        return f"Camera {index}"


def get_camera_capabilities(cap: cv2.VideoCapture) -> Dict:
    """
    Get camera capabilities and supported features.

    Args:
        cap: OpenCV VideoCapture object

    Returns:
        Dictionary of camera capabilities
    """
    capabilities = {}

    try:
        # Test common properties
        capabilities['auto_exposure'] = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        capabilities['exposure'] = cap.get(cv2.CAP_PROP_EXPOSURE)
        capabilities['brightness'] = cap.get(cv2.CAP_PROP_BRIGHTNESS)
        capabilities['contrast'] = cap.get(cv2.CAP_PROP_CONTRAST)
        capabilities['saturation'] = cap.get(cv2.CAP_PROP_SATURATION)
        capabilities['hue'] = cap.get(cv2.CAP_PROP_HUE)
        capabilities['gain'] = cap.get(cv2.CAP_PROP_GAIN)
        capabilities['autofocus'] = cap.get(cv2.CAP_PROP_AUTOFOCUS)
        capabilities['focus'] = cap.get(cv2.CAP_PROP_FOCUS)

        # Test resolution capabilities
        test_resolutions = [
            (1920, 1080),  # Full HD
            (1280, 720),   # HD
            (960, 540),    # qHD
            (640, 480),    # VGA
        ]

        supported_resolutions = []
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        for width, height in test_resolutions:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if actual_width >= width * 0.8 and actual_height >= height * 0.8:
                supported_resolutions.append((actual_width, actual_height))

        capabilities['supported_resolutions'] = supported_resolutions

        # Restore original resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, original_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, original_height)

    except Exception as e:
        logger.debug(f"Error getting camera capabilities: {e}")

    return capabilities


def find_c930e_camera() -> Optional[int]:
    """
    Find the Logitech Webcam C930e specifically.

    Returns:
        Camera index if C930e found, None otherwise
    """
    cameras = list_available_cameras()

    for camera in cameras:
        # Check if this is likely a C930e based on name and capabilities
        if camera.is_c930e:
            # Additional verification: C930e should support 1920x1080
            if camera.capabilities.get('supported_resolutions', []):
                for width, height in camera.capabilities['supported_resolutions']:
                    if width >= 1920 and height >= 1080:
                        logger.info(f"Found Logitech C930e at index {camera.index}")
                        return camera.index

    logger.warning("Logitech C930e not found")
    return None


def configure_c930e_optimal(cap: cv2.VideoCapture) -> bool:
    """
    Configure camera with optimal settings for Logitech C930e.

    Args:
        cap: OpenCV VideoCapture object

    Returns:
        True if configuration successful, False otherwise
    """
    try:
        logger.info("Configuring Logitech C930e with optimal settings...")

        # Try 60 FPS first, which typically requires 720p on C930e
        cap.set(cv2.CAP_PROP_FPS, 60)

        # Set resolution based on what works best with 60 FPS
        # Try 720p first for 60 FPS compatibility
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)

        # If we didn't get 60 FPS, try 1080p at 30 FPS instead
        if actual_fps < 50:  # Allow some tolerance
            logger.info(f"60 FPS not achieved ({actual_fps:.1f}), trying 1080p@30fps...")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            cap.set(cv2.CAP_PROP_FPS, 30)

            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = cap.get(cv2.CAP_PROP_FPS)

        # Enable auto-exposure (C930e has excellent auto-exposure)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # Enable auto-exposure

        # Enable autofocus (C930e strength)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

        # Set optimal settings for card recognition
        cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.5)     # Balanced brightness
        cap.set(cv2.CAP_PROP_CONTRAST, 0.6)       # Slightly higher contrast for text
        cap.set(cv2.CAP_PROP_SATURATION, 0.5)     # Natural colors
        cap.set(cv2.CAP_PROP_SHARPNESS, 0.7)      # Higher sharpness for text

        logger.info(f"C930e configured: {actual_width}x{actual_height}@{actual_fps}fps")
        return True

    except Exception as e:
        logger.error(f"Error configuring C930e: {e}")
        return False


class CameraManager:
    """Manages camera selection and configuration for MTG recognition."""

    def __init__(self):
        self.cameras = []
        self.preferred_camera = None
        self.fallback_camera = None

    def scan_cameras(self) -> List[CameraInfo]:
        """Scan and cache available cameras."""
        self.cameras = list_available_cameras()
        return self.cameras

    def get_best_camera(self) -> Optional[CameraInfo]:
        """
        Get the best available camera for MTG recognition.

        Priority:
        1. Logitech C930e (if available)
        2. External camera with 1080p support
        3. Built-in camera

        Returns:
            CameraInfo for best camera, None if no cameras found
        """
        if not self.cameras:
            self.scan_cameras()

        if not self.cameras:
            return None

        # Look for C930e first
        for camera in self.cameras:
            if camera.is_c930e:
                logger.info(f"Selected Logitech C930e: {camera}")
                return camera

        # Look for external cameras with high resolution
        external_cameras = [cam for cam in self.cameras if cam.index > 0]
        for camera in external_cameras:
            if camera.width >= 1280 and camera.height >= 720:
                logger.info(f"Selected high-resolution external camera: {camera}")
                return camera

        # Fall back to built-in camera
        built_in = next((cam for cam in self.cameras if cam.index == 0), None)
        if built_in:
            logger.info(f"Selected built-in camera: {built_in}")
            return built_in

        # Last resort: first available camera
        if self.cameras:
            logger.info(f"Selected first available camera: {self.cameras[0]}")
            return self.cameras[0]

        return None

    def initialize_camera(self, camera_index: Optional[int] = None) -> Tuple[cv2.VideoCapture, CameraInfo]:
        """
        Initialize camera with optimal settings.

        Args:
            camera_index: Specific camera index, or None to use best available

        Returns:
            Tuple of (VideoCapture object, CameraInfo)

        Raises:
            RuntimeError: If camera initialization fails
        """
        if camera_index is not None:
            # Use specific camera
            target_camera = next((cam for cam in self.cameras if cam.index == camera_index), None)
            if not target_camera:
                # Create minimal camera info for unknown index
                target_camera = CameraInfo(camera_index, f"Camera {camera_index}")
        else:
            # Use best available camera
            target_camera = self.get_best_camera()
            if not target_camera:
                raise RuntimeError("No cameras available")

        # Initialize camera
        cap = cv2.VideoCapture(target_camera.index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {target_camera.index}")

        # Configure camera based on type
        if target_camera.is_c930e:
            configure_c930e_optimal(cap)
        else:
            # Generic high-quality configuration
            self._configure_generic_camera(cap)

        # Update camera info with actual settings
        target_camera.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        target_camera.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        target_camera.fps = cap.get(cv2.CAP_PROP_FPS)

        return cap, target_camera

    def _configure_generic_camera(self, cap: cv2.VideoCapture):
        """Configure generic camera with good settings."""
        # Try resolutions in order of preference
        resolutions = [(1920, 1080), (1280, 720), (960, 540), (640, 480)]

        for width, height in resolutions:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if actual_width >= width * 0.8 and actual_height >= height * 0.8:
                break

        # Set other properties
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)


def test_camera_performance(camera_index: int, duration: float = 5.0) -> Dict:
    """
    Test camera performance and quality.

    Args:
        camera_index: Camera index to test
        duration: Test duration in seconds

    Returns:
        Dictionary with performance metrics
    """
    logger.info(f"Testing camera {camera_index} performance...")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return {'error': f'Could not open camera {camera_index}'}

    try:
        # Configure camera
        manager = CameraManager()
        camera_info = CameraInfo(camera_index)

        if camera_info.is_c930e:
            configure_c930e_optimal(cap)
        else:
            manager._configure_generic_camera(cap)

        # Test metrics
        frames_captured = 0
        start_time = time.time()
        total_processing_time = 0

        while time.time() - start_time < duration:
            frame_start = time.time()
            ret, frame = cap.read()

            if ret:
                frames_captured += 1
                # Simulate some processing (like our MTG recognition would do)
                if frame is not None:
                    # Basic frame processing to measure overhead
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    edges = cv2.Canny(gray, 50, 150)

                total_processing_time += time.time() - frame_start

        test_duration = time.time() - start_time

        # Calculate metrics
        actual_fps = frames_captured / test_duration
        avg_processing_time = total_processing_time / frames_captured if frames_captured > 0 else 0

        # Get final camera properties
        final_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        final_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        return {
            'camera_index': camera_index,
            'frames_captured': frames_captured,
            'test_duration': test_duration,
            'actual_fps': actual_fps,
            'avg_processing_time_ms': avg_processing_time * 1000,
            'resolution': f"{final_width}x{final_height}",
            'width': final_width,
            'height': final_height
        }

    except Exception as e:
        return {'error': f'Error testing camera {camera_index}: {e}'}

    finally:
        cap.release()


def main():
    """Test the camera utilities."""
    print("🎥 Camera Detection and Management Test")
    print("=" * 50)

    # List all cameras
    cameras = list_available_cameras()

    if not cameras:
        print("❌ No cameras found!")
        return

    print(f"\n📹 Found {len(cameras)} camera(s):")
    for camera in cameras:
        print(f"  {camera}")
        if camera.capabilities.get('supported_resolutions'):
            print(f"    Supported resolutions: {camera.capabilities['supported_resolutions']}")

    # Look for C930e
    c930e_index = find_c930e_camera()
    if c930e_index is not None:
        print(f"\n🎯 Logitech C930e found at index {c930e_index}")

        # Test C930e performance
        print("\n⚡ Testing C930e performance...")
        performance = test_camera_performance(c930e_index, 3.0)
        if 'error' not in performance:
            print(f"  Resolution: {performance['resolution']}")
            print(f"  Actual FPS: {performance['actual_fps']:.1f}")
            print(f"  Processing time: {performance['avg_processing_time_ms']:.1f}ms per frame")
        else:
            print(f"  Error: {performance['error']}")
    else:
        print("\n⚠️ Logitech C930e not detected")

    # Test camera manager
    print("\n🎯 Testing Camera Manager...")
    manager = CameraManager()
    best_camera = manager.get_best_camera()

    if best_camera:
        print(f"Best camera selected: {best_camera}")
        try:
            cap, camera_info = manager.initialize_camera()
            print(f"Camera initialized successfully: {camera_info.width}x{camera_info.height}@{camera_info.fps}fps")
            cap.release()
        except Exception as e:
            print(f"Camera initialization failed: {e}")
    else:
        print("No suitable camera found")


if __name__ == "__main__":
    main()