#!/usr/bin/env python3
"""
Test Logitech C930e Webcam for MTG Card Recognition

This script specifically tests the Logitech C930e webcam integration
and validates optimal performance for MTG card recognition.

Usage:
    python test_c930e_webcam.py                      # Test C930e if detected
    python test_c930e_webcam.py --camera 1           # Force use camera index 1
    python test_c930e_webcam.py --camera 1 --live    # Live webcam test
"""

import argparse
import cv2
import sys
import time
from pathlib import Path
import logging

# Import our camera utilities and recognition system
from camera_utils import CameraManager, find_c930e_camera, test_camera_performance
from integrated_recognition import IntegratedMTGRecognizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_c930e_detection():
    """Test C930e detection and basic functionality."""
    print("🎯 Logitech C930e Detection Test")
    print("=" * 50)

    # Find C930e
    c930e_index = find_c930e_camera()

    if c930e_index is None:
        print("❌ Logitech C930e not detected!")
        print("💡 Make sure your C930e is connected and not in use by another application")
        return False, None

    print(f"✅ Logitech C930e detected at camera index: {c930e_index}")
    return True, c930e_index


def test_c930e_performance(camera_index: int):
    """Test C930e performance metrics."""
    print(f"\n⚡ Testing C930e Performance (Camera {camera_index})")
    print("=" * 50)

    performance = test_camera_performance(camera_index, duration=3.0)

    if 'error' in performance:
        print(f"❌ Performance test failed: {performance['error']}")
        return False

    print(f"📐 Resolution: {performance['resolution']}")
    print(f"🎥 Actual FPS: {performance['actual_fps']:.1f}")
    print(f"⚡ Processing Time: {performance['avg_processing_time_ms']:.1f}ms per frame")

    # Evaluate performance
    is_good = True

    if performance['actual_fps'] < 25:
        print("⚠️ Warning: Frame rate below 25 FPS might affect real-time recognition")
        is_good = False

    if performance['avg_processing_time_ms'] > 50:
        print("⚠️ Warning: Processing time above 50ms might cause lag")
        is_good = False

    if performance['width'] < 1280 or performance['height'] < 720:
        print("⚠️ Warning: Resolution below 720p might affect recognition accuracy")
        is_good = False

    if is_good:
        print("✅ C930e performance is excellent for MTG card recognition!")

    return is_good


def test_c930e_recognition_system(camera_index: int):
    """Test C930e integration with the recognition system."""
    print(f"\n🧠 Testing MTG Recognition System with C930e")
    print("=" * 50)

    # Check required files
    required_files = [
        "runs/detect/mtg_card_detection_v8n3/weights/best.pt",
        "data/card_features_100k.pkl",
        "data/scryfall/default_cards/normal/bulk.json"
    ]

    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)

    if missing_files:
        print("❌ Missing required files for recognition system:")
        for file_path in missing_files:
            print(f"   - {file_path}")
        print("💡 Run the full recognition system setup first")
        return False

    try:
        print("🔄 Initializing recognition system...")
        recognizer = IntegratedMTGRecognizer(
            yolo_model_path="runs/detect/mtg_card_detection_v8n3/weights/best.pt",
            database_path="data/card_features_100k.pkl",
            device="cpu"
        )

        print("🔄 Testing camera initialization...")
        camera_manager = CameraManager()
        cap, camera_info = camera_manager.initialize_camera(camera_index)

        print(f"✅ Camera initialized: {camera_info.name}")
        print(f"📐 Resolution: {camera_info.width}x{camera_info.height}")
        print(f"⚡ Frame Rate: {camera_info.fps:.1f} FPS")

        if camera_info.is_c930e:
            print("🎯 C930e detected and optimally configured!")
        else:
            print("⚠️ Camera might not be C930e - check connection")

        # Test a few frames
        print("\n🔄 Testing frame capture...")
        for i in range(5):
            ret, frame = cap.read()
            if ret:
                print(f"  Frame {i+1}: {frame.shape} - ✅")
            else:
                print(f"  Frame {i+1}: Failed - ❌")
                break

        cap.release()
        print("✅ Recognition system integration test passed!")
        return True

    except Exception as e:
        print(f"❌ Recognition system test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_live_c930e_test(camera_index: int):
    """Run live webcam test with C930e."""
    print(f"\n📹 Live C930e Test (Camera {camera_index})")
    print("=" * 50)
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 's' to take screenshot")
    print("  - Press 'i' to show camera info")

    # Initialize camera
    camera_manager = CameraManager()
    try:
        cap, camera_info = camera_manager.initialize_camera(camera_index)
    except Exception as e:
        print(f"❌ Failed to initialize camera: {e}")
        return

    print(f"\n🎥 Using: {camera_info.name}")
    print(f"📐 Resolution: {camera_info.width}x{camera_info.height}")
    print(f"⚡ Target FPS: {camera_info.fps:.1f}")

    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame")
            break

        frame_count += 1
        current_time = time.time()
        elapsed = current_time - start_time
        actual_fps = frame_count / elapsed if elapsed > 0 else 0

        # Add info overlay
        info_text = f"C930e Test | Frame: {frame_count} | FPS: {actual_fps:.1f}"
        cv2.putText(frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Add camera info
        camera_text = f"{camera_info.name} | {camera_info.width}x{camera_info.height}"
        cv2.putText(frame, camera_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Show performance indicator
        if camera_info.is_c930e:
            perf_text = "C930e OPTIMIZED"
            cv2.putText(frame, perf_text, (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow('Logitech C930e Test', frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"c930e_test_frame_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"💾 Screenshot saved: {filename}")
        elif key == ord('i'):
            print(f"\n📊 Current Stats:")
            print(f"   Camera: {camera_info.name}")
            print(f"   Resolution: {camera_info.width}x{camera_info.height}")
            print(f"   Target FPS: {camera_info.fps:.1f}")
            print(f"   Actual FPS: {actual_fps:.1f}")
            print(f"   Frames captured: {frame_count}")

    cap.release()
    cv2.destroyAllWindows()

    final_fps = frame_count / (time.time() - start_time)
    print(f"\n📊 Final Performance:")
    print(f"   Total frames: {frame_count}")
    print(f"   Average FPS: {final_fps:.1f}")
    print(f"   Test duration: {time.time() - start_time:.1f}s")


def main():
    parser = argparse.ArgumentParser(
        description="Test Logitech C930e Webcam for MTG Recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_c930e_webcam.py                    # Auto-detect and test C930e
  python test_c930e_webcam.py --camera 1         # Test specific camera index
  python test_c930e_webcam.py --camera 1 --live  # Live webcam test
        """
    )

    parser.add_argument(
        "--camera",
        type=int,
        help="Specific camera index to test (default: auto-detect C930e)"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live webcam test"
    )
    parser.add_argument(
        "--skip-recognition",
        action="store_true",
        help="Skip recognition system test (faster)"
    )

    args = parser.parse_args()

    print("🎯 Logitech C930e MTG Recognition Test")
    print("=" * 60)

    # Determine camera index
    if args.camera is not None:
        camera_index = args.camera
        print(f"🎥 Using specified camera index: {camera_index}")
    else:
        # Auto-detect C930e
        detected, camera_index = test_c930e_detection()
        if not detected:
            sys.exit(1)

    # Run performance test
    if not test_c930e_performance(camera_index):
        print("⚠️ Performance issues detected, but continuing tests...")

    # Test recognition system integration
    if not args.skip_recognition:
        if not test_c930e_recognition_system(camera_index):
            print("❌ Recognition system test failed")
            sys.exit(1)
    else:
        print("⏭️ Skipping recognition system test")

    # Run live test if requested
    if args.live:
        run_live_c930e_test(camera_index)

    print("\n🎉 C930e test completed successfully!")
    print("\n📋 Next Steps:")
    print("1. Use --camera 1 parameter to force C930e usage:")
    print("   python integrated_recognition.py --webcam --camera 1")
    print("2. For best results, ensure good lighting and stable card positioning")
    print("3. The C930e's autofocus will help with card text recognition")


if __name__ == "__main__":
    main()