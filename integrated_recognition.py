#!/usr/bin/env python3
"""
Integrated MTG Card Recognition Pipeline

This script combines YOLOv8n object detection with ResNet18 feature extraction
to create a complete MTG card recognition system. It can detect cards in images
and identify them from a database of 110,000+ MTG cards.

Usage:
    python integrated_recognition.py                               # Use webcam
    python integrated_recognition.py --image path/to/image.jpg     # Process single image
    python integrated_recognition.py --webcam --save-results       # Save detection results
"""

import argparse
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from torchvision import models, transforms
from PIL import Image
import pickle
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import time
from scryfall_loader import ScryfallLoader
from camera_utils import CameraManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResNet18FeatureExtractor:
    """ResNet18-based feature extractor for MTG cards."""

    def __init__(self, device: str = 'cpu'):
        """Initialize the feature extractor."""
        self.device = device

        # Load pre-trained ResNet18
        logger.info("Loading ResNet18 feature extractor...")
        self.model = models.resnet18(weights='IMAGENET1K_V1')

        # Remove the final classification layer to get 512-dim features
        self.model = nn.Sequential(*list(self.model.children())[:-1])

        # Set to evaluation mode
        self.model.eval()
        self.model.to(device)

        # Image preprocessing (ImageNet normalization)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        logger.info(f"ResNet18 feature extractor ready on {device}")

    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract features from a single card image."""
        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        # Convert to PIL Image
        pil_image = Image.fromarray(image_rgb)

        # Apply transforms
        tensor_image = self.transform(pil_image).unsqueeze(0)

        # Extract features
        with torch.no_grad():
            tensor_image = tensor_image.to(self.device)
            features = self.model(tensor_image)

            # Flatten from (1, 512, 1, 1) to (512,)
            features = features.view(-1)

            # Normalize features
            features = torch.nn.functional.normalize(features, p=2, dim=0)

            return features.cpu().numpy()


class CardDatabase:
    """Database for storing and searching card features."""

    def __init__(self, database_path: str, scryfall_json_path: str = None):
        """Load database from disk."""
        logger.info(f"Loading card database from: {database_path}")

        with open(database_path, 'rb') as f:
            data = pickle.load(f)

        self.features = data['features']
        self.metadata = data['metadata']
        self.card_ids = data['card_ids']

        # Load Scryfall metadata for rich card information
        if scryfall_json_path is None:
            scryfall_json_path = "data/scryfall/default_cards/normal/bulk.json"

        self.scryfall_loader = None
        if Path(scryfall_json_path).exists():
            logger.info("Loading Scryfall metadata for rich card information...")
            self.scryfall_loader = ScryfallLoader(scryfall_json_path)
        else:
            logger.warning(f"Scryfall JSON not found at {scryfall_json_path}, using basic metadata only")

        logger.info(f"Database loaded: {len(self.features)} cards, {self.features.shape[1]} features")

    def find_similar_cards(self, query_features: np.ndarray, top_k: int = 5) -> List[Tuple]:
        """Find most similar cards to query."""
        if len(self.features) == 0:
            return []

        # Normalize query features
        query_features = query_features / np.linalg.norm(query_features)

        # Compute similarities
        similarities = np.dot(self.features, query_features)

        # Get top k results
        top_indices = np.argpartition(similarities, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]

        results = []
        for idx in top_indices:
            card_id = self.card_ids[idx]
            similarity = float(similarities[idx])
            basic_metadata = self.metadata[idx]

            # Enhance metadata with Scryfall data if available
            enhanced_metadata = basic_metadata.copy() if isinstance(basic_metadata, dict) else {'card_id': card_id}

            if self.scryfall_loader:
                scryfall_data = self.scryfall_loader.get_card_by_uuid(card_id)
                if scryfall_data:
                    enhanced_metadata.update({
                        'name': scryfall_data['name'],
                        'set_name': scryfall_data['set_name'],
                        'set_code': scryfall_data['set_code'],
                        'type_line': scryfall_data['type_line'],
                        'artist': scryfall_data['artist'],
                        'rarity': scryfall_data['rarity'],
                        'mana_cost': scryfall_data['mana_cost'],
                        'oracle_text': scryfall_data['oracle_text'],
                        'colors': scryfall_data['colors'],
                        'collector_number': scryfall_data['collector_number'],
                        'scryfall_uri': scryfall_data['scryfall_uri'],
                        'prices': scryfall_data['prices']
                    })
                else:
                    # Fallback: try to extract card name from filename if UUID lookup fails
                    if isinstance(basic_metadata, dict) and 'filename' in basic_metadata:
                        filename = basic_metadata['filename']
                        # Remove UUID and extension to get a cleaner name
                        clean_name = filename.replace('.jpg', '').replace('_', ' ')
                        if len(clean_name) > 36:  # UUID length
                            clean_name = clean_name[37:]  # Remove UUID prefix
                        enhanced_metadata['name'] = clean_name or 'Unknown Card'
                    else:
                        enhanced_metadata['name'] = 'Unknown Card'

            results.append((card_id, similarity, enhanced_metadata))

        return results


class RecognitionStabilityManager:
    """Manages recognition result stability to reduce flickering display."""

    def __init__(self, buffer_size: int = 5, min_display_time: float = 1.5, confidence_threshold: float = 0.1):
        """
        Initialize the stability manager.

        Args:
            buffer_size: Number of recent results to track
            min_display_time: Minimum time (seconds) to display each result
            confidence_threshold: Minimum confidence improvement needed for update
        """
        self.buffer_size = buffer_size
        self.min_display_time = min_display_time
        self.confidence_threshold = confidence_threshold

        self.result_buffer = []
        self.current_display = None
        self.display_start_time = 0
        self.last_update_time = 0

    def should_update_display(self, new_results: List[Dict]) -> bool:
        """
        Determine if the display should be updated with new results.

        Args:
            new_results: New recognition results

        Returns:
            True if display should be updated
        """
        current_time = time.time()

        # Always update if no current display
        if self.current_display is None:
            return True

        # Check minimum display time
        if current_time - self.display_start_time < self.min_display_time:
            return False

        # If no new results, don't update
        if not new_results:
            return False

        # Get best result from new results
        new_best = self._get_best_result(new_results)
        if not new_best:
            return False

        # Get current best result
        current_best = self._get_best_result(self.current_display)
        if not current_best:
            return True

        # Check for significant confidence improvement
        new_confidence = self._get_result_confidence(new_best)
        current_confidence = self._get_result_confidence(current_best)

        if new_confidence > current_confidence + self.confidence_threshold:
            return True

        # Check for consistency (same card detected multiple times)
        if self._is_consistent_with_buffer(new_best):
            return True

        return False

    def update_display(self, new_results: List[Dict]) -> List[Dict]:
        """
        Update the current display results.

        Args:
            new_results: New recognition results

        Returns:
            Results to display
        """
        current_time = time.time()

        # Add to buffer
        if new_results:
            self.result_buffer.append({
                'results': new_results,
                'timestamp': current_time
            })

        # Maintain buffer size
        if len(self.result_buffer) > self.buffer_size:
            self.result_buffer.pop(0)

        # Update display if needed
        if self.should_update_display(new_results):
            self.current_display = new_results
            self.display_start_time = current_time
            self.last_update_time = current_time

        return self.current_display or []

    def force_update(self, new_results: List[Dict]) -> List[Dict]:
        """Force an immediate display update."""
        current_time = time.time()
        self.current_display = new_results
        self.display_start_time = current_time
        self.last_update_time = current_time
        return self.current_display or []

    def _get_best_result(self, results: List[Dict]) -> Optional[Dict]:
        """Get the result with highest identification confidence."""
        if not results:
            return None

        best_result = None
        best_confidence = 0

        for result in results:
            confidence = self._get_result_confidence(result)
            if confidence > best_confidence:
                best_confidence = confidence
                best_result = result

        return best_result

    def _get_result_confidence(self, result: Dict) -> float:
        """Get the confidence score of a recognition result."""
        if not result or 'identification' not in result:
            return 0.0

        identification = result['identification']
        if not identification:
            return 0.0

        # Return similarity score of best match
        return identification[0][1] if identification[0] else 0.0

    def _is_consistent_with_buffer(self, new_result: Dict) -> bool:
        """Check if new result is consistent with recent buffer entries."""
        if len(self.result_buffer) < 3:  # Need at least 3 entries for consistency
            return False

        new_card_id = self._get_card_id(new_result)
        if not new_card_id:
            return False

        # Check last 3 entries for same card
        consistent_count = 0
        for buffer_entry in self.result_buffer[-3:]:
            buffer_best = self._get_best_result(buffer_entry['results'])
            if buffer_best:
                buffer_card_id = self._get_card_id(buffer_best)
                if buffer_card_id == new_card_id:
                    consistent_count += 1

        return consistent_count >= 2  # At least 2 out of 3 recent entries match

    def _get_card_id(self, result: Dict) -> Optional[str]:
        """Extract card ID from recognition result."""
        if not result or 'identification' not in result:
            return None

        identification = result['identification']
        if not identification:
            return None

        return identification[0][0] if identification[0] else None

    def get_display_status(self) -> str:
        """Get current display status for UI feedback."""
        if not self.current_display:
            return "Analyzing..."

        current_time = time.time()
        time_since_update = current_time - self.display_start_time

        if time_since_update < self.min_display_time:
            remaining = self.min_display_time - time_since_update
            return f"Stable ({remaining:.1f}s)"
        else:
            return "Ready for update"


class CardImageManager:
    """Manages loading and caching of reference card images."""

    def __init__(self, image_base_path: str = "data/scryfall/default_cards/normal/sets"):
        """
        Initialize the card image manager.

        Args:
            image_base_path: Base path to card image directories
        """
        self.image_base_path = Path(image_base_path)
        self.image_cache = {}  # UUID -> loaded image
        self.cache_size_limit = 100  # Maximum cached images

    def get_card_image(self, card_id: str, target_size: Tuple[int, int] = (200, 280)) -> Optional[np.ndarray]:
        """
        Get card image by UUID.

        Args:
            card_id: Card UUID
            target_size: Desired image size (width, height)

        Returns:
            Card image as numpy array or None if not found
        """
        # Check cache first
        cache_key = f"{card_id}_{target_size[0]}x{target_size[1]}"
        if cache_key in self.image_cache:
            return self.image_cache[cache_key]

        # Try to load image
        image = self._load_card_image(card_id)
        if image is None:
            return None

        # Resize image
        if target_size:
            image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

        # Cache the resized image
        self._cache_image(cache_key, image)

        return image

    def _load_card_image(self, card_id: str) -> Optional[np.ndarray]:
        """Load card image from disk by UUID."""
        # Card images are stored as: {set_code}/{uuid}.jpg
        # We need to search through set directories to find the image

        image_path = None

        # Search through set directories
        if self.image_base_path.exists():
            for set_dir in self.image_base_path.iterdir():
                if set_dir.is_dir():
                    potential_path = set_dir / f"{card_id}.jpg"
                    if potential_path.exists():
                        image_path = potential_path
                        break

        if image_path is None:
            logger.debug(f"Card image not found for UUID: {card_id}")
            return None

        try:
            image = cv2.imread(str(image_path))
            if image is None:
                logger.warning(f"Failed to load image: {image_path}")
                return None

            return image

        except Exception as e:
            logger.warning(f"Error loading card image {image_path}: {e}")
            return None

    def _cache_image(self, cache_key: str, image: np.ndarray):
        """Cache an image with size limit management."""
        # Remove oldest entries if cache is full
        if len(self.image_cache) >= self.cache_size_limit:
            # Remove first (oldest) entry
            oldest_key = next(iter(self.image_cache))
            del self.image_cache[oldest_key]

        self.image_cache[cache_key] = image.copy()

    def clear_cache(self):
        """Clear the image cache."""
        self.image_cache.clear()

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            'cached_images': len(self.image_cache),
            'cache_limit': self.cache_size_limit,
            'base_path': str(self.image_base_path),
            'path_exists': self.image_base_path.exists()
        }


class IntegratedMTGRecognizer:
    """Complete MTG card recognition pipeline."""

    def __init__(self, yolo_model_path: str, database_path: str, device: str = 'cpu', scryfall_json_path: str = None):
        """Initialize the integrated recognition system."""
        self.device = device

        # Load YOLOv8 object detection model
        logger.info(f"Loading YOLOv8 model from: {yolo_model_path}")
        self.yolo_model = YOLO(yolo_model_path)

        # Initialize feature extractor
        self.feature_extractor = ResNet18FeatureExtractor(device=device)

        # Load card database with Scryfall metadata
        self.card_database = CardDatabase(database_path, scryfall_json_path)

        # Initialize stability and image managers
        self.stability_manager = RecognitionStabilityManager()
        self.image_manager = CardImageManager()

        # UI state
        self.show_reference_image = True
        self.force_update_requested = False

        logger.info("🎉 Integrated MTG recognition system ready!")

    def recognize_cards_in_image(self, image: np.ndarray, confidence_threshold: float = 0.4) -> List[Dict]:
        """Recognize MTG cards in an image with enhanced filtering."""
        results = []

        # Step 1: Detect cards using YOLOv8 with stricter settings
        detections = self.yolo_model(image, conf=confidence_threshold, iou=0.3)  # Lower IoU for better NMS

        if detections[0].boxes is None or len(detections[0].boxes) == 0:
            return results

        # Step 2: Filter and validate detections
        boxes = detections[0].boxes
        image_height, image_width = image.shape[:2]

        valid_detections = []

        for i, box in enumerate(boxes):
            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = self.yolo_model.names[class_id]

            # Calculate detection metrics
            width = x2 - x1
            height = y2 - y1
            area = width * height
            aspect_ratio = width / height if height > 0 else 0

            # Enhanced filtering criteria
            min_area = (image_width * image_height) * 0.005  # At least 0.5% of image
            max_area = (image_width * image_height) * 0.4    # At most 40% of image
            min_dimension = min(image_width, image_height) * 0.08  # At least 8% of smaller dimension
            max_dimension = min(image_width, image_height) * 0.8   # At most 80% of smaller dimension

            # MTG card aspect ratio is roughly 2.5:3.5 (0.714), allow some variance
            min_aspect_ratio = 0.55  # More rectangular (taller)
            max_aspect_ratio = 0.85  # Less rectangular (more square)

            # Apply filters
            if (area < min_area or area > max_area):
                logger.debug(f"Detection {i} filtered: area {area} outside range [{min_area}, {max_area}]")
                continue

            if (width < min_dimension or height < min_dimension):
                logger.debug(f"Detection {i} filtered: dimensions too small ({width}x{height})")
                continue

            if (width > max_dimension or height > max_dimension):
                logger.debug(f"Detection {i} filtered: dimensions too large ({width}x{height})")
                continue

            if (aspect_ratio < min_aspect_ratio or aspect_ratio > max_aspect_ratio):
                logger.debug(f"Detection {i} filtered: aspect ratio {aspect_ratio:.3f} outside range [{min_aspect_ratio}, {max_aspect_ratio}]")
                continue

            # Additional quality checks
            if confidence < confidence_threshold * 1.2:  # Require 20% higher confidence for acceptance
                logger.debug(f"Detection {i} filtered: confidence {confidence:.3f} too low")
                continue

            # Check if detection is near image edges (likely partial card)
            edge_threshold = 10
            if (x1 < edge_threshold or y1 < edge_threshold or
                x2 > image_width - edge_threshold or y2 > image_height - edge_threshold):
                if area < min_area * 2:  # Only filter small edge detections
                    logger.debug(f"Detection {i} filtered: too close to image edge")
                    continue

            valid_detections.append((i, box, confidence, class_name, class_id, x1, y1, x2, y2))

        # Step 3: Process valid detections and extract features
        for detection_info in valid_detections:
            i, box, confidence, class_name, class_id, x1, y1, x2, y2 = detection_info

            # Extract card region
            card_region = image[y1:y2, x1:x2]

            if card_region.size == 0:
                continue

            # Step 4: Extract features and find similar cards
            try:
                features = self.feature_extractor.extract_features(card_region)
                similar_cards = self.card_database.find_similar_cards(features, top_k=3)

                # Additional validation: Check identification confidence
                if similar_cards and len(similar_cards) > 0:
                    top_similarity = similar_cards[0][1]
                    if top_similarity < 0.3:  # Minimum similarity threshold
                        logger.debug(f"Detection {i} filtered: low identification similarity {top_similarity:.3f}")
                        continue

                # Create result
                card_result = {
                    'detection': {
                        'bbox': (x1, y1, x2, y2),
                        'confidence': confidence,
                        'class': class_name,
                        'class_id': class_id,
                        'area': (x2-x1) * (y2-y1),
                        'aspect_ratio': (x2-x1) / (y2-y1)
                    },
                    'identification': similar_cards if similar_cards else []
                }

                results.append(card_result)

            except Exception as e:
                logger.warning(f"Error processing card region {i}: {e}")
                continue

        logger.info(f"Filtered detections: {len(boxes)} raw -> {len(results)} valid")
        return results

    def process_single_image(self, image_path: str, output_path: Optional[str] = None) -> List[Dict]:
        """Process a single image file."""
        logger.info(f"Processing image: {image_path}")

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        # Recognize cards
        results = self.recognize_cards_in_image(image)

        # Draw results and save if requested
        if output_path or True:  # Always create annotated image for display
            annotated_image = self.draw_results(image, results)

            if output_path:
                cv2.imwrite(output_path, annotated_image)
                logger.info(f"Annotated image saved: {output_path}")
            else:
                # Display image
                cv2.imshow('MTG Card Recognition', annotated_image)
                print("Press any key to close...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        return results

    def run_webcam(self, save_results: bool = False, camera_index: Optional[int] = None):
        """Run real-time recognition on webcam feed."""
        logger.info("Starting webcam recognition...")

        # Initialize camera using camera manager
        camera_manager = CameraManager()
        try:
            cap, camera_info = camera_manager.initialize_camera(camera_index)
            logger.info(f"Camera initialized: {camera_info}")
        except RuntimeError as e:
            logger.error(f"Camera initialization failed: {e}")
            raise

        # Display camera info
        print(f"🎥 Using Camera: {camera_info.name}")
        print(f"📐 Resolution: {camera_info.width}x{camera_info.height}")
        print(f"⚡ Frame Rate: {camera_info.fps:.1f} FPS")
        if camera_info.is_c930e:
            print("🎯 Logitech C930e detected - Optimized for MTG card recognition!")

        frame_count = 0
        process_every_n_frames = 5  # Process every 5th frame for performance
        current_confidence = 0.4  # Start with higher confidence to reduce false positives

        print("🔥 MTG Card Recognition Active!")
        print("📋 Enhanced Controls:")
        print("   - Press 'q' to quit")
        print("   - Press 's' to save current frame")
        print("   - Press 'r' to recognize cards in current frame")
        print("   - Press 'u' to force update display")
        print("   - Press 'i' to show system info")
        print("   - Press 't' to toggle reference image display")
        print("   - Press '+' to increase detection sensitivity (lower threshold)")
        print("   - Press '-' to decrease detection sensitivity (higher threshold)")
        print(f"📊 Current detection threshold: {current_confidence:.2f}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Enhanced frame processing
            enhanced_frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)

            display_frame = enhanced_frame.copy()

            # Process frame for recognition periodically
            if frame_count % process_every_n_frames == 0:
                try:
                    new_results = self.recognize_cards_in_image(enhanced_frame, confidence_threshold=current_confidence)

                    # Use stability manager to determine what to display
                    if self.force_update_requested:
                        display_results = self.stability_manager.force_update(new_results)
                        self.force_update_requested = False
                    else:
                        display_results = self.stability_manager.update_display(new_results)

                    display_frame = self.draw_results(enhanced_frame, display_results)
                except Exception as e:
                    logger.warning(f"Error in frame processing: {e}")

            # Add frame info with stability status and detection threshold
            status = self.stability_manager.get_display_status()
            info_text = f"Frame: {frame_count} | Status: {status} | Threshold: {current_confidence:.2f}"
            cv2.putText(display_frame, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Display frame
            cv2.imshow('MTG Card Recognition', display_frame)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"recognition_capture_{frame_count}.jpg"
                cv2.imwrite(filename, display_frame)
                print(f"💾 Saved frame: {filename}")
            elif key == ord('r'):
                print("🔍 Processing current frame...")
                try:
                    results = self.recognize_cards_in_image(enhanced_frame)
                    self.print_results(results)
                except Exception as e:
                    print(f"❌ Error: {e}")
            elif key == ord('u'):
                print("🔄 Forcing display update...")
                self.force_update_requested = True
            elif key == ord('i'):
                self._print_system_info()
            elif key == ord('t'):
                self.show_reference_image = not self.show_reference_image
                print(f"📷 Reference image display: {'ON' if self.show_reference_image else 'OFF'}")
            elif key == ord('+') or key == ord('='):
                current_confidence = max(0.1, current_confidence - 0.05)
                print(f"📊 Detection sensitivity increased. Threshold: {current_confidence:.2f}")
            elif key == ord('-') or key == ord('_'):
                current_confidence = min(0.8, current_confidence + 0.05)
                print(f"📊 Detection sensitivity decreased. Threshold: {current_confidence:.2f}")

        cap.release()
        cv2.destroyAllWindows()
        logger.info("Webcam recognition stopped")

    def _print_system_info(self):
        """Print system information and statistics."""
        print("\n" + "="*50)
        print("🔧 SYSTEM INFORMATION")
        print("="*50)

        # Stability manager info
        status = self.stability_manager.get_display_status()
        print(f"📊 Display Status: {status}")
        print(f"🔄 Reference Images: {'ON' if self.show_reference_image else 'OFF'}")

        # Image cache stats
        cache_stats = self.image_manager.get_cache_stats()
        print(f"🖼️  Cached Images: {cache_stats['cached_images']}/{cache_stats['cache_limit']}")
        print(f"📁 Image Path: {cache_stats['base_path']}")
        print(f"✅ Path Exists: {cache_stats['path_exists']}")

        # Database info
        print(f"🗄️  Card Database: {len(self.card_database.features)} cards loaded")
        print(f"🎯 Device: {self.device}")
        print("="*50 + "\n")

    def draw_results(self, image: np.ndarray, results: List[Dict]) -> np.ndarray:
        """Draw recognition results on image."""
        annotated_image = image.copy()

        for result in results:
            detection = result['detection']
            identification = result['identification']

            # Draw bounding box
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class']

            # Color based on class
            color_map = {
                'card_art': (0, 255, 0),      # Green
                'magic_card': (255, 0, 0),    # Blue
                'set_symbol': (0, 255, 255)   # Yellow
            }
            color = color_map.get(class_name, (128, 128, 128))

            # Draw bounding box
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)

            # Draw detection info
            detection_text = f"{class_name}: {confidence:.2f}"
            cv2.putText(annotated_image, detection_text, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw identification results with rich metadata
            if identification:
                best_match = identification[0]
                card_id, similarity, metadata = best_match

                # Extract rich card information
                card_name = "Unknown Card"
                set_info = ""
                artist_info = ""

                if isinstance(metadata, dict):
                    card_name = metadata.get('name', metadata.get('filename', card_id))

                    # Build set information
                    set_name = metadata.get('set_name', '')
                    set_code = metadata.get('set_code', '')
                    if set_name and set_code:
                        set_info = f" - {set_name} [{set_code.upper()}]"
                    elif set_code:
                        set_info = f" - [{set_code.upper()}]"

                    # Artist information
                    artist = metadata.get('artist', '')
                    if artist and artist != 'Unknown Artist':
                        artist_info = f" by {artist}"

                # Truncate long names for display
                display_name = card_name
                if len(display_name) > 25:
                    display_name = display_name[:22] + "..."

                # Display card name and similarity
                name_text = f"{display_name} ({similarity:.3f})"
                cv2.putText(annotated_image, name_text, (x1, y2 + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Display set information if available
                if set_info:
                    set_text = set_info
                    if len(set_text) > 30:
                        set_text = set_text[:27] + "..."
                    cv2.putText(annotated_image, set_text, (x1, y2 + 45),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                # Display rarity and type information if available
                if isinstance(metadata, dict):
                    rarity = metadata.get('rarity', '')
                    type_line = metadata.get('type_line', '')

                    # Create info line with rarity and type
                    info_parts = []
                    if rarity:
                        info_parts.append(rarity.title())
                    if type_line:
                        # Simplify type line for display
                        simplified_type = type_line.split(' — ')[0] if ' — ' in type_line else type_line
                        if len(simplified_type) > 20:
                            simplified_type = simplified_type[:17] + "..."
                        info_parts.append(simplified_type)

                    if info_parts:
                        info_text = " | ".join(info_parts)
                        if len(info_text) > 35:
                            info_text = info_text[:32] + "..."
                        cv2.putText(annotated_image, info_text, (x1, y2 + 65),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Add reference card image overlay if enabled and we have results
        if self.show_reference_image and results:
            annotated_image = self._add_reference_card_overlay(annotated_image, results)

        return annotated_image

    def print_results(self, results: List[Dict]):
        """Print recognition results to console."""
        if not results:
            print("No cards detected")
            return

        print(f"\n🎯 Found {len(results)} card(s):")
        for i, result in enumerate(results, 1):
            detection = result['detection']
            identification = result['identification']

            print(f"\n  Card {i}:")
            print(f"    Detection: {detection['class']} (confidence: {detection['confidence']:.3f})")

            if identification:
                print(f"    Top matches:")
                for j, (card_id, similarity, metadata) in enumerate(identification[:3], 1):
                    card_name = "Unknown Card"
                    card_details = ""

                    if isinstance(metadata, dict):
                        card_name = metadata.get('name', metadata.get('filename', card_id))

                        # Build detailed information
                        details = []

                        # Set information
                        set_name = metadata.get('set_name', '')
                        set_code = metadata.get('set_code', '')
                        if set_name and set_code:
                            details.append(f"{set_name} [{set_code.upper()}]")
                        elif set_code:
                            details.append(f"[{set_code.upper()}]")

                        # Rarity and type
                        rarity = metadata.get('rarity', '')
                        type_line = metadata.get('type_line', '')
                        if rarity:
                            details.append(f"{rarity.title()}")
                        if type_line:
                            # Simplify type for console display
                            simplified_type = type_line.split(' — ')[0] if ' — ' in type_line else type_line
                            details.append(simplified_type)

                        # Artist
                        artist = metadata.get('artist', '')
                        if artist and artist != 'Unknown Artist':
                            details.append(f"by {artist}")

                        # Mana cost
                        mana_cost = metadata.get('mana_cost', '')
                        if mana_cost:
                            details.append(f"Cost: {mana_cost}")

                        if details:
                            card_details = f" - {' | '.join(details)}"

                    print(f"      {j}. {card_name}{card_details}")
                    print(f"         Similarity: {similarity:.4f}")

                    # Show oracle text for the top match
                    if j == 1 and isinstance(metadata, dict):
                        oracle_text = metadata.get('oracle_text', '')
                        if oracle_text:
                            # Truncate long oracle text
                            if len(oracle_text) > 100:
                                oracle_text = oracle_text[:97] + "..."
                            print(f"         Text: {oracle_text}")
            else:
                print("    No identification matches found")

    def _add_reference_card_overlay(self, image: np.ndarray, results: List[Dict]) -> np.ndarray:
        """Add reference card image overlays for ALL detected cards."""
        if not results:
            return image

        # Create a copy to modify
        result_image = image.copy()
        image_height, image_width = result_image.shape[:2]

        # Reference image dimensions
        ref_width, ref_height = 150, 210  # Slightly smaller for multiple cards
        padding = 10
        border_thickness = 2

        # Calculate layout for multiple reference images
        max_cards_per_row = max(1, (image_width - 40) // (ref_width + padding))
        current_row = 0
        current_col = 0

        # Process each detected card
        for i, result in enumerate(results):
            if 'identification' not in result or not result['identification']:
                continue

            # Get card identification info
            card_id, similarity, metadata = result['identification'][0]

            # Load reference card image
            reference_image = self.image_manager.get_card_image(card_id, target_size=(ref_width, ref_height))
            if reference_image is None:
                continue

            # Calculate position for this reference image
            start_x = 20 + current_col * (ref_width + padding)
            start_y = image_height - ref_height - 60 - (current_row * (ref_height + 40))

            # Check if overlay fits within image bounds
            if (start_x + ref_width > image_width - 20 or
                start_y < 20 or
                start_y + ref_height > image_height - 20):
                # Move to next row if current position doesn't fit
                if current_col > 0:
                    current_row += 1
                    current_col = 0
                    start_x = 20
                    start_y = image_height - ref_height - 60 - (current_row * (ref_height + 40))

                    # Check again if it fits
                    if start_y < 20:
                        break  # No more space for reference images

            # Add semi-transparent background
            try:
                overlay_bg = result_image[start_y:start_y + ref_height, start_x:start_x + ref_width].copy()
                alpha = 0.92  # Slightly more transparent for multiple images

                # Blend the reference card image
                blended_region = cv2.addWeighted(reference_image, alpha, overlay_bg, 1 - alpha, 0)
                result_image[start_y:start_y + ref_height, start_x:start_x + ref_width] = blended_region

                # Add colored border (different color per card for distinction)
                border_colors = [
                    (0, 255, 255),   # Yellow
                    (0, 255, 0),     # Green
                    (255, 0, 255),   # Magenta
                    (255, 255, 0),   # Cyan
                    (0, 165, 255),   # Orange
                    (255, 0, 0),     # Blue
                ]
                border_color = border_colors[i % len(border_colors)]

                cv2.rectangle(result_image,
                             (start_x - border_thickness, start_y - border_thickness),
                             (start_x + ref_width + border_thickness, start_y + ref_height + border_thickness),
                             border_color, border_thickness)

                # Add card name label above the reference image
                card_name = "Unknown Card"
                if isinstance(metadata, dict):
                    card_name = metadata.get('name', card_name)

                # Truncate long names
                if len(card_name) > 15:
                    card_name = card_name[:12] + "..."

                label_y = start_y - 5
                label_bg_color = (0, 0, 0)  # Black background
                label_text_color = border_color

                # Add label background
                label_size = cv2.getTextSize(card_name, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                cv2.rectangle(result_image,
                             (start_x, label_y - label_size[1] - 3),
                             (start_x + label_size[0] + 6, label_y + 2),
                             label_bg_color, -1)

                # Add label text
                cv2.putText(result_image, card_name, (start_x + 3, label_y - 1),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, label_text_color, 1)

                # Add confidence indicator below the reference image
                confidence_text = f"{similarity:.3f}"
                conf_y = start_y + ref_height + 12
                cv2.putText(result_image, confidence_text, (start_x + 3, conf_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, border_color, 1)

                # Update position for next card
                current_col += 1
                if current_col >= max_cards_per_row:
                    current_col = 0
                    current_row += 1

            except Exception as e:
                logger.debug(f"Error adding reference overlay for card {i}: {e}")
                continue

        # Add multi-card status indicator
        if len(results) > 1:
            status_text = f"Recognizing {len(results)} cards"
            status_bg_color = (0, 0, 0)
            status_text_color = (255, 255, 255)

            # Position at top-right
            status_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
            status_x = image_width - status_size[0] - 15
            status_y = 25

            # Add background
            cv2.rectangle(result_image,
                         (status_x - 5, status_y - status_size[1] - 3),
                         (status_x + status_size[0] + 5, status_y + 3),
                         status_bg_color, -1)

            # Add text
            cv2.putText(result_image, status_text, (status_x, status_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_text_color, 1)

        return result_image


def main():
    parser = argparse.ArgumentParser(
        description="Integrated MTG Card Recognition System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python integrated_recognition.py                                # Use webcam
  python integrated_recognition.py --image test.jpg               # Process image
  python integrated_recognition.py --webcam --save-results        # Webcam with saving
        """
    )

    parser.add_argument(
        "--yolo-model",
        default="runs/detect/mtg_card_detection_v8n3/weights/best.pt",
        help="Path to YOLOv8 model weights"
    )
    parser.add_argument(
        "--database",
        default="data/card_features_100k.pkl",
        help="Path to card feature database"
    )
    parser.add_argument(
        "--image",
        help="Path to input image (if not provided, uses webcam)"
    )
    parser.add_argument(
        "--output",
        help="Path to save annotated image"
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Force webcam mode even if --image is provided"
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save recognition results during webcam mode"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to use for processing"
    )
    parser.add_argument(
        "--camera",
        type=int,
        help="Camera index to use (default: auto-detect best camera, 0=built-in, 1=external)"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.3,
        help="Detection confidence threshold (default: 0.3)"
    )

    args = parser.parse_args()

    print("🎯 MTG Card Recognition System")
    print("=" * 50)

    # Validate inputs
    yolo_path = Path(args.yolo_model)
    database_path = Path(args.database)

    if not yolo_path.exists():
        print(f"❌ YOLOv8 model not found: {yolo_path}")
        sys.exit(1)

    if not database_path.exists():
        print(f"❌ Card database not found: {database_path}")
        sys.exit(1)

    # Check CUDA availability
    if args.device == "cuda" and not torch.cuda.is_available():
        print("⚠️ CUDA requested but not available, falling back to CPU")
        args.device = "cpu"

    print(f"🎯 YOLOv8 Model: {yolo_path}")
    print(f"🗄️  Database: {database_path}")
    print(f"🖥️  Device: {args.device}")

    try:
        # Initialize recognition system
        recognizer = IntegratedMTGRecognizer(
            str(yolo_path),
            str(database_path),
            device=args.device
        )

        if args.image and not args.webcam:
            # Process single image
            results = recognizer.process_single_image(args.image, args.output)
            recognizer.print_results(results)
        else:
            # Run webcam mode
            recognizer.run_webcam(save_results=args.save_results, camera_index=args.camera)

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()