# MTG Card Recognition System

A complete computer vision system for recognizing Magic: The Gathering cards using webcam input. The system uses deep learning feature extraction with a pre-trained ResNet18 model and similarity-based matching for real-time card identification.

## Features

- **Automated Card Downloading**: Downloads high-quality card images from Scryfall API
- **Deep Learning Feature Extraction**: Uses pre-trained ResNet18 for robust visual features
- **Real-time Recognition**: Webcam interface with live card identification
- **Similarity Matching**: Cosine similarity-based card matching with confidence scores
- **Interactive Interface**: Click-and-drag region selection for precise card recognition
- **CPU-Optimized**: Runs efficiently on macOS without GPU requirements

## System Architecture

### Core Components

1. **Card Image Downloader** (`download_cards.py`)
   - Downloads card images from Scryfall's bulk data API
   - Supports specific MTG set filtering
   - Multi-threaded downloading with proxy support
   - Caches images locally to avoid re-downloading

2. **Feature Extractor** (`feature_extractor.py`)
   - Uses pre-trained ResNet18 model (ImageNet weights)
   - Extracts 512-dimensional feature vectors from card images
   - Includes feature database for fast similarity search
   - Batch processing for efficient feature extraction

3. **Webcam Interface** (`webcam_interface.py`)
   - Real-time webcam capture with OpenCV
   - Interactive region selection (click and drag)
   - Live recognition results with confidence scores
   - Keyboard shortcuts for various functions

4. **Main System** (`mtg_recognizer.py`)
   - Unified interface for the complete pipeline
   - Command-line interface for different operations
   - System status and information reporting

### Technical Approach

The system uses a **transfer learning approach** without fine-tuning:

1. **Feature Extraction**: Pre-trained ResNet18 (trained on ImageNet) extracts visual features from card images
2. **Reference Database**: Features from known cards are stored in a searchable database
3. **Similarity Matching**: When a new card is presented, its features are compared against the database using cosine similarity
4. **Real-time Recognition**: The webcam interface allows users to select card regions and get instant identification

## Installation

### Prerequisites

- Python 3.8+
- macOS (tested on macOS 14.6)
- Webcam access

### Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd mtg-recognizer
   ```

2. **Create and activate virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install MTG data package**:
   ```bash
   cd mtg-dataset
   pip install -e .
   cd ..
   ```

## Usage

### Quick Start (Complete Pipeline)

Run the complete pipeline to download cards, build the database, and launch the webcam interface:

```bash
python mtg_recognizer.py pipeline --sets snc neo vow mid stx afr khm znr
```

This will:
1. Download card images from the specified sets
2. Extract features and build the recognition database
3. Launch the webcam interface for real-time recognition

### Step-by-Step Usage

#### 1. Download Card Images

Download images from specific MTG sets:

```bash
python mtg_recognizer.py download --sets snc neo vow mid stx afr khm znr
```

Available sets include:
- `snc`: Streets of New Capenna
- `neo`: Kamigawa: Neon Dynasty
- `vow`: Innistrad: Crimson Vow
- `mid`: Innistrad: Midnight Hunt
- `stx`: Strixhaven: School of Mages
- `afr`: Adventures in the Forgotten Realms
- `khm`: Kaldheim
- `znr`: Zendikar Rising

#### 2. Build Feature Database

Extract features from downloaded images and build the recognition database:

```bash
python mtg_recognizer.py build
```

This process may take several minutes depending on the number of cards.

#### 3. Run Webcam Recognition

Launch the real-time recognition interface:

```bash
python mtg_recognizer.py recognize
```

### Alternative: Individual Scripts

You can also run components separately:

```bash
# Download cards
python download_cards.py --sets snc neo vow --output-dir ./data/card_images

# Build feature database
python feature_extractor.py --image-dir ./data/card_images --output ./data/card_features.pkl

# Run webcam interface
python webcam_interface.py --database ./data/card_features.pkl
```

## Webcam Interface Controls

Once the webcam interface is running:

- **Click and Drag**: Select card region for recognition
- **SPACE**: Recognize the selected region
- **R**: Reset selection
- **C**: Capture and save current frame
- **Q**: Quit application

### Recognition Tips

1. **Good Lighting**: Ensure cards are well-lit with minimal shadows
2. **Clear Background**: Place cards on a contrasting background
3. **Full Card Visible**: Try to capture the entire card in the selection
4. **Stable Camera**: Keep the camera steady during recognition
5. **Card Orientation**: Cards work best when upright and unrotated

## Configuration Options

### Command Line Arguments

```bash
python mtg_recognizer.py [command] [options]
```

**Global Options**:
- `--data-dir`: Directory for storing data files (default: `./data`)
- `--device`: Computation device - `cpu` or `cuda` (default: `cpu`)
- `--verbose, -v`: Enable verbose logging

**Commands**:
- `pipeline`: Run complete pipeline (download + build + recognize)
- `setup`: Download cards and build database
- `download`: Download card images only
- `build`: Build feature database only
- `recognize`: Run webcam recognition only
- `info`: Show system status and information

### Image Types

When downloading, you can specify different image types:

- `normal`: Standard card images (recommended)
- `large`: High-resolution images
- `small`: Smaller images (faster download)
- `png`: PNG format images
- `border_crop`: Cropped to card borders
- `art_crop`: Cropped to artwork only

## System Requirements

### Hardware
- **CPU**: Any modern multi-core processor (Intel/Apple Silicon)
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2-5GB for card images and features (depending on sets)
- **Camera**: Any USB or built-in webcam

### Software
- **OS**: macOS 10.14+ (tested on macOS 14.6)
- **Python**: 3.8 - 3.11
- **Dependencies**: See `requirements.txt`

### Performance Notes

- **Feature Extraction**: ~1-3 seconds per card on modern CPUs
- **Recognition Speed**: <0.5 seconds per query
- **Database Size**: ~50MB per 1000 cards
- **Memory Usage**: ~2-4GB during operation

## Troubleshooting

### Common Issues

1. **Webcam not detected**:
   ```bash
   # Check if webcam is available
   python -c "import cv2; print('Webcam available:', cv2.VideoCapture(0).isOpened())"
   ```

2. **Download fails**:
   - Check internet connection
   - Verify MTG set codes are correct
   - Some sets may not be available in bulk data

3. **Recognition accuracy issues**:
   - Ensure good lighting conditions
   - Try different image types during download
   - Add more cards to the database from different sets

4. **Memory issues**:
   - Reduce batch size: `--batch-size 16`
   - Close other applications
   - Use smaller image types

### Debug Mode

Enable verbose logging for detailed information:

```bash
python mtg_recognizer.py --verbose pipeline --sets snc neo
```

### System Information

Check system status and database information:

```bash
python mtg_recognizer.py info
```

## Technical Details

### Feature Extraction

The system uses ResNet18 with the following modifications:
- Removes the final classification layer
- Uses features from the average pooling layer (512 dimensions)
- Applies L2 normalization for better similarity computation
- Uses ImageNet preprocessing (resize to 224x224, normalize)

### Similarity Matching

Card matching uses cosine similarity:
- Feature vectors are L2-normalized
- Cosine similarity ranges from -1 to 1 (higher = more similar)
- Top-K matching returns the most similar cards
- Confidence threshold can be adjusted for filtering

### Database Format

The feature database stores:
- **Features**: 512-dimensional numpy arrays
- **Metadata**: Card names, set codes, file paths
- **Format**: Pickle file for fast loading
- **Indexing**: Fast similarity search using matrix operations

## Extending the System

### Adding New Sets

To add support for new MTG sets:

1. Check available sets in Scryfall API
2. Add set codes to the download command
3. Rebuild the feature database

### Custom Feature Extractors

The system is designed to support different feature extractors:

```python
from feature_extractor import CardFeatureDatabase

# Create custom extractor
class CustomFeatureExtractor:
    def extract_features(self, image):
        # Your custom feature extraction logic
        return features

# Use with existing database
database = CardFeatureDatabase()
# ... add features and use for recognition
```

### Integration with Other Systems

The modular design allows integration with:
- Web applications (Flask/Django)
- Mobile apps (via API)
- Batch processing systems
- Other computer vision pipelines

## Contributing

Contributions are welcome! Areas for improvement:

- **Accuracy**: Better feature extractors or fine-tuned models
- **Performance**: Optimization for faster recognition
- **UI/UX**: Enhanced webcam interface
- **Features**: Support for rotated cards, multiple cards, etc.
- **Documentation**: Additional examples and tutorials

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Scryfall**: For providing the comprehensive MTG card database API
- **PyTorch**: For the deep learning framework and pre-trained models
- **OpenCV**: For computer vision and webcam functionality
- **MTG Community**: For inspiration and feedback

---

**Note**: This system is designed for educational and personal use. Please respect Wizards of the Coast's intellectual property and Scryfall's API usage guidelines.