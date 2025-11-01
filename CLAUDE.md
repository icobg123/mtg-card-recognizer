# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an MTG (Magic: The Gathering) card image recognition project. The repository contains a Python package called `mtgdata` (in the `mtg-dataset/` subdirectory) for downloading, caching, and converting MTG card images from Scryfall's API into datasets suitable for machine learning tasks.

## Project Structure

The main codebase lives in `mtg-dataset/`:
- `mtgdata/scryfall.py` - Core module for downloading card images from Scryfall API. Contains `ScryfallDataset`, `ScryfallCardFace`, and `ScryfallCardFaceDatasetManager` classes.
- `mtgdata/scryfall_convert.py` - Converts downloaded images to HDF5 format for faster access and provides `generate_converted_dataset()` function.
- `mtgdata/util/hdf5.py` - Helper classes `Hdf5Dataset` and `NumpyDataset` for loading HDF5 datasets (supports pickling for multi-process data loading).
- `download_with_mtgdata.py` - Example script showing how to download and organize cards by set.

## Key Commands

### Environment Setup
```bash
# Activate virtual environment
source venv/bin/activate

# Install the package in development mode
cd mtg-dataset
pip install -e .

# Install with conversion dependencies
pip install -e ".[convert]"
```

### Download Card Images
```bash
# Download images (command-line)
cd mtg-dataset
python -m mtgdata prepare --help

# Using the example script
python download_with_mtgdata.py
```

### Convert to HDF5 Dataset
```bash
# Convert images to HDF5 format
cd mtg-dataset
python -m mtgdata convert --help
```

### Testing
```bash
# Run all tests
cd mtg-dataset
pytest

# Skip tests that require extra dependencies
pytest -m 'not extra_test'
```

### Code Quality
```bash
# Run pre-commit hooks (uses ruff for linting/formatting)
cd mtg-dataset
pre-commit run --all-files
```

## Architecture Notes

### Data Pipeline
1. **Download Phase**: `ScryfallCardFaceDatasetManager` queries Scryfall's bulk data API, downloads card metadata JSON, parses it to extract card faces, and downloads individual card images using multithreaded proxies.
2. **Caching**: Images are cached locally to avoid re-downloading. The system tracks bulk data updates and only re-downloads when data becomes stale (after 365 days by default).
3. **Conversion Phase**: `scryfall_convert.py` reads downloaded images, applies transformations (resize, pad to square, RGB conversion), and writes them to HDF5 format with compression.
4. **Loading**: `Hdf5Dataset` provides a PyTorch-compatible dataset interface that supports multi-worker data loading via pickle support for h5py files.

### Image Types and Bulk Types
- **Image Types** (from `ScryfallImageType`): `small`, `normal`, `large`, `png`, `border_crop`, `art_crop` - each has different dimensions and use cases.
- **Bulk Types** (from `ScryfallBulkType`): `default_cards`, `all_cards`, `unique_artwork`, `oracle_cards`, `rulings` - different card datasets from Scryfall.

### Card Face Handling
The system handles multi-faced cards (like double-faced or split cards) by extracting each face separately as a `ScryfallCardFace` dataclass. Each face has its own image URI, metadata, and file path.

### Proxy System
Uses `doorway` library's `ProxyDownloader` for downloading images through randomized proxies to avoid rate limiting. Custom proxy scrapers can be registered if the default proxy scraping logic becomes outdated.

## Development Notes

- The package uses `setuptools-scm` for version management based on git tags.
- Pre-commit hooks enforce code quality using ruff (linter and formatter).
- The codebase targets Python 3.9+ with support up to Python 3.13.
- Virtual environment is at the root level (`venv/`), while the package code is in `mtg-dataset/`.
