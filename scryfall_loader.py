#!/usr/bin/env python3
"""
Scryfall Data Loader

This module provides utilities for loading and managing Scryfall card data
from the bulk JSON files. It creates fast UUID-to-card-data mappings for
enhanced card recognition with rich metadata.

Usage:
    from scryfall_loader import ScryfallLoader

    loader = ScryfallLoader("data/scryfall/default_cards/normal/bulk.json")
    card_data = loader.get_card_by_uuid("0000419b-0bba-4488-8f7a-6194544ce91e")
    print(card_data['name'])  # "Forest"
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Set
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ScryfallLoader:
    """Efficient loader for Scryfall card data with UUID-based lookups."""

    def __init__(self, bulk_json_path: str):
        """
        Initialize the Scryfall loader.

        Args:
            bulk_json_path: Path to the Scryfall bulk.json file
        """
        self.bulk_json_path = Path(bulk_json_path)
        self.card_data: Dict[str, Dict[str, Any]] = {}
        self.loaded = False

        # Load data immediately for better performance
        self.load_data()

    def load_data(self) -> None:
        """Load and index all card data from the JSON file."""
        if not self.bulk_json_path.exists():
            logger.warning(f"Scryfall bulk.json not found at: {self.bulk_json_path}")
            return

        logger.info(f"Loading Scryfall card data from: {self.bulk_json_path}")
        start_time = time.time()

        try:
            with open(self.bulk_json_path, 'r', encoding='utf-8') as f:
                cards = json.load(f)

            # Build UUID lookup index
            for card in cards:
                uuid = card.get('id')
                if uuid:
                    # Extract and clean the most useful fields
                    clean_card_data = {
                        'uuid': uuid,
                        'name': card.get('name', 'Unknown Card'),
                        'set_code': card.get('set', ''),
                        'set_name': card.get('set_name', 'Unknown Set'),
                        'type_line': card.get('type_line', ''),
                        'mana_cost': card.get('mana_cost', ''),
                        'cmc': card.get('cmc', 0),
                        'colors': card.get('colors', []),
                        'rarity': card.get('rarity', 'common'),
                        'artist': card.get('artist', 'Unknown Artist'),
                        'collector_number': card.get('collector_number', ''),
                        'released_at': card.get('released_at', ''),
                        'oracle_text': card.get('oracle_text', ''),
                        'power': card.get('power'),
                        'toughness': card.get('toughness'),
                        'layout': card.get('layout', 'normal'),
                        'flavor_text': card.get('flavor_text', ''),
                        'digital': card.get('digital', False),
                        'prices': card.get('prices', {}),
                        'scryfall_uri': card.get('scryfall_uri', ''),
                    }
                    self.card_data[uuid] = clean_card_data

            load_time = time.time() - start_time
            logger.info(f"✅ Loaded {len(self.card_data):,} cards in {load_time:.2f}s")
            self.loaded = True

        except Exception as e:
            logger.error(f"❌ Failed to load Scryfall data: {e}")
            self.loaded = False

    def get_card_by_uuid(self, uuid: str) -> Optional[Dict[str, Any]]:
        """
        Get card data by UUID.

        Args:
            uuid: Card UUID (Scryfall ID)

        Returns:
            Card data dictionary or None if not found
        """
        return self.card_data.get(uuid)

    def get_cards_by_name(self, name: str, exact_match: bool = True) -> list[Dict[str, Any]]:
        """
        Get cards by name.

        Args:
            name: Card name to search for
            exact_match: If True, requires exact match. If False, substring match.

        Returns:
            List of matching card data dictionaries
        """
        results = []
        search_name = name.lower()

        for card in self.card_data.values():
            card_name = card['name'].lower()
            if exact_match:
                if card_name == search_name:
                    results.append(card)
            else:
                if search_name in card_name:
                    results.append(card)

        return results

    def get_cards_by_set(self, set_code: str) -> list[Dict[str, Any]]:
        """
        Get all cards from a specific set.

        Args:
            set_code: Set code (e.g., 'blb', 'dmu', 'snc')

        Returns:
            List of card data dictionaries from the set
        """
        results = []
        search_set = set_code.lower()

        for card in self.card_data.values():
            if card['set_code'].lower() == search_set:
                results.append(card)

        return results

    def get_set_names(self) -> Set[str]:
        """
        Get all unique set names.

        Returns:
            Set of all set names in the database
        """
        return {card['set_name'] for card in self.card_data.values() if card['set_name']}

    def get_set_codes(self) -> Set[str]:
        """
        Get all unique set codes.

        Returns:
            Set of all set codes in the database
        """
        return {card['set_code'] for card in self.card_data.values() if card['set_code']}

    def get_artists(self) -> Set[str]:
        """
        Get all unique artist names.

        Returns:
            Set of all artist names in the database
        """
        return {card['artist'] for card in self.card_data.values() if card['artist'] != 'Unknown Artist'}

    def is_loaded(self) -> bool:
        """Check if data is successfully loaded."""
        return self.loaded

    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.

        Returns:
            Dictionary with statistics about the loaded data
        """
        if not self.loaded:
            return {'loaded': False, 'error': 'Data not loaded'}

        # Count by rarity
        rarity_counts = {}
        color_counts = {}
        type_counts = {}

        for card in self.card_data.values():
            # Rarity stats
            rarity = card['rarity']
            rarity_counts[rarity] = rarity_counts.get(rarity, 0) + 1

            # Color stats
            colors = card['colors']
            if not colors:
                color_counts['Colorless'] = color_counts.get('Colorless', 0) + 1
            else:
                color_key = ''.join(sorted(colors))
                color_counts[color_key] = color_counts.get(color_key, 0) + 1

            # Type stats (simplified)
            type_line = card['type_line'].lower()
            if 'creature' in type_line:
                type_counts['Creature'] = type_counts.get('Creature', 0) + 1
            elif 'instant' in type_line:
                type_counts['Instant'] = type_counts.get('Instant', 0) + 1
            elif 'sorcery' in type_line:
                type_counts['Sorcery'] = type_counts.get('Sorcery', 0) + 1
            elif 'enchantment' in type_line:
                type_counts['Enchantment'] = type_counts.get('Enchantment', 0) + 1
            elif 'artifact' in type_line:
                type_counts['Artifact'] = type_counts.get('Artifact', 0) + 1
            elif 'planeswalker' in type_line:
                type_counts['Planeswalker'] = type_counts.get('Planeswalker', 0) + 1
            elif 'land' in type_line:
                type_counts['Land'] = type_counts.get('Land', 0) + 1
            else:
                type_counts['Other'] = type_counts.get('Other', 0) + 1

        return {
            'loaded': True,
            'total_cards': len(self.card_data),
            'unique_sets': len(self.get_set_codes()),
            'unique_artists': len(self.get_artists()),
            'rarity_distribution': rarity_counts,
            'color_distribution': dict(sorted(color_counts.items(), key=lambda x: x[1], reverse=True)[:10]),
            'type_distribution': type_counts,
            'file_path': str(self.bulk_json_path),
            'file_exists': self.bulk_json_path.exists()
        }

    def search_cards(self, query: str, limit: int = 10) -> list[Dict[str, Any]]:
        """
        Search cards by name, type, or text.

        Args:
            query: Search query
            limit: Maximum number of results

        Returns:
            List of matching cards
        """
        query_lower = query.lower()
        results = []

        for card in self.card_data.values():
            # Search in name, type line, and oracle text
            searchable_text = f"{card['name']} {card['type_line']} {card['oracle_text']}".lower()

            if query_lower in searchable_text:
                results.append(card)

                if len(results) >= limit:
                    break

        return results


def test_scryfall_loader():
    """Test function for the Scryfall loader."""
    print("🧪 Testing Scryfall Loader")
    print("=" * 40)

    # Test with the default path
    loader = ScryfallLoader("data/scryfall/default_cards/normal/bulk.json")

    if not loader.is_loaded():
        print("❌ Failed to load Scryfall data")
        return

    # Print statistics
    stats = loader.get_stats()
    print(f"📊 Loaded {stats['total_cards']:,} cards")
    print(f"📚 From {stats['unique_sets']} unique sets")
    print(f"🎨 By {stats['unique_artists']} unique artists")

    print("\n🎯 Testing UUID lookup:")
    # Test some known UUIDs from the bulk.json sample
    test_uuids = [
        "0000419b-0bba-4488-8f7a-6194544ce91e",  # Forest from sample
        "0000579f-7b35-4ed3-b44c-db2a538066fe",  # Fury Sliver from sample
        "00006596-1166-4a79-8443-ca9f82e6db4e",  # Kor Outfitter from sample
    ]

    for uuid in test_uuids:
        card = loader.get_card_by_uuid(uuid)
        if card:
            print(f"✅ {card['name']} - {card['set_name']} [{card['set_code'].upper()}] by {card['artist']}")
        else:
            print(f"❌ UUID not found: {uuid}")

    print("\n🔍 Testing search:")
    lightning_cards = loader.search_cards("Lightning", limit=5)
    for card in lightning_cards:
        print(f"⚡ {card['name']} - {card['set_name']} [{card['set_code'].upper()}]")

    print("\n✅ Scryfall Loader test completed!")


if __name__ == "__main__":
    test_scryfall_loader()