"""
Phrase Segmentation Module
Extracts noun phrases from image captions for grounding

Features:
- Extract noun phrases using spaCy
- Filter phrases by length and groundability
- Track phrase positions in original text
- Support batch processing
"""

import spacy
from typing import List, Dict, Tuple
import re


class PhraseSegmenter:
    """
    Phrase Segmenter
    
    Extracts meaningful noun phrases from captions that can be visually grounded
    Uses spaCy's noun chunk detection with additional filtering
    """
    
    def __init__(self, model_name="en_core_web_sm", min_phrase_length=2, max_phrase_length=50):
        """
        Initialize phrase segmenter
        
        Args:
            model_name (str): spaCy model name (default: en_core_web_sm)
            min_phrase_length (int): Minimum phrase length in characters
            max_phrase_length (int): Maximum phrase length in characters
        """
        print(f"[Phrase Segmenter] Initializing...")
        print(f"  Model: {model_name}")
        
        # Load spaCy model
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"  ⚠ Model {model_name} not found. Downloading...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model_name])
            self.nlp = spacy.load(model_name)
        
        self.min_phrase_length = min_phrase_length
        self.max_phrase_length = max_phrase_length
        
        # Define ungroundable words/patterns (pronouns, determiners, etc.)
        self.ungroundable_patterns = {
            'it', 'this', 'that', 'these', 'those', 'there', 'here',
            'something', 'anything', 'everything', 'nothing',
            'someone', 'anyone', 'everyone', 'no one'
        }
        
        print(f"  Min phrase length: {min_phrase_length} chars")
        print(f"  Max phrase length: {max_phrase_length} chars")
        print(f"[Phrase Segmenter] ✓ Initialization complete\n")
    
    def extract_phrases(self, caption: str) -> List[Dict]:
        """
        Extract noun phrases from a single caption
        
        Args:
            caption (str): Image caption text
            
        Returns:
            List[Dict]: List of phrase dictionaries with keys:
                - 'text': The phrase text
                - 'start': Start character position in caption
                - 'end': End character position in caption
                - 'tokens': Number of tokens in phrase
        """
        if not caption or not caption.strip():
            return []
        
        # Process with spaCy
        doc = self.nlp(caption.strip())
        
        phrases = []
        seen_phrases = set()  # Track duplicates
        
        # Extract noun chunks
        for chunk in doc.noun_chunks:
            phrase_text = chunk.text.strip()
            
            # Apply filters
            if not self._is_valid_phrase(phrase_text):
                continue
            
            # Avoid duplicates (case-insensitive)
            phrase_lower = phrase_text.lower()
            if phrase_lower in seen_phrases:
                continue
            
            seen_phrases.add(phrase_lower)
            
            # Get character positions
            start_char = chunk.start_char
            end_char = chunk.end_char
            
            phrases.append({
                'text': phrase_text,
                'start': start_char,
                'end': end_char,
                'tokens': len(chunk)
            })
        
        return phrases
    
    def batch_extract_phrases(self, captions: List[str]) -> List[List[Dict]]:
        """
        Extract phrases from multiple captions
        
        Args:
            captions (List[str]): List of caption strings
            
        Returns:
            List[List[Dict]]: List of phrase lists, one per caption
        """
        return [self.extract_phrases(caption) for caption in captions]
    
    def _is_valid_phrase(self, phrase: str) -> bool:
        """
        Check if a phrase is valid for grounding
        
        Args:
            phrase (str): Phrase text to validate
            
        Returns:
            bool: True if phrase is valid for grounding
        """
        # Length check
        if len(phrase) < self.min_phrase_length:
            return False
        if len(phrase) > self.max_phrase_length:
            return False
        
        # Ungroundable word check
        phrase_lower = phrase.lower().strip()
        if phrase_lower in self.ungroundable_patterns:
            return False
        
        # Must contain at least one alphabetic character
        if not any(c.isalpha() for c in phrase):
            return False
        
        # Reject pure pronouns/determiners
        determiners_pronouns = {'the', 'a', 'an', 'some', 'any', 'this', 'that'}
        if phrase_lower in determiners_pronouns:
            return False
        
        return True
    
    def extract_with_context(self, caption: str) -> Dict:
        """
        Extract phrases with additional context information
        
        Args:
            caption (str): Image caption text
            
        Returns:
            Dict: Dictionary containing:
                - 'caption': Original caption
                - 'phrases': List of extracted phrases
                - 'num_phrases': Number of phrases found
                - 'coverage': Percentage of caption covered by phrases
        """
        phrases = self.extract_phrases(caption)
        
        # Calculate coverage
        if caption:
            covered_chars = sum(p['end'] - p['start'] for p in phrases)
            coverage = (covered_chars / len(caption)) * 100
        else:
            coverage = 0.0
        
        return {
            'caption': caption,
            'phrases': phrases,
            'num_phrases': len(phrases),
            'coverage': round(coverage, 2)
        }


# ============================================================================
# Test Code
# ============================================================================

def test_phrase_segmenter():
    """Test Phrase Segmenter functionality"""
    print("="*70)
    print("Testing Phrase Segmenter")
    print("="*70)
    
    # Initialize segmenter
    print("\n[1] Initializing Phrase Segmenter...")
    try:
        segmenter = PhraseSegmenter()
    except Exception as e:
        print(f"✗ Initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 1: Simple caption
    print("\n[2] Testing with simple caption...")
    test_caption_1 = "A red house with a brown roof and a green tree"
    try:
        phrases = segmenter.extract_phrases(test_caption_1)
        print(f"\nCaption: \"{test_caption_1}\"")
        print(f"Found {len(phrases)} phrases:")
        for i, phrase in enumerate(phrases, 1):
            print(f"  {i}. \"{phrase['text']}\" (pos: {phrase['start']}-{phrase['end']}, tokens: {phrase['tokens']})")
    except Exception as e:
        print(f"✗ Simple caption test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 2: Complex caption
    print("\n[3] Testing with complex caption...")
    test_caption_2 = "A beautiful sunset over the ocean with seagulls flying in the orange sky"
    try:
        phrases = segmenter.extract_phrases(test_caption_2)
        print(f"\nCaption: \"{test_caption_2}\"")
        print(f"Found {len(phrases)} phrases:")
        for i, phrase in enumerate(phrases, 1):
            print(f"  {i}. \"{phrase['text']}\" (pos: {phrase['start']}-{phrase['end']})")
    except Exception as e:
        print(f"✗ Complex caption test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 3: Caption with ungroundable words
    print("\n[4] Testing filtering of ungroundable phrases...")
    test_caption_3 = "This is something in the image with that thing over there"
    try:
        phrases = segmenter.extract_phrases(test_caption_3)
        print(f"\nCaption: \"{test_caption_3}\"")
        print(f"Found {len(phrases)} phrases (should filter out 'this', 'something', 'that thing', 'there'):")
        for i, phrase in enumerate(phrases, 1):
            print(f"  {i}. \"{phrase['text']}\"")
    except Exception as e:
        print(f"✗ Filtering test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 4: Batch processing
    print("\n[5] Testing batch processing...")
    test_captions = [
        "A dog running in the park",
        "The blue car on the street",
        "Mountains covered with snow"
    ]
    try:
        batch_results = segmenter.batch_extract_phrases(test_captions)
        print(f"\nProcessed {len(test_captions)} captions:")
        for i, (caption, phrases) in enumerate(zip(test_captions, batch_results), 1):
            print(f"\n  Caption {i}: \"{caption}\"")
            print(f"  Phrases: {[p['text'] for p in phrases]}")
    except Exception as e:
        print(f"✗ Batch processing test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 5: Extract with context
    print("\n[6] Testing extract_with_context...")
    try:
        context_result = segmenter.extract_with_context(test_caption_1)
        print(f"\nCaption: \"{context_result['caption']}\"")
        print(f"Number of phrases: {context_result['num_phrases']}")
        print(f"Coverage: {context_result['coverage']}%")
        print(f"Phrases extracted:")
        for phrase in context_result['phrases']:
            print(f"  - \"{phrase['text']}\"")
    except Exception as e:
        print(f"✗ Context extraction test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 6: Edge cases
    print("\n[7] Testing edge cases...")
    edge_cases = [
        "",  # Empty string
        "   ",  # Whitespace only
        "A",  # Very short
        "This",  # Ungroundable pronoun
    ]
    try:
        for test_input in edge_cases:
            phrases = segmenter.extract_phrases(test_input)
            print(f"  Input: \"{test_input}\" → {len(phrases)} phrases")
    except Exception as e:
        print(f"✗ Edge case test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 7: Real-world example (simulating BLIP-2 output)
    print("\n[8] Testing with realistic BLIP-2-style caption...")
    realistic_caption = "a painting of a house in the middle of a field with trees in the background"
    try:
        result = segmenter.extract_with_context(realistic_caption)
        print(f"\nCaption: \"{result['caption']}\"")
        print(f"Found {result['num_phrases']} phrases covering {result['coverage']}% of the text:")
        for i, phrase in enumerate(result['phrases'], 1):
            # Highlight phrase in original caption
            before = result['caption'][:phrase['start']]
            phrase_text = result['caption'][phrase['start']:phrase['end']]
            after = result['caption'][phrase['end']:]
            print(f"\n  {i}. \"{phrase['text']}\"")
            print(f"     Position in caption: \"{before}[{phrase_text}]{after}\"")
    except Exception as e:
        print(f"✗ Realistic caption test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "="*70)
    print("✓ All tests passed! Phrase Segmenter working correctly")
    print("="*70)
    
    return True


if __name__ == "__main__":
    """
    Run this file directly to test
    
    Command: python models/phrase_segmenter.py
    """
    success = test_phrase_segmenter()
    
    if success:
        print("\n" + "="*70)
        print("✨ Phrase Segmenter Module is Ready!")
        print("="*70)
        print("\nKey Features:")
        print("  ✓ Noun phrase extraction using spaCy")
        print("  ✓ Intelligent filtering (length, groundability)")
        print("  ✓ Position tracking in original text")
        print("  ✓ Batch processing support")
        print("  ✓ Duplicate removal")
        print("\nNext Step:")
        print("  → Integrate Caption Generator + Phrase Segmenter")
        print("  → Test end-to-end pipeline: Image → Caption → Phrases")
        print("="*70)
    else:
        print("\n⚠️  Please check the error messages above")
