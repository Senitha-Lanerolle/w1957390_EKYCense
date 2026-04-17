import os
import regex as re
import unicodedata
from typing import Set, Optional

class VectorNormalizer:
    """
    Forensic-aligned Normalizer for EKYCense Stage 1.
    Implements the N3_Aggressive strategy used during index Phase 6.
    """
    
    def __init__(self, dict_path: Optional[str] = None):
        # Default to the shared package directory if not provided
        if not dict_path:
            # Assume we are in src/preprocessing/ and packages/ is at root
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            dict_path = os.path.join(base_dir, "packages", "preprocessing", "dictionaries")
            
        self.titles: Set[str] = self._load_dict(dict_path, "titles_honorifics_train.txt")
        self.suffixes: Set[str] = self._load_dict(dict_path, "suffixes_train.txt")
        self.corp_designators: Set[str] = self._load_dict(dict_path, "corp_designators_train.txt")
        self.particles: Set[str] = self._load_dict(dict_path, "particles_train.txt")
        
    def _load_dict(self, path: str, filename: str) -> Set[str]:
        p = os.path.join(path, filename)
        if os.path.exists(p):
            with open(p, "r") as f:
                return {line.strip().upper() for line in f if line.strip()}
        return set()

    def normalize_like_index(self, text: str, is_org: bool = False, script_type: Optional[str] = "Latin") -> str:
        """
        The True N3_Aggressive recipe.
        1. NFC Normalization & Whitespace collapse.
        2. Suffix removal (Trailing).
        3. Title removal (Leading).
        4. Particle removal (Latin-aware).
        5. Aggressive punctuation stripping.
        6. Lowercasing.
        """
        if not text:
            return ""
            
        # 1. Basic Clean (NFC + Whitespace)
        t = unicodedata.normalize("NFC", text)
        t = re.sub(r'\s+', ' ', t).strip()
        
        # 2. Strip Suffixes (Trailing Only)
        words = t.split(" ")
        end_idx = len(words)
        while end_idx > 0:
            w = words[end_idx-1]
            norm_w = w.upper().replace(".", "")
            if norm_w in self.suffixes or w.upper() in self.suffixes:
                end_idx -= 1
            else:
                break
        t = " ".join(words[:end_idx])
        
        # 3. Strip leading Corp Designators if Org
        if is_org:
            words = t.split(" ")
            start_idx = 0
            while start_idx < len(words):
                w = words[start_idx]
                norm_w = w.upper().replace(".", "")
                if norm_w in self.corp_designators or w.upper() in self.corp_designators:
                    start_idx += 1
                else:
                    break
            t = " ".join(words[start_idx:])
            
            # Reclean trailing corp
            words = t.split(" ")
            end_idx = len(words)
            while end_idx > 0:
                w = words[end_idx-1]
                norm_w = w.upper().replace(".", "")
                if norm_w in self.corp_designators or w.upper() in self.corp_designators:
                    end_idx -= 1
                else:
                    break
            t = " ".join(words[:end_idx])

        # 4. Strip Titles (Leading Only)
        words = t.split(" ")
        start_idx = 0
        while start_idx < len(words):
            w = words[start_idx]
            norm_w = w.upper().replace(".", "")
            if norm_w in self.titles or w.upper() in self.titles:
                start_idx += 1
            else:
                break
        t = " ".join(words[start_idx:])
        
        # 5. Strip Particles (Latin-aware)
        is_latin = True
        if script_type and "Latin" not in script_type and script_type not in ["Common", "Inherited"]:
             is_latin = False
             
        if is_latin:
            words = t.split(" ")
            new_words = [w for w in words if w.upper() not in self.particles and w.lower() not in self.particles]
            t = " ".join(new_words)

        # 6. Aggressive Punctuation Strip
        t = re.sub(r'[^\w\s]', '', t)
        
        # 7. Final Norm (Lower)
        return re.sub(r'\s+', ' ', t).strip().lower()

# Singleton instance for runtime efficiency
_instance = None

def get_vector_normalizer() -> VectorNormalizer:
    global _instance
    if _instance is None:
        _instance = VectorNormalizer()
    return _instance

def normalize_for_vector_search(text: str, is_org: bool = False, script_type: str = "Latin") -> str:
    """Convenience wrapper for the global normalizer instance."""
    return get_vector_normalizer().normalize_like_index(text, is_org=is_org, script_type=script_type)
