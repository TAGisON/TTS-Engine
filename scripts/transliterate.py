#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Transliteration service for Romanized text → native Indian scripts.

Provides a 3-tier transliteration pipeline:
  1. AI4Bharat IndicXlit (ML-based, best for informal Romanized text)
  2. Aksharamukha (rule-based, supports formal transliteration schemes)
  3. Builtin fallback (basic consonant/vowel mapping for Devanagari)

Supports all 14 Indian languages in the TTS-Engine:
    hi (Hindi), mr (Marathi), sa (Sanskrit), ne (Nepali) → Devanagari
    bn (Bengali), as (Assamese) → Bengali script
    gu (Gujarati) → Gujarati script
    pa (Punjabi) → Gurmukhi script
    ta (Tamil) → Tamil script
    te (Telugu) → Telugu script
    kn (Kannada) → Kannada script
    ml (Malayalam) → Malayalam script
    or (Odia) → Odia script
    ur (Urdu) → Urdu/Arabic script

Usage:
    echo "namaste kaise ho" | python transliterate.py --language hi
    python transliterate.py --language mr --text "namaskar kasa aahe"
    python transliterate.py --language bn --text "nomoshkar ki khobor"
    python transliterate.py --language ta --text "vanakkam eppadi irukkeenga"

Output (stdout JSON):
    {"status": "ok", "text": "नमस्ते कैसे हो", "method": "indicxlit", "confidence": 0.95}
"""
from __future__ import print_function

import argparse
import json
import sys
import time
import warnings

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


# ============================================================================
# Language → target script mapping
# ============================================================================

LANG_TO_SCRIPT = {
    "hi": "Devanagari",
    "mr": "Devanagari",
    "sa": "Devanagari",
    "ne": "Devanagari",
    "bn": "Bengali",
    "as": "Bengali",       # Assamese uses Bengali script with minor differences
    "gu": "Gujarati",
    "pa": "Gurmukhi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "or": "Oriya",          # Aksharamukha uses "Oriya" not "Odia"
    "ur": "Urdu",
}

# IndicXlit language codes (some differ from ISO 639-1)
INDICXLIT_LANG_MAP = {
    "hi": "hi", "mr": "mr", "bn": "bn", "gu": "gu",
    "pa": "pa", "ta": "ta", "te": "te", "kn": "kn",
    "ml": "ml", "or": "or", "as": "as", "ne": "ne",
    "sa": "sa", "ur": "ur",
}

LANG_ALIASES = {}
for code in LANG_TO_SCRIPT:
    LANG_ALIASES[code] = code
    LANG_ALIASES[f"{code}_IN"] = code
    LANG_ALIASES[f"{code}_PK"] = code
    LANG_ALIASES[f"{code}_NP"] = code
    LANG_ALIASES[code.upper()] = code


def normalize_lang(lang: str) -> str:
    lang = lang.strip().replace("-", "_")
    if lang in LANG_ALIASES:
        return LANG_ALIASES[lang]
    prefix = lang.split("_")[0].lower()
    if prefix in LANG_TO_SCRIPT:
        return prefix
    return lang


# ============================================================================
# Script detection
# ============================================================================

SCRIPT_RANGES = {
    "Devanagari":  (0x0900, 0x097F),
    "Bengali":     (0x0980, 0x09FF),
    "Gurmukhi":    (0x0A00, 0x0A7F),
    "Gujarati":    (0x0A80, 0x0AFF),
    "Odia":        (0x0B00, 0x0B7F),
    "Tamil":       (0x0B80, 0x0BFF),
    "Telugu":      (0x0C00, 0x0C7F),
    "Kannada":     (0x0C80, 0x0CFF),
    "Malayalam":   (0x0D00, 0x0D7F),
    "Arabic":      (0x0600, 0x06FF),
    "Latin":       (0x0041, 0x007A),
}


def detect_script(text: str) -> str:
    """Detect the dominant script in the given text."""
    counts = {}
    for ch in text:
        cp = ord(ch)
        for script, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[script] = counts.get(script, 0) + 1
                break

    if not counts:
        return "Latin"

    return max(counts, key=counts.get)


def needs_transliteration(text: str, language: str) -> bool:
    """Check if the text needs transliteration for the target language."""
    if language in ("en", "en_US", "en_GB", "en_IN"):
        return False  # English doesn't need transliteration

    target_script = LANG_TO_SCRIPT.get(language)
    if not target_script:
        return False

    detected = detect_script(text)

    # Latin input for a non-Latin target → transliteration needed
    if detected == "Latin" and target_script != "Latin":
        return True

    return False


# ============================================================================
# Tier 1: AI4Bharat IndicXlit (ML-based, highest quality)
# ============================================================================

def transliterate_indicxlit(text: str, language: str) -> tuple:
    """
    Transliterate using AI4Bharat IndicXlit.

    Returns (transliterated_text, confidence) or raises ImportError/Exception.
    """
    from ai4bharat.transliteration import XlitEngine

    xlit_lang = INDICXLIT_LANG_MAP.get(language, language)
    engine = XlitEngine(xlit_lang, beam_width=5)

    words = text.split()
    result_words = []
    total_confidence = 0.0

    for word in words:
        # Skip words that are already in target script or are numbers/punctuation
        if not word.strip() or not any(c.isalpha() for c in word):
            result_words.append(word)
            total_confidence += 1.0
            continue

        # Check if word is already in target script
        word_script = detect_script(word)
        target_script = LANG_TO_SCRIPT.get(language, "Devanagari")
        if word_script == target_script:
            result_words.append(word)
            total_confidence += 1.0
            continue

        try:
            transliterations = engine.translit_word(word, topk=3)
            if transliterations and xlit_lang in transliterations:
                candidates = transliterations[xlit_lang]
                if candidates:
                    result_words.append(candidates[0])
                    # Confidence based on number of candidates
                    total_confidence += 0.95 if len(candidates) == 1 else 0.85
                else:
                    result_words.append(word)
                    total_confidence += 0.3
            else:
                result_words.append(word)
                total_confidence += 0.3
        except Exception:
            result_words.append(word)
            total_confidence += 0.3

    avg_confidence = total_confidence / max(len(words), 1)
    return " ".join(result_words), avg_confidence


# ============================================================================
# Tier 2: Aksharamukha (rule-based, reliable for standard romanization)
# ============================================================================

def transliterate_aksharamukha(text: str, language: str) -> tuple:
    """
    Transliterate using Aksharamukha library.

    Supports IAST, ISO-15919, Harvard-Kyoto, and other standard schemes.
    Returns (transliterated_text, confidence).
    """
    from aksharamukha import transliterate as aksh

    target_script = LANG_TO_SCRIPT.get(language, "Devanagari")

    # Try multiple source schemes for best result
    schemes = ["IAST", "ISO15919", "HK"]  # Common romanization standards
    best_result = text
    best_confidence = 0.0

    for scheme in schemes:
        try:
            result = aksh.process(scheme, target_script, text)
            if result and result != text:
                # Check how much was actually converted
                target_chars = sum(1 for ch in result if _is_target_script(ch, target_script))
                total_chars = sum(1 for ch in result if ch.strip())
                confidence = target_chars / max(total_chars, 1)

                if confidence > best_confidence:
                    best_result = result
                    best_confidence = confidence
        except Exception:
            continue

    # If no standard scheme worked well, try autodetect
    if best_confidence < 0.5:
        try:
            result = aksh.process("RomanReadable", target_script, text)
            if result and result != text:
                target_chars = sum(1 for ch in result if _is_target_script(ch, target_script))
                total_chars = sum(1 for ch in result if ch.strip())
                confidence = target_chars / max(total_chars, 1)
                if confidence > best_confidence:
                    best_result = result
                    best_confidence = confidence
        except Exception:
            pass

    return best_result, max(best_confidence, 0.4)  # Minimum 0.4 for rule-based


def _is_target_script(ch, script_name):
    """Check if a character belongs to the target script."""
    cp = ord(ch)
    for name, (lo, hi) in SCRIPT_RANGES.items():
        if name == script_name and lo <= cp <= hi:
            return True
    # Map Aksharamukha script names to our ranges
    script_aliases = {"Oriya": "Odia", "Urdu": "Arabic"}
    aliased = script_aliases.get(script_name, script_name)
    if aliased != script_name:
        for name, (lo, hi) in SCRIPT_RANGES.items():
            if name == aliased and lo <= cp <= hi:
                return True
    return False


# ============================================================================
# Tier 3: Builtin fallback (basic Romanized → Devanagari mapping)
# ============================================================================

# Basic Roman → Devanagari consonant/vowel rules
_DEVANAGARI_VOWELS = {
    "a": "\u0905", "aa": "\u0906", "i": "\u0907", "ii": "\u0908",
    "ee": "\u0908", "u": "\u0909", "uu": "\u090A", "oo": "\u090A",
    "e": "\u090F", "ai": "\u0910", "o": "\u0913", "au": "\u0914",
    "ri": "\u090B",
}

_DEVANAGARI_CONSONANTS = {
    "k": "\u0915", "kh": "\u0916", "g": "\u0917", "gh": "\u0918",
    "ch": "\u091A", "chh": "\u091B", "j": "\u091C", "jh": "\u091D",
    "t": "\u0924", "th": "\u0925", "d": "\u0926", "dh": "\u0927",
    "n": "\u0928", "p": "\u092A", "ph": "\u092B", "f": "\u092B",
    "b": "\u092C", "bh": "\u092D", "m": "\u092E", "y": "\u092F",
    "r": "\u0930", "l": "\u0932", "v": "\u0935", "w": "\u0935",
    "sh": "\u0936", "s": "\u0938", "h": "\u0939",
    "ng": "\u0919", "ny": "\u091E",
    "tt": "\u091F", "tth": "\u0920", "dd": "\u0921", "ddh": "\u0922",
    "nn": "\u0923",
}

_DEVANAGARI_MATRA = {
    "a": "",  # implicit 'a' inherent vowel
    "aa": "\u093E", "i": "\u093F", "ii": "\u0940", "ee": "\u0940",
    "u": "\u0941", "uu": "\u0942", "oo": "\u0942",
    "e": "\u0947", "ai": "\u0948", "o": "\u094B", "au": "\u094C",
    "ri": "\u0943",
}


def transliterate_builtin(text: str, language: str) -> tuple:
    """
    Basic Romanized → Devanagari transliteration using hand-coded rules.
    Only supports Devanagari-based languages (hi, mr, sa, ne).
    For other scripts, returns original text unchanged.
    """
    target_script = LANG_TO_SCRIPT.get(language, "Devanagari")
    if target_script != "Devanagari":
        return text, 0.2

    words = text.lower().split()
    result_words = []

    for word in words:
        if not any(c.isalpha() for c in word):
            result_words.append(word)
            continue

        # Check if already Devanagari
        if detect_script(word) == "Devanagari":
            result_words.append(word)
            continue

        converted = _roman_to_devanagari(word)
        result_words.append(converted)

    return " ".join(result_words), 0.5


def _roman_to_devanagari(word: str) -> str:
    """Convert a single Romanized word to Devanagari."""
    result = []
    i = 0
    prev_was_consonant = False

    while i < len(word):
        matched = False

        # Try 3-char, 2-char, 1-char matches for consonants
        for length in (3, 2, 1):
            chunk = word[i:i + length]
            if chunk in _DEVANAGARI_CONSONANTS:
                if prev_was_consonant:
                    result.append("\u094D")  # Halant/virama
                result.append(_DEVANAGARI_CONSONANTS[chunk])
                i += length
                prev_was_consonant = True
                matched = True

                # Check for following vowel (matra)
                for vlen in (2, 1):
                    vowel = word[i:i + vlen]
                    if vowel in _DEVANAGARI_MATRA:
                        matra = _DEVANAGARI_MATRA[vowel]
                        if matra:
                            result.append(matra)
                        i += vlen
                        prev_was_consonant = False
                        break
                break

        if matched:
            continue

        # Try vowels (standalone, at word start or after another vowel)
        for vlen in (2, 1):
            vowel = word[i:i + vlen]
            if vowel in _DEVANAGARI_VOWELS:
                if prev_was_consonant:
                    # Already handled as matra above; this path means
                    # the vowel wasn't consumed, so it's standalone
                    pass
                result.append(_DEVANAGARI_VOWELS[vowel])
                i += vlen
                prev_was_consonant = False
                matched = True
                break

        if matched:
            continue

        # Non-alphabetic or unrecognized — pass through
        result.append(word[i])
        i += 1
        prev_was_consonant = False

    # Add implicit virama if word ends with a consonant (for proper rendering)
    # Actually, Devanagari has inherent 'a', so we don't add virama at end
    return "".join(result)


# ============================================================================
# Main transliteration pipeline
# ============================================================================

def transliterate(text: str, language: str) -> dict:
    """
    Three-tier transliteration pipeline.

    Returns dict with: text, method, confidence, original, language
    """
    lang = normalize_lang(language)

    # Check if transliteration is needed
    if not needs_transliteration(text, lang):
        return {
            "text": text,
            "method": "none",
            "confidence": 1.0,
            "original": text,
            "language": lang,
            "needed": False,
        }

    # Tier 1: IndicXlit (ML-based)
    try:
        result_text, confidence = transliterate_indicxlit(text, lang)
        if confidence > 0.5:
            return {
                "text": result_text,
                "method": "indicxlit",
                "confidence": round(confidence, 3),
                "original": text,
                "language": lang,
                "needed": True,
            }
    except ImportError:
        print("IndicXlit not available, trying Aksharamukha", file=sys.stderr)
    except Exception as e:
        print(f"IndicXlit error: {e}", file=sys.stderr)

    # Tier 2: Aksharamukha (rule-based)
    try:
        result_text, confidence = transliterate_aksharamukha(text, lang)
        if confidence > 0.3:
            return {
                "text": result_text,
                "method": "aksharamukha",
                "confidence": round(confidence, 3),
                "original": text,
                "language": lang,
                "needed": True,
            }
    except ImportError:
        print("Aksharamukha not available, using builtin", file=sys.stderr)
    except Exception as e:
        print(f"Aksharamukha error: {e}", file=sys.stderr)

    # Tier 3: Builtin (basic rules, Devanagari only)
    result_text, confidence = transliterate_builtin(text, lang)
    return {
        "text": result_text,
        "method": "builtin",
        "confidence": round(confidence, 3),
        "original": text,
        "language": lang,
        "needed": True,
    }


# ============================================================================
# CLI entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Transliterate Romanized text to native Indian scripts"
    )
    parser.add_argument("--language", "-l", required=True,
                        help="Target language (hi, mr, bn, gu, pa, ta, te, kn, ml, or, as, ur, sa, ne)")
    parser.add_argument("--text", "-t", default=None,
                        help="Text to transliterate (reads stdin if omitted)")
    parser.add_argument("--method", "-m", default="auto",
                        choices=["auto", "indicxlit", "aksharamukha", "builtin"],
                        help="Force a specific method (default: auto = best available)")
    parser.add_argument("--json", action="store_true", default=True,
                        help="Output as JSON (default)")
    parser.add_argument("--plain", action="store_true",
                        help="Output plain transliterated text only")

    args = parser.parse_args()

    # Get text
    text = args.text
    if text is None:
        if sys.stdin.isatty():
            print("Enter Romanized text (Ctrl+D to end):", file=sys.stderr)
        text = sys.stdin.read().strip()

    if not text:
        print(json.dumps({"status": "error", "error": "No input text"}), file=sys.stdout)
        sys.exit(1)

    lang = normalize_lang(args.language)
    if lang not in LANG_TO_SCRIPT:
        print(json.dumps({
            "status": "error",
            "error": f"Unsupported language: {args.language}. Supported: {list(LANG_TO_SCRIPT.keys())}"
        }), file=sys.stdout)
        sys.exit(1)

    start_time = time.time()

    # Force specific method if requested
    if args.method != "auto":
        if args.method == "indicxlit":
            try:
                result_text, conf = transliterate_indicxlit(text, lang)
                result = {"text": result_text, "method": "indicxlit", "confidence": round(conf, 3),
                          "original": text, "language": lang, "needed": True}
            except Exception as e:
                result = {"status": "error", "error": str(e)}
        elif args.method == "aksharamukha":
            try:
                result_text, conf = transliterate_aksharamukha(text, lang)
                result = {"text": result_text, "method": "aksharamukha", "confidence": round(conf, 3),
                          "original": text, "language": lang, "needed": True}
            except Exception as e:
                result = {"status": "error", "error": str(e)}
        elif args.method == "builtin":
            result_text, conf = transliterate_builtin(text, lang)
            result = {"text": result_text, "method": "builtin", "confidence": round(conf, 3),
                      "original": text, "language": lang, "needed": True}
        else:
            result = transliterate(text, lang)
    else:
        result = transliterate(text, lang)

    elapsed = time.time() - start_time
    result["status"] = result.get("status", "ok")
    result["elapsed_sec"] = round(elapsed, 4)

    if args.plain:
        print(result.get("text", text))
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
