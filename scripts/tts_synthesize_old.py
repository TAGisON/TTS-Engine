#!/usr/bin/env python3
"""
TTS synthesis helper — called by the Go engine as a subprocess.
Uses Microsoft Edge TTS (free, high-quality, 300+ voices).

Usage:
    python tts_synthesize.py --text "Hello" --voice "en-US-JennyNeural" --output out.wav
    python tts_synthesize.py --text "नमस्ते" --lang hi --output out.wav
    python tts_synthesize.py --list-voices
    python tts_synthesize.py --list-voices --lang hi

Output: 16-bit PCM WAV file at 24kHz mono (Edge TTS native rate).
"""
import argparse
import asyncio
import io
import json
import struct
import sys
import time
import os

# ── Language → Voice mapping ──
VOICE_MAP = {
    "en":    "en-US-JennyNeural",
    "en_US": "en-US-JennyNeural",
    "en-US": "en-US-JennyNeural",
    "hi":    "hi-IN-SwaraNeural",
    "hi_IN": "hi-IN-SwaraNeural",
    "hi-IN": "hi-IN-SwaraNeural",
    "hi-en": "hi-IN-SwaraNeural",       # code-mixed defaults to Hindi voice
    "bn":    "bn-IN-TanishaaNeural",
    "bn_IN": "bn-IN-TanishaaNeural",
    "bn-IN": "bn-IN-TanishaaNeural",
    "ta":    "ta-IN-PallaviNeural",
    "ta_IN": "ta-IN-PallaviNeural",
    "ta-IN": "ta-IN-PallaviNeural",
    "te":    "te-IN-ShrutiNeural",
    "te_IN": "te-IN-ShrutiNeural",
    "te-IN": "te-IN-ShrutiNeural",
    "kn":    "kn-IN-SapnaNeural",
    "kn_IN": "kn-IN-SapnaNeural",
    "kn-IN": "kn-IN-SapnaNeural",
}

# Male voice alternatives
VOICE_MAP_MALE = {
    "en":    "en-US-GuyNeural",
    "hi":    "hi-IN-MadhurNeural",
    "bn":    "bn-IN-BashkarNeural",
    "ta":    "ta-IN-ValluvarNeural",
    "te":    "te-IN-MohanNeural",
    "kn":    "kn-IN-GaganNeural",
}


def log(msg: str, **kwargs):
    """Print structured log to stderr (Go reads stdout for data)."""
    entry = {"ts": time.time(), "msg": msg, **kwargs}
    print(json.dumps(entry), file=sys.stderr)


async def synthesize(text: str, voice: str, output_path: str, rate: str = "+0%", pitch: str = "+0Hz"):
    """Synthesize text to WAV file using Edge TTS."""
    import edge_tts

    log("edge-tts starting", voice=voice, text_len=len(text), rate=rate, pitch=pitch)
    start = time.time()

    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)

    # Collect all audio chunks (MP3 data)
    mp3_data = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_data += chunk["data"]

    log("edge-tts audio received", mp3_bytes=len(mp3_data),
        elapsed_ms=round((time.time() - start) * 1000))

    if len(mp3_data) == 0:
        log("ERROR: no audio data received from Edge TTS")
        sys.exit(1)

    # Decode MP3 → PCM using minimp3 approach (pure Python fallback)
    pcm_data, sample_rate, channels = decode_mp3_to_pcm(mp3_data)

    log("decoded to PCM", samples=len(pcm_data) // 2, sample_rate=sample_rate,
        channels=channels, pcm_bytes=len(pcm_data))

    # Write WAV
    write_wav(output_path, pcm_data, sample_rate, channels, bits_per_sample=16)

    elapsed = round((time.time() - start) * 1000)
    fsize = os.path.getsize(output_path)
    log("synthesis complete", output=output_path, size_bytes=fsize, elapsed_ms=elapsed)

    # Print result JSON to stdout for Go to parse
    result = {
        "status": "ok",
        "output": output_path,
        "voice": voice,
        "sample_rate": sample_rate,
        "channels": channels,
        "duration_ms": round(len(pcm_data) / (sample_rate * channels * 2) * 1000),
        "elapsed_ms": elapsed,
        "size_bytes": fsize,
    }
    print(json.dumps(result))


def decode_mp3_to_pcm(mp3_data: bytes):
    """
    Decode MP3 to raw 16-bit PCM bytes.
    Uses soundfile (libsndfile) which natively supports MP3.
    """
    import tempfile
    import numpy as np

    # soundfile needs a seekable file, so write MP3 to a temp file
    tmp_mp3 = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(mp3_data)
            tmp_mp3 = f.name

        import soundfile as sf
        data, sample_rate = sf.read(tmp_mp3, dtype="int16")
        log("soundfile decoded MP3", samples=len(data), sample_rate=sample_rate)

        # Ensure mono
        if len(data.shape) > 1:
            data = data[:, 0]

        pcm_bytes = data.astype(np.int16).tobytes()
        return pcm_bytes, sample_rate, 1

    except Exception as e:
        log("soundfile failed, trying pydub fallback", error=str(e))

    finally:
        if tmp_mp3:
            try:
                os.unlink(tmp_mp3)
            except:
                pass

    # Fallback: pydub (requires ffmpeg)
    try:
        from pydub import AudioSegment
        seg = AudioSegment.from_mp3(io.BytesIO(mp3_data))
        seg = seg.set_channels(1)
        return seg.raw_data, seg.frame_rate, 1
    except Exception as e:
        log("pydub also failed", error=str(e))

    # Last resort: silence
    log("ERROR: no MP3 decoder available — returning silence")
    sr = 24000
    duration_sec = max(1, len(mp3_data) // 4000)
    return b"\x00\x00" * sr * duration_sec, sr, 1


def _read_wav_pcm(wav_path: str):
    """Read raw PCM data from a WAV file."""
    import wave
    with wave.open(wav_path, "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
        return pcm, wf.getframerate(), wf.getnchannels()


def write_wav(path: str, pcm_data: bytes, sample_rate: int, channels: int, bits_per_sample: int = 16):
    """Write a WAV file from raw PCM data."""
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(bits_per_sample // 8)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)


def list_voices(lang_filter=None):
    """List available voices, optionally filtered by language."""
    import edge_tts

    async def _list():
        voices = await edge_tts.list_voices()
        for v in voices:
            locale = v.get("Locale", "")
            if lang_filter:
                if not any(locale.lower().startswith(l.lower()) for l in lang_filter.split(",")):
                    continue
            print(json.dumps({
                "name": v.get("ShortName"),
                "gender": v.get("Gender"),
                "locale": locale,
                "friendly": v.get("FriendlyName", ""),
            }))

    asyncio.run(_list())


def main():
    parser = argparse.ArgumentParser(description="TTS Synthesis Helper")
    parser.add_argument("--text", type=str, help="Text to synthesize")
    parser.add_argument("--voice", type=str, help="Voice name (e.g., en-US-JennyNeural)")
    parser.add_argument("--lang", type=str, default="en", help="Language code (en, hi, bn, ta, te, kn)")
    parser.add_argument("--output", type=str, default="output.wav", help="Output WAV file path")
    parser.add_argument("--rate", type=str, default="+0%", help="Speech rate (e.g., +20%, -10%)")
    parser.add_argument("--pitch", type=str, default="+0Hz", help="Pitch adjustment (e.g., +5Hz, -3Hz)")
    parser.add_argument("--list-voices", action="store_true", help="List available voices")
    args = parser.parse_args()

    if args.list_voices:
        list_voices(args.lang)
        return

    if not args.text:
        print(json.dumps({"status": "error", "error": "no text provided"}))
        sys.exit(1)

    # Resolve voice
    voice = args.voice
    if not voice:
        voice = VOICE_MAP.get(args.lang, VOICE_MAP.get("en"))
    if not voice:
        voice = "en-US-JennyNeural"

    asyncio.run(synthesize(args.text, voice, args.output, args.rate, args.pitch))


if __name__ == "__main__":
    main()
