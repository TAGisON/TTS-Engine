# Voice Onboarding Guide

## Overview

TTS-Engine supports few-shot custom voice enrollment using ECAPA-TDNN speaker embeddings. A single 30–120 second audio recording is sufficient to create a voice profile that captures speaker identity characteristics.

## Prerequisites

- TTS-Engine running (server or CLI mode)
- High-quality audio recording of the speaker
- Explicit consent from the speaker (mandatory)

## Audio Requirements

| Requirement | Specification |
|------------|---------------|
| Duration | 30–120 seconds of clean speech |
| Format | WAV, 16-bit, mono |
| Sample rate | 16kHz (will be resampled if different) |
| SNR | ≥ 20 dB (minimal background noise) |
| Content | Natural speech, varied intonation |

### Recording Tips

1. **Quiet environment** — SNR must be ≥20 dB; avoid AC, fans, traffic
2. **Consistent distance** — 15–30 cm from microphone
3. **Natural speech** — read diverse sentences, not monotone
4. **Language coverage** — include the primary language(s) the voice will synthesize
5. **Avoid** — whispers, shouting, music, multiple speakers

### Recommended Recording Script (Hindi)

```
1. "नमस्ते, मेरा नाम [Name] है और मैं [City] से हूँ।"
2. "आज मौसम बहुत अच्छा है, धूप खिली हुई है।"
3. "क्या आप मुझे बता सकते हैं कि नज़दीकी बस स्टॉप कहाँ है?"
4. "मुझे लगता है कि यह project बहुत interesting होगा।"
5. "कृपया अपना order confirm करने के लिए एक दबाएँ।"
```

## Enrollment Process

### Via CLI

```bash
# Step 1: Record audio (external tool)
# Ensure WAV, 16-bit, mono, 16kHz+

# Step 2: Enroll with consent
./bin/voicectl ingest \
  --name "speaker_name" \
  --audio /path/to/recording.wav \
  --consent-given

# Step 3: Verify enrollment
./bin/voicectl list

# Step 4: Calibrate quality (optional but recommended)
./bin/voicectl calibrate --voice-id <returned-id>
```

### Via API

```bash
# POST multipart form
curl -X POST http://localhost:8080/v1/voices/ingest \
  -F "audio=@recording.wav" \
  -F "name=speaker_name" \
  -F "consent=true" \
  -H "Authorization: Bearer <token>"
```

## What Happens During Enrollment

1. **Audio validation** — checks format, duration (30–120s), sample rate
2. **Resampling** — converts to 16kHz if necessary
3. **VAD trimming** — removes leading/trailing silence using energy-based voice activity detection
4. **Loudness normalization** — adjusts to target RMS for consistent embedding extraction
5. **SNR check** — rejects recordings with SNR < 20 dB
6. **Embedding extraction** — ECAPA-TDNN model produces 192-dimensional speaker vector
7. **Encryption** — embedding encrypted with AES-256-GCM before storage
8. **Storage** — saved to voice store with metadata (name, creation time, consent record)

## Using Enrolled Voices

Once enrolled, use the `voice_id` in synthesis requests:

```json
{
  "text": "Hello, this is a test",
  "voice_id": "uuid-returned-from-enrollment",
  "language": "en"
}
```

The voice embedding is injected into the TTS model's conditioning pathway to produce speech that matches the enrolled speaker's characteristics.

## Voice Quality Calibration

The calibration process synthesizes test sentences and asks for subjective quality ratings:

```bash
./bin/voicectl calibrate --voice-id <id>
```

Test sentences include:
1. English: "The quick brown fox jumps over the lazy dog"
2. Hindi: "नमस्ते, आज का मौसम बहुत अच्छा है"
3. Numbers: "Your order number is 12345"
4. Code-mixed: "Please अपना account verify करें"

Rate each on a 1–5 MOS scale:
- 5: Excellent — natural, clear, speaker-like
- 4: Good — minor artifacts, recognizable speaker
- 3: Fair — noticeable artifacts, somewhat speaker-like
- 2: Poor — significant distortion
- 1: Bad — unintelligible

## Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| "audio too short" | Recording < 30s | Re-record with more content |
| "low SNR" | Background noise > threshold | Re-record in quieter environment |
| "unsupported format" | Not WAV 16-bit | Convert: `ffmpeg -i input.mp3 -ar 16000 -ac 1 -sample_fmt s16 output.wav` |
| Voice sounds generic | Insufficient speaker variability | Re-record with more natural intonation |
| Consent error | Consent flag not set | Add `--consent-given` flag or `"consent": true` |
