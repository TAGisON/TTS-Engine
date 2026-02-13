# Quality Evaluation Guide

## Overview

This document describes how to evaluate TTS-Engine output quality using objective metrics (PESQ, STOI, SNR), subjective MOS proxy scoring, and comparative AB testing. Special attention is given to Indian language evaluation.

## Objective Metrics

### 1. PESQ (Perceptual Evaluation of Speech Quality)

PESQ (ITU-T P.862) compares synthesized speech against a reference signal. Scores range from 1.0 (bad) to 4.5 (excellent).

**Setup** (evaluation scripts use Python — NOT on the hot path):

```bash
pip install pesq numpy soundfile
```

**Script** — `scripts/eval_pesq.py`:

```python
#!/usr/bin/env python3
"""PESQ evaluation for TTS-Engine output."""
import sys
import numpy as np
import soundfile as sf
from pesq import pesq

def evaluate_pesq(reference_path: str, degraded_path: str, sr: int = 16000) -> float:
    ref, ref_sr = sf.read(reference_path)
    deg, deg_sr = sf.read(degraded_path)
    
    # Resample if needed
    if ref_sr != sr:
        from scipy.signal import resample
        ref = resample(ref, int(len(ref) * sr / ref_sr))
    if deg_sr != sr:
        from scipy.signal import resample
        deg = resample(deg, int(len(deg) * sr / deg_sr))
    
    # Align lengths
    min_len = min(len(ref), len(deg))
    ref = ref[:min_len]
    deg = deg[:min_len]
    
    score = pesq(sr, ref, deg, 'wb')  # wideband mode
    return score

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: eval_pesq.py <reference.wav> <degraded.wav>")
        sys.exit(1)
    
    score = evaluate_pesq(sys.argv[1], sys.argv[2])
    print(f"PESQ Score: {score:.3f}")
    print(f"Quality: {'Excellent' if score > 4.0 else 'Good' if score > 3.5 else 'Fair' if score > 3.0 else 'Poor'}")
```

### 2. STOI (Short-Time Objective Intelligibility)

STOI measures speech intelligibility. Scores range from 0.0 to 1.0.

**Script** — `scripts/eval_stoi.py`:

```python
#!/usr/bin/env python3
"""STOI evaluation for TTS-Engine output."""
import sys
import numpy as np
import soundfile as sf
from pystoi import stoi

def evaluate_stoi(reference_path: str, degraded_path: str, sr: int = 16000) -> float:
    ref, ref_sr = sf.read(reference_path)
    deg, deg_sr = sf.read(degraded_path)
    
    if ref_sr != sr:
        from scipy.signal import resample
        ref = resample(ref, int(len(ref) * sr / ref_sr))
    if deg_sr != sr:
        from scipy.signal import resample
        deg = resample(deg, int(len(deg) * sr / deg_sr))
    
    min_len = min(len(ref), len(deg))
    ref = ref[:min_len]
    deg = deg[:min_len]
    
    score = stoi(ref, deg, sr, extended=False)
    return score

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: eval_stoi.py <reference.wav> <degraded.wav>")
        sys.exit(1)
    
    score = evaluate_stoi(sys.argv[1], sys.argv[2])
    print(f"STOI Score: {score:.3f}")
    print(f"Intelligibility: {'Excellent' if score > 0.9 else 'Good' if score > 0.75 else 'Fair' if score > 0.6 else 'Poor'}")
```

### 3. SNR Measurement

```python
#!/usr/bin/env python3
"""SNR measurement for synthesized audio."""
import sys
import numpy as np
import soundfile as sf

def measure_snr(audio_path: str, frame_ms: int = 25) -> dict:
    audio, sr = sf.read(audio_path)
    frame_size = int(sr * frame_ms / 1000)
    
    energies = []
    for i in range(0, len(audio) - frame_size, frame_size):
        frame = audio[i:i + frame_size]
        energies.append(np.sum(frame ** 2) / frame_size)
    
    energies = np.array(energies)
    threshold = np.percentile(energies, 15)  # bottom 15% = noise
    
    noise_energy = np.mean(energies[energies <= threshold])
    signal_energy = np.mean(energies[energies > threshold])
    
    snr = 10 * np.log10(signal_energy / max(noise_energy, 1e-10))
    return {"snr_db": snr, "signal_rms": np.sqrt(signal_energy), "noise_rms": np.sqrt(noise_energy)}

if __name__ == "__main__":
    result = measure_snr(sys.argv[1])
    print(f"SNR: {result['snr_db']:.1f} dB")
```

## Subjective MOS Proxy

### Mean Opinion Score (MOS) Scale

| Score | Quality | Description |
|-------|---------|-------------|
| 5 | Excellent | Indistinguishable from natural speech |
| 4 | Good | Perceptible but not annoying artifacts |
| 3 | Fair | Slightly annoying artifacts |
| 2 | Poor | Annoying artifacts |
| 1 | Bad | Very annoying, unintelligible |

### MOS Proxy via UTMOS / DNSMOS

For automated MOS estimation without human raters:

```python
#!/usr/bin/env python3
"""Automated MOS proxy using signal features."""
import sys
import numpy as np
import soundfile as sf

def mos_proxy(audio_path: str) -> float:
    """Simple MOS proxy based on signal characteristics.
    NOT a replacement for human evaluation — use UTMOS/DNSMOS for production."""
    audio, sr = sf.read(audio_path)
    
    # Feature 1: RMS level (penalize too quiet or clipped)
    rms = np.sqrt(np.mean(audio ** 2))
    rms_score = min(1.0, rms / 0.05) if rms < 0.05 else max(0.5, 1.0 - (rms - 0.3) * 2)
    
    # Feature 2: Zero-crossing rate stability
    zcr = np.mean(np.abs(np.diff(np.sign(audio))) / 2)
    zcr_score = 1.0 - abs(zcr - 0.1) * 5  # Penalize very high/low ZCR
    zcr_score = max(0, min(1, zcr_score))
    
    # Feature 3: Spectral flatness (tonal vs noise)
    spectrum = np.abs(np.fft.rfft(audio[:min(len(audio), sr)]))
    geo_mean = np.exp(np.mean(np.log(spectrum + 1e-10)))
    arith_mean = np.mean(spectrum)
    flatness = geo_mean / (arith_mean + 1e-10)
    flatness_score = 1.0 - flatness  # Lower flatness = more tonal = better
    
    # Weighted combination
    mos = 1.0 + 4.0 * (0.4 * rms_score + 0.3 * zcr_score + 0.3 * flatness_score)
    return round(max(1.0, min(5.0, mos)), 2)

if __name__ == "__main__":
    score = mos_proxy(sys.argv[1])
    print(f"MOS Proxy: {score}")
```

## AB Test Plan for Indian Speakers

### Test Design

**Objective**: Compare TTS-Engine voice quality across Indian languages and code-mixed scenarios.

**Variables**:
- Independent: TTS engine (Piper vs eSpeak-ng fallback), language, voice enrollment quality
- Dependent: MOS score, intelligibility rating, naturalness rating
- Controlled: Playback device, listening environment, evaluator pool

### Evaluator Panel

| Requirement | Specification |
|------------|---------------|
| Panel size | ≥ 15 native speakers per language |
| Languages | Hindi, Bengali, Tamil, Telugu, Kannada |
| Demographics | Age 18-65, balanced gender |
| Listening device | Over-ear headphones, quiet room |
| Sessions | Max 30 minutes per session |

### Test Sentences

#### Hindi
```
1. "नमस्ते, आपका ऑर्डर नंबर 12345 है।"
2. "कृपया अपना OTP दर्ज करें, यह 5 मिनट में expire हो जाएगा।"
3. "आज दिल्ली का तापमान 35 डिग्री सेल्सियस है।"
4. "आपकी flight AI-302 समय पर है, gate B7 से boarding शुरू होगी।"
```

#### Code-Mixed (Hinglish)
```
1. "Please अपना account verify करने के लिए OTP enter करें।"
2. "Your payment of ₹500 successfully process हो गया है।"
3. "Next step में, आपको terms and conditions accept करना होगा।"
4. "Delivery boy 15 minutes में आपके location पर पहुँच जाएगा।"
```

#### Bengali
```
1. "নমস্কার, আপনার অর্ডার নম্বর 12345।"
2. "দয়া করে আপনার OTP লিখুন।"
```

#### Tamil
```
1. "வணக்கம், உங்கள் ஆர்டர் எண் 12345."
2. "தயவுசெய்து உங்கள் OTP ஐ உள்ளிடவும்."
```

### Test Protocol

1. **Randomize**: Present samples in random order, blind to engine type
2. **Rate**: Each sample rated on 5-point MOS scale for:
   - **Naturalness**: "How natural does the speech sound?"
   - **Intelligibility**: "How easy is it to understand?"
   - **Speaker similarity** (for enrolled voices): "Does it sound like the target speaker?"
3. **AB comparison**: Present pairs (A=Piper, B=eSpeak-ng) and ask preference
4. **Record**: Per-sample ratings, evaluator demographics, session metadata

### Scoring Matrix

| Metric | Target | Minimum Acceptable |
|--------|--------|-------------------|
| MOS (Hindi, Piper) | ≥ 3.8 | ≥ 3.0 |
| MOS (Hindi, eSpeak) | ≥ 2.0 | ≥ 1.5 |
| MOS (Code-mixed) | ≥ 3.5 | ≥ 2.8 |
| Intelligibility | ≥ 95% | ≥ 85% |
| Speaker similarity | ≥ 3.5 | ≥ 3.0 |
| AB preference (Piper vs eSpeak) | ≥ 80% Piper | ≥ 70% Piper |

### Reporting

Results reported as:
```json
{
  "test_id": "ab-test-2024-01",
  "date": "2024-01-20",
  "evaluators": 15,
  "results": {
    "hindi": {"mos_mean": 3.9, "mos_ci95": [3.7, 4.1], "intelligibility": 0.97},
    "hinglish": {"mos_mean": 3.6, "mos_ci95": [3.4, 3.8], "intelligibility": 0.93},
    "bengali": {"mos_mean": 3.7, "mos_ci95": [3.5, 3.9], "intelligibility": 0.95}
  },
  "ab_preference": {"piper": 0.85, "espeak": 0.12, "no_preference": 0.03}
}
```

## Continuous Quality Monitoring

### Automated Quality Gate (CI)

```yaml
# In CI pipeline:
- name: Quality gate
  run: |
    # Synthesize test sentences
    curl -X POST http://localhost:8080/v1/synthesize \
      -d '{"text": "test sentence", "language": "hi"}' \
      --output test.wav
    
    # Check SNR
    python scripts/eval_snr.py test.wav
    
    # Check file validity
    python -c "import soundfile; d,s = soundfile.read('test.wav'); assert len(d) > 0; assert s == 8000"
```

### Production Quality Dashboards

Track in Grafana:
- Mean synthesis latency by language
- Audio duration distribution
- Error rate by language/voice
- Model inference time percentiles
