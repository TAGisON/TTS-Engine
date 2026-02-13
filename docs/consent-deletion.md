# Consent & Data Deletion Flows

## Overview

Voice biometric data (speaker embeddings) is classified as sensitive personal data. TTS-Engine implements mandatory consent collection before enrollment and provides complete data deletion capabilities.

## Legal Framework

Voice embeddings may fall under:
- **GDPR** (EU) — biometric data under Article 9
- **DPDP Act** (India) — sensitive personal data
- **BIPA** (Illinois, US) — biometric identifiers

This system implements controls suitable for compliance with these frameworks but is **not a substitute for legal counsel**.

## Consent Flow

### Collection

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│   Speaker    │────>│ Consent Form │────>│  Enrollment  │
│   Records    │     │  (mandatory) │     │   Pipeline   │
│   Audio      │     │              │     │              │
└─────────────┘     └──────┬───────┘     └──────┬───────┘
                           │                     │
                    Consent Text              Embedding
                    Displayed &               Extracted &
                    Acknowledged              Encrypted
                           │                     │
                           ▼                     ▼
                    ┌──────────────┐     ┌──────────────┐
                    │ Consent Log  │     │ Voice Store  │
                    │ (immutable)  │     │ (AES-256)    │
                    └──────────────┘     └──────────────┘
```

### Consent Text (Displayed to Speaker)

> **Voice Data Consent**
>
> By providing this voice recording, you consent to:
> 1. Extraction and storage of a mathematical representation (embedding) of your voice characteristics.
> 2. Use of this embedding to synthesize speech in your voice likeness for the purposes disclosed to you.
> 3. Encrypted storage of the embedding using AES-256-GCM encryption.
>
> You retain the right to:
> - Request deletion of your voice data at any time.
> - Receive confirmation of deletion within 30 days.
> - Obtain a copy of your stored embedding data.
>
> This voice data will NOT be:
> - Shared with third parties without separate consent.
> - Used for speaker identification/verification.
> - Stored in unencrypted form.

### CLI Consent Flow

```bash
$ ./bin/voicectl ingest --name "speaker1" --audio recording.wav

╔══════════════════════════════════════════════╗
║            VOICE DATA CONSENT                ║
╠══════════════════════════════════════════════╣
║ By providing this voice recording, you       ║
║ consent to extraction and storage of a       ║
║ mathematical representation (embedding)      ║
║ of your voice characteristics...             ║
║                                              ║
║ Full consent text displayed above.           ║
╚══════════════════════════════════════════════╝

Do you explicitly consent? [y/N]: y
Speaker has given explicit consent? [y/N]: y

✓ Consent recorded
✓ Processing audio...
✓ Voice enrolled: voice-id-uuid-here
```

### API Consent Flow

```bash
# Enrollment requires explicit consent field
curl -X POST http://localhost:8080/v1/voices/ingest \
  -F "audio=@recording.wav" \
  -F "name=speaker1" \
  -F "consent=true" \
  -F "consent_timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  -H "Authorization: Bearer <token>"

# Returns 400 if consent=false or missing
# {"error": "explicit consent required for voice enrollment"}
```

### Consent Record Schema

```json
{
  "voice_id": "uuid",
  "speaker_name": "speaker1",
  "consent_given": true,
  "consent_timestamp": "2024-01-15T10:30:00Z",
  "consent_version": "1.0",
  "consent_text_hash": "sha256:abc123...",
  "enrollment_source": "cli|api",
  "ip_address": "redacted",
  "operator_id": "jwt-subject"
}
```

## Data Deletion Flow

### Right to Deletion (Erasure)

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Deletion    │────>│  Verify      │────>│  Delete      │
│  Request     │     │  Identity    │     │  Embedding   │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                                           ┌──────▼───────┐
                                           │  Verify      │
                                           │  Deletion    │
                                           └──────┬───────┘
                                                  │
                                           ┌──────▼───────┐
                                           │  Deletion    │
                                           │  Certificate │
                                           └──────────────┘
```

### Via CLI

```bash
# Delete a voice
./bin/voicectl delete --voice-id <uuid>

# Confirm deletion
Are you sure you want to permanently delete voice 'speaker1' (uuid)?
This action cannot be undone. [y/N]: y

✓ Voice embedding deleted
✓ Consent record marked as deleted
✓ Deletion certificate generated
```

### Via API

```bash
# Request deletion
curl -X DELETE http://localhost:8080/v1/voices/<voice-id> \
  -H "Authorization: Bearer <token>"

# Response
{
  "status": "deleted",
  "voice_id": "uuid",
  "deleted_at": "2024-01-20T14:00:00Z",
  "deletion_certificate": "cert-uuid"
}
```

### What Gets Deleted

| Data | Action | Timing |
|------|--------|--------|
| Voice embedding (encrypted) | Permanently deleted | Immediate |
| In-memory cache entry | Evicted | Immediate |
| Metadata (name, timestamps) | Anonymized | Immediate |
| Consent record | Marked deleted, retained for audit | Retained 7 years |
| Original audio recording | **Never stored** by the system | N/A |
| Synthesized audio outputs | Not tracked; caller's responsibility | N/A |

### Deletion Verification

After deletion, attempting to use the voice ID returns:

```json
{
  "error": "voice not found",
  "voice_id": "uuid"
}
```

The embedding file is overwritten with zeros before deletion to prevent forensic recovery.

## Data Access Request

Users can request a copy of their stored data:

```bash
# Export voice data
curl http://localhost:8080/v1/voices/<voice-id> \
  -H "Authorization: Bearer <token>"

# Returns
{
  "voice_id": "uuid",
  "name": "speaker1",
  "created_at": "2024-01-15T10:30:00Z",
  "embedding_dimension": 192,
  "consent_record": { ... },
  "note": "Raw embedding not exported for security. Available upon verified identity request."
}
```

## Security Controls

| Control | Implementation |
|---------|---------------|
| Encryption at rest | AES-256-GCM per embedding |
| Encryption in transit | TLS 1.3 |
| Access control | JWT bearer tokens |
| Key management | Encryption key from environment variable |
| Audit logging | All enrollment/deletion events logged with timestamps |
| Data minimization | Only 192-dim embedding stored, not raw audio |
| Retention | No automatic retention period; deleted on request |

## Audit Log Format

```json
{
  "timestamp": "2024-01-15T10:30:00Z",
  "event": "voice_enrolled|voice_deleted|voice_accessed|consent_given",
  "voice_id": "uuid",
  "operator": "jwt-subject",
  "source": "cli|api",
  "details": {}
}
```
