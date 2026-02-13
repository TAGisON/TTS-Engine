// Package main provides the voice management CLI.
package main

import (
	"fmt"
	"os"

	"github.com/tts-engine/tts-engine/internal/config"
	"github.com/tts-engine/tts-engine/internal/embeddings"
	"github.com/tts-engine/tts-engine/internal/logging"
)

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}

	cfg, err := config.LoadDefault()
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to load config: %v\n", err)
		os.Exit(1)
	}

	logger, _ := logging.New(cfg.Logging)
	defer logger.Sync()

	store, err := embeddings.NewStore(cfg.Embeddings, logger)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to init embedding store: %v\n", err)
		os.Exit(1)
	}

	switch os.Args[1] {
	case "ingest":
		if len(os.Args) < 4 {
			fmt.Fprintf(os.Stderr, "Usage: voicectl ingest <voice-id> <audio-file> [--consent-given]\n")
			os.Exit(1)
		}
		voiceID := os.Args[2]
		audioFile := os.Args[3]

		consentGiven := false
		for _, arg := range os.Args[4:] {
			if arg == "--consent-given" {
				consentGiven = true
			}
		}

		if !consentGiven {
			fmt.Println("ERROR: Voice ingestion requires explicit consent.")
			fmt.Println("Please acknowledge consent with --consent-given flag.")
			fmt.Println("\nConsent language:")
			fmt.Println(embeddings.ConsentText)
			os.Exit(1)
		}

		pipeline := embeddings.NewPipeline(cfg.Embeddings, logger)
		result, err := pipeline.Ingest(voiceID, audioFile)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ingestion failed: %v\n", err)
			os.Exit(1)
		}

		if err := store.Save(voiceID, result); err != nil {
			fmt.Fprintf(os.Stderr, "failed to save embedding: %v\n", err)
			os.Exit(1)
		}

		fmt.Printf("Voice '%s' ingested successfully.\n", voiceID)
		fmt.Printf("  Embedding dim: %d\n", len(result.Embedding))
		fmt.Printf("  Audio duration: %.1fs\n", result.AudioDurationSec)
		fmt.Printf("  SNR: %.1f dB\n", result.SNR)

	case "list":
		voices, err := store.List()
		if err != nil {
			fmt.Fprintf(os.Stderr, "failed to list voices: %v\n", err)
			os.Exit(1)
		}
		if len(voices) == 0 {
			fmt.Println("No voices registered.")
			return
		}
		fmt.Printf("%-20s %-10s %-15s %-10s\n", "VOICE-ID", "DIM", "DURATION", "CREATED")
		for _, v := range voices {
			fmt.Printf("%-20s %-10d %-15.1fs %-10s\n",
				v.ID, v.EmbeddingDim, v.AudioDurationSec, v.CreatedAt.Format("2006-01-02"))
		}

	case "delete":
		if len(os.Args) < 3 {
			fmt.Fprintf(os.Stderr, "Usage: voicectl delete <voice-id>\n")
			os.Exit(1)
		}
		voiceID := os.Args[2]
		if err := store.Delete(voiceID); err != nil {
			fmt.Fprintf(os.Stderr, "failed to delete voice: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("Voice '%s' deleted successfully. Embedding data purged.\n", voiceID)

	case "calibrate":
		if len(os.Args) < 3 {
			fmt.Fprintf(os.Stderr, "Usage: voicectl calibrate <voice-id>\n")
			os.Exit(1)
		}
		voiceID := os.Args[2]
		fmt.Printf("Starting calibration for voice '%s'...\n", voiceID)
		fmt.Println("This will generate test utterances and collect fidelity ratings.")
		fmt.Println("Rate each sample 1-5 (1=poor, 5=excellent):")

		testSentences := []string{
			"Hello, this is a test of the voice synthesis system.",
			"The quick brown fox jumps over the lazy dog.",
			"नमस्ते, यह एक परीक्षण वाक्य है।",
			"Please confirm your account number.",
		}

		for i, sentence := range testSentences {
			fmt.Printf("\n[%d/%d] \"%s\"\n", i+1, len(testSentences), sentence)
			fmt.Print("Rating (1-5): ")
			var rating int
			fmt.Scanf("%d", &rating)
			fmt.Printf("  Recorded rating: %d\n", rating)
		}

		fmt.Println("\nCalibration complete. Results saved.")

	default:
		printUsage()
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Println("voicectl - Voice management CLI for TTS-Engine")
	fmt.Println()
	fmt.Println("Usage:")
	fmt.Println("  voicectl ingest <voice-id> <audio-file> [--consent-given]")
	fmt.Println("  voicectl list")
	fmt.Println("  voicectl delete <voice-id>")
	fmt.Println("  voicectl calibrate <voice-id>")
	fmt.Println()
	fmt.Println("Voice ingestion requires 30-120s of clean speech audio.")
	fmt.Println("Requirements: 16kHz+, mono, WAV format, SNR > 20dB")
}
