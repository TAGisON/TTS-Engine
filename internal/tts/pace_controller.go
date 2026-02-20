// Package tts — pace_controller.go manages speech speed normalization.
// Converts user-facing speed values (0.25x - 4.0x) into backend-specific parameters:
//   Piper: length_scale (inverse of speed)
//   eSpeak: words-per-minute
//   AI4Bharat: duration_scale
//   MMS: speed parameter in Python script
package tts

import (
	"math"
)

// PaceController normalizes and validates speed parameters.
type PaceController struct {
	MinSpeed     float64
	MaxSpeed     float64
	DefaultSpeed float64
}

// PacePreset represents a named speed preset.
type PacePreset struct {
	Name  string  `json:"name"`
	Speed float64 `json:"speed"`
	Label string  `json:"label"`
}

// DefaultPaceController creates a pace controller with standard bounds.
func DefaultPaceController() *PaceController {
	return &PaceController{
		MinSpeed:     0.25,
		MaxSpeed:     4.0,
		DefaultSpeed: 1.0,
	}
}

// PacePresets returns the available speed presets for UI display.
func PacePresets() []PacePreset {
	return []PacePreset{
		{Name: "very_slow", Speed: 0.5, Label: "Very Slow (0.5x)"},
		{Name: "slow", Speed: 0.75, Label: "Slow (0.75x)"},
		{Name: "normal", Speed: 1.0, Label: "Normal (1.0x)"},
		{Name: "fast", Speed: 1.25, Label: "Fast (1.25x)"},
		{Name: "very_fast", Speed: 1.5, Label: "Very Fast (1.5x)"},
		{Name: "double", Speed: 2.0, Label: "Double (2.0x)"},
	}
}

// Normalize clamps speed to valid range and returns the normalized value.
func (pc *PaceController) Normalize(speed float64) float64 {
	if speed <= 0 {
		return pc.DefaultSpeed
	}
	return math.Max(pc.MinSpeed, math.Min(pc.MaxSpeed, speed))
}

// ToPiperLengthScale converts user speed to Piper's length_scale parameter.
// length_scale is inversely proportional to speed: higher length_scale = slower speech.
func (pc *PaceController) ToPiperLengthScale(speed float64) float64 {
	speed = pc.Normalize(speed)
	return 1.0 / speed
}

// ToESpeakWPM converts user speed to eSpeak words-per-minute.
// Default eSpeak rate is ~175 WPM.
func (pc *PaceController) ToESpeakWPM(speed float64) int {
	speed = pc.Normalize(speed)
	wpm := int(175 * speed)
	// eSpeak allows 80-450 WPM
	if wpm < 80 {
		wpm = 80
	}
	if wpm > 450 {
		wpm = 450
	}
	return wpm
}

// ToIndicDurationScale converts user speed to AI4Bharat's duration_scale parameter.
// Like Piper, duration scale is inverse of speed.
func (pc *PaceController) ToIndicDurationScale(speed float64) float64 {
	speed = pc.Normalize(speed)
	return 1.0 / speed
}

// ToMMSSpeed returns the speed multiplier for MMS backend.
// MMS Python script handles speed directly.
func (pc *PaceController) ToMMSSpeed(speed float64) float64 {
	return pc.Normalize(speed)
}

// ForBackend converts user speed to the appropriate parameter for a backend.
func (pc *PaceController) ForBackend(speed float64, backendName string) float64 {
	switch backendName {
	case "piper":
		return pc.ToPiperLengthScale(speed)
	case "espeak":
		return float64(pc.ToESpeakWPM(speed))
	case "ai4bharat":
		return pc.ToIndicDurationScale(speed)
	case "mms":
		return pc.ToMMSSpeed(speed)
	default:
		return pc.Normalize(speed)
	}
}

// ResolvePreset looks up a preset by name and returns the speed value.
func (pc *PaceController) ResolvePreset(presetName string) float64 {
	for _, p := range PacePresets() {
		if p.Name == presetName {
			return p.Speed
		}
	}
	return pc.DefaultSpeed
}
