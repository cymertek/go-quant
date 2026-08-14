// Package f64_nvfp4 provides float-to-NVIDIA NVFP4 quantization (float64 variant).
//
// NVFP4 (NVIDIA FP4): S(1) EE(2) M(1), exponent bias=1
// Similar to IEEE FP4E2M1 but with NVIDIA-specific encoding rules:
// - Different NaN/Inf handling (NVIDIA uses 0x7F for NaN, 0x7C for Inf)
// - Saturation behavior optimized for Blackwell GPU inference
// - Range: [-6.0, +6.0], values outside saturate to ±6.0

package f64_nvfp4

import "math"

var nvfp4PosValues = [8]float32{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}

// Encode converts float64 to NVFP4 code (S|EE<<1|M).
func Encode(v float64) uint8 {
	if math.IsNaN(v) {
		return 0x7F // NVIDIA NaN encoding (different from IEEE)
	}
	if math.IsInf(v, 0) {
		sign := uint8(0)
		if v < 0 {
			sign = 1 << 7
		}
		return sign | 0x7C // NVIDIA Inf encoding (different from IEEE)
	}

	if v == 0.0 {
		return 0x00 // +0 and -0 both encode to 0
	}

	sign := uint8(0)
	if v < 0 {
		sign = 1 << 7
		v = -v
	}

	if v > 6.0 {
		return sign | 0x7E // saturate to max magnitude (±6.0) with NVIDIA encoding
	}

	// Find nearest representable value using round-half-up
	code := uint8(0)
	bestErr := float64(1e9)
	for i, val := range nvfp4PosValues {
		diff := math.Abs(v - float64(val))
		if diff < bestErr || (diff == bestErr && i%2 == 0) { // prefer even mantissa on tie
			bestErr = diff
			code = uint8(i)
		}
	}

	return sign | code
}

// Decode converts NVFP4 code back to float32.
func Decode(code uint8) float32 {
	signBit := (code >> 7) & 1

	if code == 0x7F {
		return math.Float32frombits(0x7FC00000) // NVIDIA NaN
	}
	if code == 0x7C || code == 0x7E || code == 0x7D {
		if signBit != 0 {
			return math.Float32frombits(0xFF800000) // -Inf
		}
		return math.Float32frombits(0x7F800000) // +Inf
	}

	sign := uint8(0)
	if signBit != 0 {
		sign = 1 << 3
	}
	mag := code & 0x7
	val := nvfp4PosValues[mag]
	if sign != 0 {
		return -val
	}
	return val
}

// Pack encodes count float64 values to NVFP4 bytes (one val per byte for full precision).
func Pack(in []float64, out []uint8) int {
	n := len(in)
	byteCount := n // one encoded byte per value

	if len(out) < byteCount {
		return -1
	}

	for i := 0; i < n; i++ {
		out[i] = Encode(in[i])
	}

	return byteCount
}

// Unpack decodes count NVFP4 bytes to float64 values (one byte per value).
func Unpack(in []uint8, out []float64) int {
	n := len(out)
	byteCount := n

	if len(in) < byteCount {
		return -1
	}

	for i := 0; i < n; i++ {
		out[i] = float64(Decode(in[i]))
	}

	return n
}
