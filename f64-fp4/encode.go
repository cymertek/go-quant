// Package f64_fp4 provides float-to-IEEE FP4 E2M1 quantization (float64 variant).
//
// IEEE FP4E2M1: S(1) EE(2) M(1), exponent bias=1
// Representable values: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} and negatives
// Range: [-6.0, +6.0], values outside saturate to ±6.0
// Storage: nibble-packed (2 values per byte)

package f64_fp4

import "math"

var fp4PosValues = [8]float32{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}

// Encode converts float64 to IEEE FP4 E2M1 code (S|EE<<1|M).
func Encode(v float64) uint8 {
	if v == 0.0 {
		return 0x00 // +0 and -0 both encode to 0
	}

	sign := uint8(0)
	if v < 0 {
		sign = 1 << 3
		v = -v
	}

	if math.IsInf(v, 0) || math.IsNaN(v) {
		return sign | 0x7E // saturate Inf/NaN to max magnitude (±6.0) with sign
	}

	if v > 6.0 {
		return sign | 0x7E // saturate to ±6.0
	}

	// Find nearest representable value
	code := uint8(0)
	minDiff := float64(1e9)
	for i, val := range fp4PosValues {
		diff := math.Abs(v - float64(val))
		if diff < minDiff {
			minDiff = diff
			code = uint8(i)
		}
	}

	return sign | code
}

// Decode converts IEEE FP4 E2M1 code back to float32.
func Decode(code uint8) float32 {
	sign := (code >> 3) & 1
	mag := code & 0x7
	val := fp4PosValues[mag]
	if sign != 0 {
		return -val
	}
	return val
}

// Pack encodes count float64 values to IEEE FP4 bytes (nibble-packed, 2 vals/byte).
func Pack(in []float64, out []uint8) int {
	n := len(in)
	byteCount := (n + 1) / 2 // ceil division for nibble packing

	if len(out) < byteCount {
		return -1
	}

	pos := 0
	for i := 0; i < n-1; i += 2 {
		c0 := Encode(in[i]) & 0x0F
		c1 := Encode(in[i+1]) & 0x0F
		out[pos] = c0 | (c1 << 4) // low nibble = val[i], high nibble = val[i+1]
		pos++
	}

	if n%2 != 0 {
		c := Encode(in[n-1]) & 0x0F
		out[pos] = c // last value in low nibble only
	}

	return byteCount
}

// Unpack decodes count IEEE FP4 bytes to float64 values (nibble-packed).
func Unpack(in []uint8, out []float64) int {
	n := len(out)
	byteCount := (n + 1) / 2

	if len(in) < byteCount {
		return -1
	}

	pos := 0
	for i := 0; i < n-1; i += 2 {
		out[i] = float64(Decode(in[pos] & 0x0F)) // low nibble
		out[i+1] = float64(Decode((in[pos] >> 4) & 0x0F)) // high nibble
		pos++
	}

	if n%2 != 0 {
		out[n-1] = float64(Decode(in[pos] & 0x0F)) // last value from low nibble
	}

	return n
}
