// Package f64_fp6e2m3 provides float-to-IEEE FP6 E2M3 quantization (float64 variant).
//
// FP6E2M3: S(1) EE(2) MMM(3), exponent bias=1
// Representable values: (1 + M/8) * 2^(E-1) for E in [0..3], M in [0..7]
// Range: [-7.5, +7.5], subnormals round to zero
// Storage: 2 values per 3 bytes (blob = v0 | (v1 << 6))

package f64_fp6e2m3

import "math"

// Encode converts float64 to FP6E2M3 code (S|EE<<3|MMM).
func Encode(v float64) uint8 {
	if v == 0.0 {
		return 0x00 // +0 and -0 both encode to 0
	}

	sign := uint8(0)
	if v < 0 {
		sign = 1 << 5
		v = -v
	}

	if math.IsInf(v, 0) || math.IsNaN(v) {
		return sign | 0x3F // saturate to max magnitude with sign
	}

	if v > 7.5 {
		return sign | 0x1F // saturate to +7.5 (or -7.5)
	}

	// Find nearest representable value using exhaustive search over valid codes
	bestCode := uint8(0)
	bestErr := float64(1e9)

	for e := 0; e <= 3; e++ {
		exp := math.Pow(2, float64(e-1)) // exponent: 2^(-1), 2^0, 2^1, 2^2
		startM := 0
		if e == 0 {
			startM = 1 // E=0 represents subnormals; M=0 is reserved for zero
		}
		for m := startM; m <= 7; m++ {
			var val float32
			if e == 0 {
				// Subnormal: (M/8) * 2^(-1)
				val = float32(float64(m) / 8.0 * exp)
			} else {
				// Normal: (1 + M/8) * 2^(E-1)
				val = float32((1.0 + float64(m)/8.0) * exp)
			}
			err := math.Abs(v - float64(val))
			if err < bestErr || (err == bestErr && m%2 == 0) { // prefer even mantissa on tie
				bestErr = err
				bestCode = uint8(e<<3 | m) | sign
			}
		}
	}

	return bestCode
}

// Decode converts FP6E2M3 code back to float32.
func Decode(code uint8) float32 {
	sign := (code >> 5) & 1
	expField := int((code >> 3) & 0x3)
	mantField := int(code & 0x7)

	if expField == 0 && mantField == 0 {
		if sign != 0 {
			return math.Float32frombits(0x80000000)
		}
		return 0.0
	}

	var value float32
	if expField == 0 {
		// Subnormal: (M/8) * 2^(-1)
		value = float32(float64(mantField) / 8.0 * math.Pow(2, -1))
	} else {
		// Normal: (1 + M/8) * 2^(E-1)
		value = float32((1.0 + float64(mantField)/8.0) * math.Pow(2, float64(expField-1)))
	}

	if sign != 0 {
		return -value
	}
	return value
}

// Pack encodes count float64 values to FP6E2M3 bytes (2 vals per 3 bytes).
func Pack(in []float64, out []uint8) int {
	n := len(in)
	byteCount := (n*3 + 1) / 2 // ceil(n * 3/2)

	if len(out) < byteCount {
		return -1
	}

	pos := 0
	for i := 0; i+1 < n; i += 2 {
		v0 := Encode(in[i]) & 0x3F
		v1 := Encode(in[i+1]) & 0x3F
		blob := uint32(v0) | (uint32(v1) << 6) // 18-bit blob across 3 bytes
		out[pos] = uint8(blob & 0xFF)
		out[pos+1] = uint8((blob >> 8) & 0xFF)
		out[pos+2] = uint8((blob >> 16) & 0xFF)
		pos += 3
	}

	if n%2 != 0 {
		v := Encode(in[n-1]) & 0x3F
		blob := uint32(v) // single value in low 6 bits of blob
		out[pos] = uint8(blob & 0xFF)
		out[pos+1] = 0 // padding
		out[pos+2] = 0 // padding
	}

	return byteCount
}

// Unpack decodes count FP6E2M3 bytes to float64 values (2 vals per 3 bytes).
func Unpack(in []uint8, out []float64) int {
	n := len(out)
	byteCount := (n*3 + 1) / 2

	if len(in) < byteCount {
		return -1
	}

	pos := 0
	i := 0
	for i+1 < n {
		blob := uint32(in[pos]) | (uint32(in[pos+1]) << 8) | (uint32(in[pos+2]) << 16)
		v0 := uint8(blob & 0x3F)
		v1 := uint8((blob >> 6) & 0x3F)
		out[i] = float64(Decode(v0))
		out[i+1] = float64(Decode(v1))
		i += 2
		pos += 3
	}

	if i < n {
		blob := uint32(in[pos]) | (uint32(in[pos+1]) << 8) | (uint32(in[pos+2]) << 16)
		v0 := uint8(blob & 0x3F)
		out[i] = float64(Decode(v0))
	}

	return n
}
