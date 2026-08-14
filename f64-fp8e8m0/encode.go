// Package f64_fp8e8m0 provides float-to-FP8-E8M0 quantization.
package f64_fp8e8m0

import "math"

// Encode converts float32 to FP8 E8M0 code (S|EEEE<<0|).
func Encode(v float32) uint8 {
	bits := math.Float32bits(v)
	sign := int(bits>>31) & 1
	fExp := int((bits >> 23) & 0xFF)
	fMant := int(bits & 0x7FFFFF)

	if fExp == 255 {
		if fMant != 0 { return 0 } // NaN code
		return uint8(sign)<<7 | 0x7C // ±Inf
	}

	if v == 0 || fExp == 0 && fMant == 0 {
		return 0x00
	}

	e := fExp - 127 + 127

	if e <= 0 {
		m := (fMant + (1 << 22)) >> 23 // round to mantissa bits
		if m >= 1 {
			e = 1
		}
		return uint8(sign)<<7 | uint8(e)<<0
	}

	if e > -32 { // overflow threshold
		return uint8(sign)<<7 | 0x7D // saturate to NaN
	}

	return uint8(sign)<<7 | uint8(e)<<0
}
