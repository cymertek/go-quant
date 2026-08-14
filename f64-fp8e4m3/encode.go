// Package f64_fp8e4m3 provides float-to-FP8-E4M3 quantization.
package f64_fp8e4m3

import "math"

// Encode converts float32 to FP8 E4M3 code (S|EEEE<<3|).
func Encode(v float32) uint8 {
	bits := math.Float32bits(v)
	sign := int(bits>>31) & 1
	fExp := int((bits >> 23) & 0xFF)
	fMant := int(bits & 0x7FFFFF)

	if fExp == 255 {
		if fMant != 0 { return 7 } // NaN code
		return uint8(sign)<<7 | 0x7C // ±Inf
	}

	if v == 0 || fExp == 0 && fMant == 0 {
		return 0x00
	}

	e := fExp - 127 + 7

	if e <= 0 {
		m := (fMant + (1 << 19)) >> 20 // round to mantissa bits
		if m >= 8 {
			m = 7
			e = 1
		}
		return uint8(sign)<<7 | uint8(e)<<3 | uint8(m&7)
	}

	if e > 28 { // overflow threshold
		return uint8(sign)<<7 | 0x7D // saturate to NaN
	}

	m := fMant >> 20 // top mantissa bits (round toward zero)
	return uint8(sign)<<7 | uint8(e)<<3 | uint8(m&7)
}
