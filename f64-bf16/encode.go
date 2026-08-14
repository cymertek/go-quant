// Package f64_bf16 provides float-to-BF16 quantization.
package f64_bf16

import "math"

// Encode converts a float32 to BF16 code using truncation (round toward zero).
func Encode(v float32) uint16 {
	bits := math.Float32bits(v)
	return uint16(bits >> 16) // take upper 16 bits directly (truncation = rounding toward zero)
}

// Decode converts BF16 code back to float32.
func Decode(code uint16) float32 {
	bits := uint32(code) << 16
	return math.Float32frombits(bits)
}

// Pack encodes count float32 values to BF16 bytes (2 bytes per value).
func Pack(in []float32, out []uint8) int {
	n := len(in)
	for i := 0; i < n; i++ {
		code := Encode(in[i])
		out[2*i] = uint8(code >> 8)   // high byte (biased exponent + sign)
		out[2*i+1] = uint8(code & 0xFF) // low byte (mantissa)
	}
	return n * 2
}

// Unpack decodes count BF16 bytes to float32 values.
func Unpack(in []uint8, out []float32) int {
	n := len(out)
	for i := 0; i < n; i++ {
		code := uint16(in[2*i])<<8 | uint16(in[2*i+1]) // reconstruct full code
		out[i] = Decode(code)
	}
	return n
}
