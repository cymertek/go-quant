// Package f64_fp16 provides float-to-FP16 quantization.
package f64_fp16

import "math"

// Encode converts float32 to FP16 code using IEEE 754 half-precision rules.
func Encode(v float32) uint16 {
	bits := math.Float32bits(v)
	signU := uint16(bits >> 31 & 1)
	exp := int(bits >> 23 & 0xFF)
	mant := int(bits & 0x7FFFFF)

	if exp == 255 { // Inf/NaN
		return signU<<15 | 0x7C00 | uint16(mant>>13)
	}
	if v == 0 || exp == 0 && mant == 0 { // Zero
		return signU << 15
	}

	e := exp - 127 + 15 // convert bias 127 to FP16 bias 15
	if e <= 0 {
		m := (mant + (1 << 13)) >> 13 // round to 10 mantissa bits
		if m >= 1024 { m = 1023; e = 1 }
		return signU<<15 | uint16(e)<<10 | uint16(m&0x3FF)
	}
	if e > 30 { return signU<<15 | 0x7C00 } // saturate to Inf

	m := mant >> 13 // top 10 mantissa bits (round toward zero)
	return signU<<15 | uint16(e)<<10 | uint16(m&0x3FF)
}

// Decode converts FP16 code back to float32.
func Decode(code uint16) float32 {
	signU := uint16(code >> 15 & 1)
	expField := int(code >> 10 & 0x1F)
	mantField := int(code & 0x3FF)

	if expField == 31 && mantField != 0 {
		return math.Float32frombits(0x7FFFFFFF) // NaN
	}
	if expField == 31 && mantField == 0 {
		if signU != 0 { return math.Float32frombits(0xFF800000) }
		return math.Float32frombits(0x7F800000)
	}

	var f uint32
	if expField == 0 && mantField == 0 {
		f = uint32(signU) << 31
		return math.Float32frombits(f)
	}
	if expField == 0 {
		f = uint32(mantField) << 13 // subnormal shift
		if signU != 0 { f |= 0x80000000 }
		return math.Float32frombits(f)
	}

	f = uint32(expField-15+127) << 23
	f |= uint32(mantField) << 13 // mantissa shift
	if signU != 0 { f |= 0x80000000 }
	return math.Float32frombits(f)
}

// Pack encodes count float32 values to FP16 bytes (2 bytes per value).
func Pack(in []float32, out []uint8) int {
	n := len(in)
	for i := 0; i < n; i++ {
		code := Encode(in[i])
		out[2*i] = uint8(code >> 8)
		out[2*i+1] = uint8(code & 0xFF)
	}
	return n * 2
}

// Unpack decodes count FP16 bytes to float32 values.
func Unpack(in []uint8, out []float32) int {
	n := len(out)
	for i := 0; i < n; i++ {
		code := uint16(in[2*i])<<8 | uint16(in[2*i+1])
		out[i] = Decode(code)
	}
	return n
}
