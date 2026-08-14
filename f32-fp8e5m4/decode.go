package f32_fp8e5m4

import "math"

// Decode converts FP8 E5M4 byte code to float32 value.
func Decode(code uint8) float32 {
	sign := int(code >> 7 & 1)
	expField := int(code >> 4 & 31)
	mantField := int(code & 15)

	if expField == 31 && mantField != 0 {
		return math.Float32frombits(0x7FFFFFFF) // NaN
	}
	if expField == 31 && mantField == 0 {
		if sign != 0 { return math.Float32frombits(0xFF800000) } // -Inf
		return math.Float32frombits(0x7F800000) // +Inf
	}

	var f uint32
	if expField == 0 && mantField == 0 {
		f = uint32(sign) << 31
		return math.Float32frombits(f)
	}

	if expField == 0 {
		f = uint32(mantField) << 19 // subnormal mantissa shift
		if sign != 0 { f |= 0x80000000 }
		return math.Float32frombits(f)
	}

	// Normal: biased_exp = (exp-bias) + 127 = exp + (127-bias)
	f = uint32(expField-15+127) << 23
	f |= uint32(mantField) << 19 // mantissa shift
	if sign != 0 { f |= 0x80000000 }

	return math.Float32frombits(f)
}

// DecodeN decodes n codes to float32 values.
func DecodeN(in []uint8, out []float32) int {
	n := len(out)
	if len(in) < n { n = len(in) }
	for i := 0; i < n; i++ { out[i] = Decode(in[i]) }
	return n
}
