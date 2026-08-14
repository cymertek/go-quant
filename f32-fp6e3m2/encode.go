// Package f32_fp6e3m2 provides float-to-IEEE FP6 E3M2 quantization.
//
// FP6E3M2: S(1) EEE(3) MM(2), exponent bias=3
// Representable values (positive): 0, 0.0625, 0.125, ..., 28.0 (28 normal values + 4 denormals)
// Range: [-28.0, +28.0], no Inf/NaN (saturates to ±28.0)
// Storage: 2 values per 3 bytes (blob = v0 | (v1 << 6))

package f32_fp6e3m2

import "math"

var fp6e3m2PosValues = [28]float32{
	0.25, 0.3125, 0.375, 0.4375,
	0.5, 0.625, 0.75, 0.875,
	1.0, 1.25, 1.5, 1.75,
	2.0, 2.5, 3.0, 3.5,
	4.0, 5.0, 6.0, 7.0,
	8.0, 10.0, 12.0, 14.0,
	16.0, 20.0, 24.0, 28.0,
}

var fp6e3m2PosCodes = [28]uint8{
	0x04, 0x05, 0x06, 0x07,
	0x08, 0x09, 0x0A, 0x0B,
	0x0C, 0x0D, 0x0E, 0x0F,
	0x10, 0x11, 0x12, 0x13,
	0x14, 0x15, 0x16, 0x17,
	0x18, 0x19, 0x1A, 0x1B,
	0x1C, 0x1D, 0x1E, 0x1F,
}

// Encode converts float32 to FP6E3M2 code (S|EEE<<2|MM).
func Encode(v float32) uint8 {
	if v == 0.0 {
		return 0x00 // zero encodes to 0
	}

	sign := uint8(0)
	if v < 0 {
		sign = 1 << 7 // sign bit in position 7 (preserved through Pack)
		v = -v
	}

	if math.IsNaN(float64(v)) {
		return sign | 0x3F // saturate NaN to max magnitude with sign
	}

	if v >= 28.0 {
		return sign | 0x1F // saturate to +28.0 (or -28.0)
	}

	// Denormal range: |v| < 0.25
	if v < 0.25 {
		denormVals := [4]float32{0.0, 0.0625, 0.125, 0.1875}
		denormCodes := [4]uint8{0x00, 0x01, 0x02, 0x03}

		bestCode := uint8(0)
		bestErr := float64(1e9)
		for i := 0; i < 4; i++ {
			err := math.Abs(float64(v) - float64(denormVals[i]))
			if err < bestErr {
				bestErr = err
				bestCode = denormCodes[i]
			}
		}

		// Check if rounding to 0.25 is closer
		errNormal := math.Abs(float64(0.25) - float64(v))
		if errNormal < bestErr {
			bestCode = 0x04 // code for 0.25
		}

		return sign | bestCode
	}

	// Normal range: nearest-neighbor search over 28 positive values
	bestIdx := 0
	bestErr := float64(1e9)
	for i, val := range fp6e3m2PosValues {
		err := math.Abs(float64(v) - float64(val))
		if err < bestErr {
			bestErr = err
			bestIdx = i
		}
	}

	return sign | fp6e3m2PosCodes[bestIdx]
}

// Decode converts FP6E3M2 code back to float32 using lookup table.
func Decode(code uint8) float32 {
	sign := (code >> 7) & 1
	mag := code & 0x7F

	// Denormal values: E=0, M in [0..3]
	if mag <= 3 {
		denormVals := [4]float32{0.0, 0.0625, 0.125, 0.1875}
		val := denormVals[mag]
		if sign != 0 {
			return -val
		}
		return val
	}

	// Normal values: E in [1..7], M in [0..3]
	idx := int(mag) - 4 // map codes 4-31 to indices 0-27
	if idx < 0 || idx >= len(fp6e3m2PosValues) {
		return 0.0 // invalid code, return zero
	}

	val := fp6e3m2PosValues[idx]
	if sign != 0 {
		return -val
	}
	return val
}

// Pack encodes count float32 values to FP6E3M2 bytes (2 vals per 3 bytes).
func Pack(in []float32, out []uint8) int {
	n := len(in)
	byteCount := (n*3 + 1) / 2 // ceil(n * 3/2)

	if len(out) < byteCount {
		return -1
	}

	pos := 0
	for i := 0; i+1 < n; i += 2 {
		v0 := Encode(in[i])       // full byte (sign in bit 7)
		v1 := Encode(in[i+1])     // full byte (sign in bit 7)
		blob := uint32(v0) | (uint32(v1) << 8) // place each value in its own byte slot
		out[pos] = uint8(blob & 0xFF)
		out[pos+1] = uint8((blob >> 8) & 0xFF)
		out[pos+2] = 0 // padding
		pos += 3
	}

	if n%2 != 0 {
		v := Encode(in[n-1]) // full byte (sign in bit 7)
		blob := uint32(v)    // single value in low bits of blob
		out[pos] = uint8(blob & 0xFF)
		out[pos+1] = 0       // padding
		out[pos+2] = 0       // padding
	}

	return byteCount
}

// Unpack decodes count FP6E3M2 bytes to float32 values (2 vals per 3 bytes).
func Unpack(in []uint8, out []float32) int {
	n := len(out)
	byteCount := (n*3 + 1) / 2

	if len(in) < byteCount {
		return -1
	}

	pos := 0
	i := 0
	for i+1 < n {
		blob := uint32(in[pos]) | (uint32(in[pos+1]) << 8) | (uint32(in[pos+2]) << 16)
		v0 := uint8(blob & 0xFF)        // low byte = first value with sign preserved
		v1 := uint8((blob >> 8) & 0xFF) // next byte = second value with sign preserved
		out[i] = Decode(v0)
		out[i+1] = Decode(v1)
		i += 2
		pos += 3
	}

	if i < n {
		blob := uint32(in[pos]) | (uint32(in[pos+1]) << 8) | (uint32(in[pos+2]) << 16)
		v0 := uint8(blob & 0xFF) // low byte preserves sign bit
		out[i] = Decode(v0)
	}

	return n
}
