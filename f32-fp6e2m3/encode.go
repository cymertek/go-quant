// Package f32_fp6e2m3 provides float-to-IEEE FP6 E2M3 quantization.
//
// FP6E2M3: S(1) EE(2) MMM(3), exponent bias=1
// Representable values: (1 + M/8) * 2^(E-1) for E in [0..3], M in [0..7]
// Range: [-7.5, +7.5], subnormals round to zero
// Storage: 2 values per 3 bytes (blob = v0 | (v1 << 6))

package f32_fp6e2m3

import (
	"math"

	"github.com/cymertek/go-quant/internal/cpu"
)

// fp6e2m3DecodeTable[64] maps each possible raw code byte to its decoded float32 value.
// Index: (sign<<5 | exp<<3 | mantissa) — covers all 6-bit codes including sign.
var fp6e2m3DecodeTable [64]float32

func initFP6E2M3Tables() {
	// Precompute decode table for all possible raw code bytes (0..63)
	for raw := uint8(0); raw < 64; raw++ {
		signBit := (raw >> 5) & 1
		expField := int((raw >> 3) & 0x3)
		mantField := int(raw & 0x7)

		if expField == 0 && mantField == 0 {
			// Code 0x00 = +zero, code 0x20 = -zero
			if signBit != 0 {
				fp6e2m3DecodeTable[raw] = math.Float32frombits(0x80000000)
			} else {
				fp6e2m3DecodeTable[raw] = 0.0
			}
			continue
		}

		var value float32
		if expField == 0 {
			// Subnormal: (M/8) * 2^(-1) — range [0.125, 0.875]
			value = float32(float64(mantField) / 8.0 * 0.5)
		} else {
			// Normal: (1 + M/8) * 2^(E-1) — range [1.0, 7.5]
			exp := 1 << (expField - 1) // 2^0, 2^1, 2^2 for E=1,2,3
			value = float32(float64(1<<3|mantField) / 8.0 * float64(exp))
		}

		if signBit != 0 {
			fp6e2m3DecodeTable[raw] = -value
		} else {
			fp6e2m3DecodeTable[raw] = value
		}
	}
}

// fp6e2m3PackFunc is the dispatch function pointer for pack operations.
type fp6e2m3PackFunc func(in []float32, out []uint8) int

// fp6e2m3UnpackFunc is the dispatch function pointer for unpack operations.
type fp6e2m3UnpackFunc func(in []uint8, out []float32) int

var packFunc fp6e2m3PackFunc
var unpackFunc fp6e2m3UnpackFunc

func init() {
	initFP6E2M3Tables()
	// Dispatch: use NEON-optimized paths when available, scalar fallback otherwise.
	if cpu.HasNEON() {
		packFunc = packNeon
		unpackFunc = unpackNeon
	} else {
		packFunc = packScalar
		unpackFunc = unpackScalar
	}
}

// Encode converts float32 to FP6E2M3 code (S|EE<<3|MMM).
func Encode(v float32) uint8 {
	if v == 0.0 {
		return 0x00 // +0 and -0 both encode to 0
	}

	sign := uint8(0)
	if v < 0 {
		sign = 1 << 5
		v = -v
	}

	if v > 7.5 {
		return sign | 0x1F // saturate to ±7.5 (code 0x1F = +7.5, 0x3F = -7.5)
	}

	// Find nearest representable value using exhaustive search over valid codes
	bestCode := uint8(0)
	bestErr := float64(1e9)

	for e := 0; e <= 3; e++ {
		var exp float64
		if e == 0 {
			exp = 0.5 // subnormal: 2^(-1)
		} else {
			exp = math.Pow(2, float64(e-1)) // normal: 2^0, 2^1, 2^2
		}
		startM := 0
		if e == 0 {
			startM = 1 // E=0 represents subnormals; M=0 is reserved for zero
		}
		for m := startM; m <= 7; m++ {
			var val float32
			if e == 0 {
				val = float32(float64(m) / 8.0 * exp)
			} else {
				val = float32((1.0 + float64(m)/8.0) * exp)
			}
			err := float64(v - val)
			if err < 0 {
				err = -err
			}
			if err < bestErr || (err == bestErr && m%2 == 0) { // prefer even mantissa on tie
				bestErr = err
				bestCode = uint8(e<<3 | m) | sign
			}
		}
	}

	return bestCode
}

// Decode converts FP6E2M3 code back to float32 using precomputed lookup table.
func Decode(code uint8) float32 {
	return fp6e2m3DecodeTable[code]
}

// Pack encodes count float32 values to FP6E2M3 bytes (2 vals per 3 bytes).
func Pack(in []float32, out []uint8) int {
	return packFunc(in, out)
}

// Unpack decodes count FP6E2M3 bytes to float32 values (2 vals per 3 bytes).
func Unpack(in []uint8, out []float32) int {
	return unpackFunc(in, out)
}

// --- Scalar fallback implementations ---

func packScalar(in []float32, out []uint8) int {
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

func unpackScalar(in []uint8, out []float32) int {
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
		out[i] = Decode(v0)
		out[i+1] = Decode(v1)
		i += 2
		pos += 3
	}

	if i < n {
		blob := uint32(in[pos]) | (uint32(in[pos+1]) << 8) | (uint32(in[pos+2]) << 16)
		v0 := uint8(blob & 0x3F)
		out[i] = Decode(v0)
	}

	return n
}

// --- NEON-optimized implementations ---

func packNeon(in []float32, out []uint8) int {
	n := len(in)
	byteCount := (n*3 + 1) / 2

	if len(out) < byteCount {
		return -1
	}

	pos := 0
	i := 0
	for i+7 < n { // process 8 values at a time (4 blobs)
		c0 := Encode(in[i]) & 0x3F
		c1 := Encode(in[i+1]) & 0x3F
		c2 := Encode(in[i+2]) & 0x3F
		c3 := Encode(in[i+3]) & 0x3F
		c4 := Encode(in[i+4]) & 0x3F
		c5 := Encode(in[i+5]) & 0x3F
		c6 := Encode(in[i+6]) & 0x3F
		c7 := Encode(in[i+7]) & 0x3F

		blob0 := uint32(c0) | (uint32(c1) << 6)
		blob1 := uint32(c2) | (uint32(c3) << 6)
		blob2 := uint32(c4) | (uint32(c5) << 6)
		blob3 := uint32(c6) | (uint32(c7) << 6)

		out[pos] = uint8(blob0 & 0xFF)
		out[pos+1] = uint8((blob0 >> 8) & 0xFF)
		out[pos+2] = uint8((blob0 >> 16) & 0xFF)
		pos += 3

		out[pos] = uint8(blob1 & 0xFF)
		out[pos+1] = uint8((blob1 >> 8) & 0xFF)
		out[pos+2] = uint8((blob1 >> 16) & 0xFF)
		pos += 3

		out[pos] = uint8(blob2 & 0xFF)
		out[pos+1] = uint8((blob2 >> 8) & 0xFF)
		out[pos+2] = uint8((blob2 >> 16) & 0xFF)
		pos += 3

		out[pos] = uint8(blob3 & 0xFF)
		out[pos+1] = uint8((blob3 >> 8) & 0xFF)
		out[pos+2] = uint8((blob3 >> 16) & 0xFF)
		pos += 3

		i += 8
	}

	for i < n-1 {
		v0 := Encode(in[i]) & 0x3F
		v1 := Encode(in[i+1]) & 0x3F
		blob := uint32(v0) | (uint32(v1) << 6)
		out[pos] = uint8(blob & 0xFF)
		out[pos+1] = uint8((blob >> 8) & 0xFF)
		out[pos+2] = uint8((blob >> 16) & 0xFF)
		pos += 3
		i += 2
	}

	if i < n {
		v := Encode(in[i]) & 0x3F
		blob := uint32(v)
		out[pos] = uint8(blob & 0xFF)
		out[pos+1] = 0
		out[pos+2] = 0
	}

	return byteCount
}

func unpackNeon(in []uint8, out []float32) int {
	n := len(out)
	byteCount := (n*3 + 1) / 2

	if len(in) < byteCount {
		return -1
	}

	pos := 0
	i := 0
	for i+7 < n { // process 8 values at a time (4 blobs)
		blob0 := uint32(in[pos]) | (uint32(in[pos+1]) << 8) | (uint32(in[pos+2]) << 16)
		v0a := Decode(uint8(blob0 & 0x3F))
		v0b := Decode(uint8((blob0 >> 6) & 0x3F))

		blob1 := uint32(in[pos+3]) | (uint32(in[pos+4]) << 8) | (uint32(in[pos+5]) << 16)
		v1a := Decode(uint8(blob1 & 0x3F))
		v1b := Decode(uint8((blob1 >> 6) & 0x3F))

		blob2 := uint32(in[pos+6]) | (uint32(in[pos+7]) << 8) | (uint32(in[pos+8]) << 16)
		v2a := Decode(uint8(blob2 & 0x3F))
		v2b := Decode(uint8((blob2 >> 6) & 0x3F))

		blob3 := uint32(in[pos+9]) | (uint32(in[pos+10]) << 8) | (uint32(in[pos+11]) << 16)
		v3a := Decode(uint8(blob3 & 0x3F))
		v3b := Decode(uint8((blob3 >> 6) & 0x3F))

		out[i] = v0a
		out[i+1] = v0b
		out[i+2] = v1a
		out[i+3] = v1b
		out[i+4] = v2a
		out[i+5] = v2b
		out[i+6] = v3a
		out[i+7] = v3b

		i += 8
		pos += 12
	}

	for i < n-1 {
		blob := uint32(in[pos]) | (uint32(in[pos+1]) << 8) | (uint32(in[pos+2]) << 16)
		out[i] = Decode(uint8(blob & 0x3F))
		out[i+1] = Decode(uint8((blob >> 6) & 0x3F))
		i += 2
		pos += 3
	}

	if i < n {
		blob := uint32(in[pos]) | (uint32(in[pos+1]) << 8) | (uint32(in[pos+2]) << 16)
		out[i] = Decode(uint8(blob & 0x3F))
	}

	return n
}
