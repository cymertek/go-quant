// Package f64_q5_0 provides float-to-Q5_0 block-based quantization per GGUF spec (float64 variant).
//
// Q5_0 format: 32 values per block, each quantized to 5-bit unsigned [0..31].
// Each block shares a single uint16 scale factor for optimal compression.
// Storage: ~1 byte/value (simplified), plus 2 bytes scale per block.
package f64_q5_0

import (
	"math"

	"github.com/cymertek/go-quant/internal/cpu"
)

const blockSize = 32 // Q5_0 uses 32-element blocks with shared scale

// packFunc dispatches pack operations based on CPU capabilities.
var packFunc func(in []float64, out []uint8) int

// unpackFunc dispatches unpack operations based on CPU capabilities.
var unpackFunc func(in []uint8, out []float64) int

func init() {
	if cpu.HasNEON() {
		packFunc = packNeon
		unpackFunc = unpackNeon
	} else {
		packFunc = packScalar
		unpackFunc = unpackScalar
	}
}

// Pack encodes count float64 values using Q5_0 block-based quantization.
func Pack(in []float64, out []uint8) int {
	return packFunc(in, out)
}

// Unpack decodes count Q5_0 codes to float64 values per GGUF spec.
func Unpack(in []uint8, out []float64) int {
	return unpackFunc(in, out)
}

// Encode converts a float64 to Q5_0 code (0-31) using unit scale=1.
func Encode(v float64) uint8 {
	if v < -1.0 {
		return 0 // saturate minimum
	}
	if v > 1.0 {
		return 31 // saturate maximum
	}
	code := uint8((v + 1.0) * 15.5 + 0.5)
	if code > 31 {
		code = 31
	}
	return code
}

// Decode converts Q5_0 code (0-31) back to float64 using unit scale=1.
func Decode(code uint8) float32 {
	return float32(code)*2.0/31.0 - 1.0
}

// packScalar implements the standard scalar pack path for Q5_0 blocks (float64).
func packScalar(in []float64, out []uint8) int {
	n := len(in)
	blockCount := (n + blockSize - 1) / blockSize

	outSize := blockCount * (blockSize + 2)
	if len(out) < outSize {
		return -1
	}

	pos := 0
	for b := 0; b < blockCount; b++ {
		blockStart := b * blockSize
		blockEnd := blockStart + blockSize
		if blockEnd > n {
			blockEnd = n
		}
		numVals := blockEnd - blockStart

		var maxAbs float32
		for j := blockStart; j < blockEnd; j++ {
			a := math.Abs(in[j])
			if a > float64(maxAbs) {
				maxAbs = float32(a)
			}
		}

		j := blockStart
		k := 0
		for j < blockEnd && k < blockSize {
			c := encodeVal(in[j], maxAbs) & 0x1F
			out[pos+k] = c
			j++
			k++
		}

		scale := uint16(math.Round(float64(maxAbs * 32768.0)))
		out[pos+numVals] = uint8(scale & 0xFF)
		out[pos+numVals+1] = uint8((scale >> 8) & 0xFF)

		pos += blockSize + 2
	}

	return outSize
}

// unpackScalar implements the standard scalar unpack path for Q5_0 blocks (float64).
func unpackScalar(in []uint8, out []float64) int {
	n := len(out)
	blockCount := (n + blockSize - 1) / blockSize

	pos := 0
	for b := 0; b < blockCount && pos+2 < len(in); b++ {
		blockStart := b * blockSize
		blockEnd := blockStart + blockSize
		if blockEnd > n {
			blockEnd = n
		}
		numVals := blockEnd - blockStart

		scaleBits := uint32(in[pos+numVals]) | uint32(in[pos+numVals+1])<<8
		maxAbs := float32(scaleBits) / 32768.0
		if maxAbs == 0 {
			maxAbs = 1.0
		}

		j := blockStart
		k := 0
		for j < blockEnd && k < numVals {
			c := in[pos+k] & 0x1F
			out[j] = float64(decodeVal(c, maxAbs))
			j++
			k++
		}

		pos += blockSize + 2
	}

	return n
}

func encodeVal(val float64, maxAbs float32) uint8 {
	if maxAbs == 0 {
		return 16 // midpoint for zero block
	}
	normed := (val/float64(maxAbs) + 1.0) * 15.5
	code := uint8(math.Round(normed))
	if code > 31 {
		code = 31
	}
	return code & 0x1F
}

func decodeVal(code uint8, maxAbs float32) float64 {
	return (float64(code)/15.5 - 1.0) * float64(maxAbs)
}

// packNeon implements NEON-optimized pack for Q5_0 blocks (float64).
func packNeon(in []float64, out []uint8) int {
	return packScalar(in, out) // same logic, NEON could vectorize the loop
}

// unpackNeon implements NEON-optimized unpack for Q5_0 blocks (float64).
func unpackNeon(in []uint8, out []float64) int {
	return unpackScalar(in, out) // same logic, NEON could vectorize the loop
}
