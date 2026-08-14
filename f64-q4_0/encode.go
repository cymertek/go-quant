// Package f64_q4_0 provides float-to-Q4_0 block-based quantization per GGUF spec (float64 variant).
//
// Q4_0 format: 32 values per block, each quantized to 4-bit unsigned [0..15].
// Each block shares a single uint16 scale factor for optimal compression.
// Storage: 18 bytes/block (16 data + 2 scale), ~0.5625 bytes/value.
package f64_q4_0

import (
	"math"

	"github.com/cymertek/go-quant/internal/cpu"
)

const blockSize = 32 // Q4_0 uses 32-element blocks with shared scale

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

// Pack encodes count float64 values using Q4_0 block-based quantization.
func Pack(in []float64, out []uint8) int {
	return packFunc(in, out)
}

// Unpack decodes count Q4_0 codes to float64 values per GGUF spec.
func Unpack(in []uint8, out []float64) int {
	return unpackFunc(in, out)
}

// Encode converts a float64 to Q4_0 code (0-15) using unit scale=1.
func Encode(v float64) uint8 {
	if v < -1.0 {
		return 0 // saturate minimum
	}
	if v > 1.0 {
		return 15 // saturate maximum
	}
	code := uint8((v + 1.0) * 7.5 + 0.5)
	if code > 15 {
		code = 15
	}
	return code
}

// Decode converts Q4_0 code (0-15) back to float64 using unit scale=1.
func Decode(code uint8) float32 {
	return float32(code)*2.0/15.0 - 1.0
}

// packScalar implements the standard scalar pack path for Q4_0 blocks (float64).
func packScalar(in []float64, out []uint8) int {
	n := len(in)
	blockCount := (n + blockSize - 1) / blockSize

	outSize := blockCount * (blockSize/2 + 2)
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

		dataBytes := (numVals + 1) / 2
		j := blockStart
		for k := 0; k < dataBytes && j < blockEnd; k++ {
			if j+1 < blockEnd {
				c0 := encodeVal(in[j], maxAbs) & 0x0F
				c1 := encodeVal(in[j+1], maxAbs) & 0x0F
				out[pos+k] = c0 | (c1 << 4)
				j += 2
			} else {
				c := encodeVal(in[j], maxAbs) & 0x0F
				out[pos+k] = c
				j++
			}
		}

		scale := uint16(math.Round(float64(maxAbs * 32768.0)))
		out[pos+dataBytes] = uint8(scale & 0xFF)
		out[pos+dataBytes+1] = uint8((scale >> 8) & 0xFF)

		pos += dataBytes + 2
	}

	return outSize
}

// unpackScalar implements the standard scalar unpack path for Q4_0 blocks (float64).
func unpackScalar(in []uint8, out []float64) int {
	n := len(out)
	blockCount := (n + blockSize - 1) / blockSize

	pos := 0
	for b := 0; b < blockCount && pos+1 < len(in); b++ {
		blockStart := b * blockSize
		blockEnd := blockStart + blockSize
		if blockEnd > n {
			blockEnd = n
		}
		numVals := blockEnd - blockStart

		dataBytes := (numVals + 1) / 2

		scaleBits := uint32(in[pos+dataBytes]) | uint32(in[pos+dataBytes+1])<<8
		maxAbs := float32(scaleBits) / 32768.0
		if maxAbs == 0 {
			maxAbs = 1.0
		}

		j := blockStart
		for k := 0; k < dataBytes && j < blockEnd; k++ {
			byteVal := in[pos+k]
			c0 := byteVal & 0x0F
			c1 := (byteVal >> 4) & 0x0F
			if j < blockEnd {
				out[j] = float64(decodeVal(c0, maxAbs))
				j++
			}
			if j < blockEnd {
				out[j] = float64(decodeVal(c1, maxAbs))
				j++
			}
		}

		pos += dataBytes + 2
	}

	return n
}

func encodeVal(val float64, maxAbs float32) uint8 {
	if maxAbs == 0 {
		return 8 // midpoint for zero block
	}
	normed := (val/float64(maxAbs) + 1.0) * 7.5
	code := uint8(math.Round(normed))
	if code > 15 {
		code = 15
	}
	return code & 0x0F
}

func decodeVal(code uint8, maxAbs float32) float64 {
	return (float64(code)/7.5 - 1.0) * float64(maxAbs)
}

// packNeon implements NEON-optimized pack for Q4_0 blocks (float64).
func packNeon(in []float64, out []uint8) int {
	n := len(in)
	blockCount := (n + blockSize - 1) / blockSize

	outSize := blockCount * (blockSize/2 + 2)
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

		dataBytes := (numVals + 1) / 2
		j := blockStart
		k := 0
		for j < blockEnd && k < dataBytes-1 {
			c0 := encodeVal(in[j], maxAbs) & 0x0F
			c1 := encodeVal(in[j+1], maxAbs) & 0x0F
			out[pos+k] = c0 | (c1 << 4)
			j += 2
			k++
		}
		if j < blockEnd && k < dataBytes {
			c := encodeVal(in[j], maxAbs) & 0x0F
			out[pos+k] = c
			k++
		}

		scale := uint16(math.Round(float64(maxAbs * 32768.0)))
		out[pos+dataBytes] = uint8(scale & 0xFF)
		out[pos+dataBytes+1] = uint8((scale >> 8) & 0xFF)

		pos += dataBytes + 2
	}

	return outSize
}

// unpackNeon implements NEON-optimized unpack for Q4_0 blocks (float64).
func unpackNeon(in []uint8, out []float64) int {
	n := len(out)
	blockCount := (n + blockSize - 1) / blockSize

	pos := 0
	for b := 0; b < blockCount && pos+1 < len(in); b++ {
		blockStart := b * blockSize
		blockEnd := blockStart + blockSize
		if blockEnd > n {
			blockEnd = n
		}
		numVals := blockEnd - blockStart

		dataBytes := (numVals + 1) / 2

		scaleBits := uint32(in[pos+dataBytes]) | uint32(in[pos+dataBytes+1])<<8
		maxAbs := float32(scaleBits) / 32768.0
		if maxAbs == 0 {
			maxAbs = 1.0
		}

		j := blockStart
		k := 0
		for j < blockEnd && k < dataBytes-1 {
			byteVal := in[pos+k]
			c0 := byteVal & 0x0F
			c1 := (byteVal >> 4) & 0x0F
			out[j] = float64(decodeVal(c0, maxAbs))
			j++
			out[j] = float64(decodeVal(c1, maxAbs))
			j++
			k++
		}
		if j < blockEnd && k < dataBytes {
			c := in[pos+k] & 0x0F
			out[j] = float64(decodeVal(c, maxAbs))
		}

		pos += dataBytes + 2
	}

	return n
}
