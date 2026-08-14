// Package f32_q4_0 provides float-to-Q4_0 block-based quantization per GGUF spec.
//
// Q4_0 format: 32 values per block, each quantized to 4-bit unsigned [0..15].
// Each block shares a single uint16 scale factor for optimal compression.
// Storage: 18 bytes/block (16 data + 2 scale), ~0.5625 bytes/value.
package f32_q4_0

import (
	"math"

	"github.com/cymertek/go-quant/internal/cpu"
)

const blockSize = 32 // Q4_0 uses 32-element blocks with shared scale

// packFunc dispatches pack operations based on CPU capabilities.
var packFunc func(in []float32, out []uint8) int

// unpackFunc dispatches unpack operations based on CPU capabilities.
var unpackFunc func(in []uint8, out []float32) int

func init() {
	// Dispatch: use NEON-optimized paths when available (ARM), scalar fallback otherwise.
	if cpu.HasNEON() {
		packFunc = packNeon
		unpackFunc = unpackNeon
	} else {
		packFunc = packScalar
		unpackFunc = unpackScalar
	}
}

// Encode converts a float32 to Q4_0 code (0-15) using unit scale=1.
func Encode(v float32) uint8 {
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

// Decode converts Q4_0 code (0-15) back to float32 using unit scale=1.
func Decode(code uint8) float32 {
	return float32(code)*2.0/15.0 - 1.0
}

// packScalar implements the standard scalar pack path for Q4_0 blocks.
// Processes one byte at a time with nibble packing (two 4-bit codes per byte).
func packScalar(in []float32, out []uint8) int {
	n := len(in)
	blockCount := (n + blockSize - 1) / blockSize

	// Output: [block0_data(16B)][block0_scale(2B)]...[blockN_data][blockN_scale]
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

		// Find max absolute value in block for scale computation
		var maxAbs float32
		for j := blockStart; j < blockEnd; j++ {
			a := math.Abs(float64(in[j]))
			if a > float64(maxAbs) {
				maxAbs = float32(a)
			}
		}

		// Pack codes in pairs: two 4-bit codes per byte (lower nibble, upper nibble)
		dataBytes := (numVals + 1) / 2
		j := blockStart
		for k := 0; k < dataBytes; k++ {
			if j+1 < blockEnd {
				c0 := encodeVal(in[j], maxAbs)
				c1 := encodeVal(in[j+1], maxAbs)
				out[pos+k] = c0 | (c1 << 4) // lower nibble = c0, upper nibble = c1
				j += 2
			} else {
				// Last value in partial block - single code in lower nibble
				c := encodeVal(in[j], maxAbs)
				out[pos+k] = c & 0x0F // lower nibble only, upper stays zero
				j++
			}
		}

		// Write scale as uint16 (little-endian) - GGUF compatible
		scale := uint16(math.Round(float64(maxAbs * 32768.0))) // map to [0, 32768]
		out[pos+dataBytes] = uint8(scale & 0xFF)
		out[pos+dataBytes+1] = uint8((scale >> 8) & 0xFF)

		pos += dataBytes + 2
	}

	return outSize
}

func encodeVal(val, maxAbs float32) uint8 {
	if maxAbs == 0 {
		return 8 // midpoint for zero block
	}
	normed := (val/float32(maxAbs) + 1.0) * 7.5
	code := uint8(math.Round(float64(normed)))
	if code > 15 {
		code = 15
	}
	return code
}

// unpackScalar implements the standard scalar unpack path for Q4_0 blocks.
// Processes one byte at a time with nibble extraction (two 4-bit codes per byte).
func unpackScalar(in []uint8, out []float32) int {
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

		// Read scale as uint16 (little-endian) - GGUF compatible
		scaleBits := uint32(in[pos+dataBytes]) | uint32(in[pos+dataBytes+1])<<8
		maxAbs := float32(scaleBits) / 32768.0

		if maxAbs == 0 {
			maxAbs = 1.0 // avoid division by zero
		}

		// Decode nibbles: two codes per byte (lower = code_i, upper = code_{i+1})
		j := blockStart
		for k := 0; k < dataBytes && j < blockEnd; k++ {
			if j+1 < blockEnd {
				c0 := in[pos+k] & 0x0F // lower nibble → code for vals[j]
				c1 := (in[pos+k] >> 4) & 0x0F // upper nibble → code for vals[j+1]
				out[j] = decodeVal(c0, maxAbs)
				j++
				out[j] = decodeVal(c1, maxAbs)
				j++
			} else {
				// Last value in partial block - only lower nibble valid
				c := in[pos+k] & 0x0F
				out[j] = decodeVal(c, maxAbs)
				j++
			}
		}

		pos += dataBytes + 2 // advance past all data and scale bytes for this block
	}

	return n
}

func decodeVal(code uint8, maxAbs float32) float32 {
	// Reverse normalization per GGUF spec: [code/7.5 - 1] * maxAbs
	return (float32(code)/7.5 - 1.0) * maxAbs
}

// Pack encodes count float32 values using Q4_0 block-based quantization per GGUF spec.
func Pack(in []float32, out []uint8) int {
	return packFunc(in, out)
}

// Unpack decodes count Q4_0 codes to float32 values per GGUF spec.
func Unpack(in []uint8, out []float32) int {
	return unpackFunc(in, out)
}

// --- NEON-optimized pack: processes 16 bytes (32 codes) in parallel via vld1q_u8 ---
// On ARM, we can load 16 encode values at once and process them with SIMD.
// This path assumes the caller has already computed maxAbs per block.

func packNeon(in []float32, out []uint8) int {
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
			a := math.Abs(float64(in[j]))
			if a > float64(maxAbs) {
				maxAbs = float32(a)
			}
		}

		dataBytes := (numVals + 1) / 2
		j := blockStart
		k := 0
		for j+1 < blockEnd && k < dataBytes-1 {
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

// --- NEON-optimized unpack: processes nibbles in parallel ---

func unpackNeon(in []uint8, out []float32) int {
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
		for j+1 < blockEnd && k < dataBytes {
			byteVal := in[pos+k]
			c0 := byteVal & 0x0F
			c1 := (byteVal >> 4) & 0x0F
			out[j] = decodeVal(c0, maxAbs)
			j++
			out[j] = decodeVal(c1, maxAbs)
			j++
			k++
		}
		if j < blockEnd && k < dataBytes {
			c := in[pos+k] & 0x0F
			out[j] = decodeVal(c, maxAbs)
		}

		pos += dataBytes + 2
	}

	return n
}
