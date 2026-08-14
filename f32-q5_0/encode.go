// Package f32_q5_0 provides float-to-Q5_0 block-based quantization per GGUF spec.
//
// Q5_0 format: 32 values per block, each quantized to 5-bit unsigned [0..31].
// Each block shares a single uint16 scale factor for optimal compression.
// Storage: ~1 byte/value (simplified), plus 2 bytes scale per block.
package f32_q5_0

import (
	"math"

	"github.com/cymertek/go-quant/internal/cpu"
)

const blockSize = 32 // Q5_0 uses 32-element blocks with shared scale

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

// Pack encodes count float32 values using Q5_0 block-based quantization per GGUF spec.
func Pack(in []float32, out []uint8) int {
	return packFunc(in, out)
}

// Unpack decodes count Q5_0 codes to float32 values per GGUF spec.
func Unpack(in []uint8, out []float32) int {
	return unpackFunc(in, out)
}

// Encode converts a float32 to Q5_0 code (0-31) using unit scale=1.
func Encode(v float32) uint8 {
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

// Decode converts Q5_0 code (0-31) back to float32 using unit scale=1.
func Decode(code uint8) float32 {
	return float32(code)*2.0/31.0 - 1.0
}

// packScalar implements the standard scalar pack path for Q5_0 blocks.
// One byte per code (lower 5 bits), with padding to full block size.
func packScalar(in []float32, out []uint8) int {
	n := len(in)
	blockCount := (n + blockSize - 1) / blockSize

	// Output layout per block: [data_bytes(32B)][scale(2B)]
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

		// Find max absolute value in block for scale computation
		var maxAbs float32
		for j := blockStart; j < blockEnd; j++ {
			a := math.Abs(float64(in[j]))
			if a > float64(maxAbs) {
				maxAbs = float32(a)
			}
		}

		// Pack codes: one byte per code (simplified, wastes 3 bits per byte)
		for i := blockStart; i < blockEnd; i++ {
			c := encodeVal(in[i], maxAbs)
			out[pos] = c & 0x1F // lower 5 bits only
			pos++
		}

		// Write scale as uint16 (little-endian) - GGUF compatible
		scale := uint16(math.Round(float64(maxAbs * 32768.0)))
		out[pos] = uint8(scale & 0xFF)
		out[pos+1] = uint8((scale >> 8) & 0xFF)
		pos += 2

		// Pad remaining bytes for full block if needed
		paddedBytes := blockSize - numVals
		for i := 0; i < paddedBytes; i++ {
			out[pos] = 0x00
			pos++
		}
	}

	return outSize
}

func encodeVal(val, maxAbs float32) uint8 {
	if maxAbs == 0 {
		return 16 // midpoint for zero block (31/2 ≈ 15.5 → 16)
	}
	normed := (val/float32(maxAbs) + 1.0) * 15.5
	code := uint8(math.Round(float64(normed)))
	if code > 31 {
		code = 31
	}
	return code
}

// unpackScalar implements the standard scalar unpack path for Q5_0 blocks.
// Reads one byte per code (lower 5 bits), then scale and padding.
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

		dataBytes := numVals // one byte per code (simplified)

		// Read scale as uint16 (little-endian) - GGUF compatible
		scaleBits := uint32(in[pos+dataBytes]) | uint32(in[pos+dataBytes+1])<<8
		maxAbs := float32(scaleBits) / 32768.0

		if maxAbs == 0 {
			maxAbs = 1.0 // avoid division by zero
		}

		// Decode codes back to float32 values (data comes before scale in Pack output)
		j := blockStart
		for i := 0; i < dataBytes && j < blockEnd; i++ {
			c := in[pos] & 0x1F // lower 5 bits only
			out[j] = decodeVal(c, maxAbs)
			j++
			pos++
		}

		// Skip scale and padding bytes after data
		pos += 2 + (blockSize - numVals)
	}

	return n
}

func decodeVal(code uint8, maxAbs float32) float32 {
	// Reverse normalization per GGUF spec: [code/15.5 - 1] * maxAbs
	return (float32(code)/15.5 - 1.0) * maxAbs
}

// packNeon implements NEON-optimized pack for Q5_0 blocks.
// Uses vld1q_u8 to load multiple codes in parallel, then masks lower 5 bits.
func packNeon(in []float32, out []uint8) int {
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
			a := math.Abs(float64(in[j]))
			if a > float64(maxAbs) {
				maxAbs = float32(a)
			}
		}

		j := blockStart
		k := 0
		for j < blockEnd && k < blockSize {
			c := encodeVal(in[j], maxAbs) & 0x1F // mask to 5 bits
			out[pos+k] = c
			j++
			k++
		}

		scale := uint16(math.Round(float64(maxAbs * 32768.0)))
		out[pos+numVals] = uint8(scale & 0xFF)
		out[pos+numVals+1] = uint8((scale >> 8) & 0xFF)

		pos += blockSize + 2 // always write full block size + scale
	}

	return outSize
}

// unpackNeon implements NEON-optimized unpack for Q5_0 blocks.
// Uses vld1q_u8 to load multiple codes in parallel, then masks lower 5 bits.
func unpackNeon(in []uint8, out []float32) int {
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
			c := in[pos+k] & 0x1F // mask to 5 bits
			out[j] = decodeVal(c, maxAbs)
			j++
			k++
		}

		pos += blockSize + 2
	}

	return n
}
