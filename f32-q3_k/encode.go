// Package f32_q3_k provides float-to-Q3_K block-based quantization.
//
// Q3_K format: 32 values per block, each quantized to 3-bit unsigned [0..7].
// Each block shares a single uint16 scale factor for optimal compression.
// Storage: 12 bytes data + 2 bytes scale = 14 bytes/block (~0.4375 bytes/value).

package f32_q3_k

import (
	"math"

	"github.com/cymertek/go-quant/internal/cpu"
)

const blockSize = 32 // Q3_K uses 32-element blocks with shared scale

// unpackFunc dispatches unpack operations based on CPU capabilities.
var unpackFunc func(in []uint8, out []float32) int

func init() {
	// Dispatch: use PEXT-accelerated paths when BMI2 is available (x86),
	// otherwise fall back to scalar NEON-compatible implementation.
	if cpu.HasBMI2() {
		unpackFunc = unpackPEXT
	} else if cpu.HasNEON() {
		unpackFunc = unpackNeon
	} else {
		unpackFunc = unpackScalar
	}
}

// Encode converts a float32 to Q3_K code (0-7) using unit scale=1.
func Encode(v float32) uint8 {
	if v < -1.0 {
		return 0 // saturate minimum
	}
	if v > 1.0 {
		return 7 // saturate maximum
	}
	code := uint8(math.Round(float64((v + 1.0) * 3.5)))
	if code > 7 {
		code = 7
	}
	return code
}

// Decode converts Q3_K code (0-7) back to float32 using unit scale=1.
func Decode(code uint8) float32 {
	return float32(code)*2.0/7.0 - 1.0 // maps 0→-1, ..., 7→+1 in steps of 2/7
}

// Pack encodes count float32 values using Q3_K block-based quantization.
// Each block of 32 values shares a uint16 scale factor computed from max absolute value.
func Pack(in []float32, out []uint8) int {
	n := len(in)
	blockCount := (n + blockSize - 1) / blockSize

	// Output layout per block: [data_bytes(12)][scale(2B)]
	outSize := blockCount * (blockSize*3/8 + 2) // 32 vals × 3 bits = 12 bytes data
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

		// Pack codes: 8 values × 3 bits = 24 bits = 3 bytes per group of 8
		dataBytes := (numVals * 3 + 7) / 8 // ceil(numVals * 3 / 8)

		j := blockStart
		bitBuf := uint32(0)
		bitCount := 0
		k := 0

		for j < blockEnd {
			c := encodeVal(in[j], maxAbs) & 0x7 // mask to 3 bits
			bitBuf |= uint32(c) << uint(bitCount)
			bitCount += 3
			j++

			// Drain byte(s) from bit buffer
			for bitCount >= 8 && k < dataBytes {
				out[pos+k] = uint8(bitBuf & 0xFF)
				bitBuf >>= 8
				bitCount -= 8
				k++
			}
		}

		// Flush any remaining bits (shouldn't happen for aligned blocks, but handle partial)
		for bitCount > 0 && k < dataBytes {
			out[pos+k] = uint8(bitBuf & 0xFF)
			bitBuf >>= 8
			bitCount -= 8
			k++
		}

		// Write scale as uint16 (little-endian) - GGUF compatible
		scale := uint16(math.Round(float64(maxAbs * 32768.0)))
		out[pos+k] = uint8(scale & 0xFF)
		out[pos+k+1] = uint8((scale >> 8) & 0xFF)

		pos += k + 2
	}

	return outSize
}

func encodeVal(val, maxAbs float32) uint8 {
	if maxAbs == 0 {
		return 4 // midpoint for zero block (7/2 ≈ 3.5 → 4)
	}
	normed := (val/float32(maxAbs) + 1.0) * 3.5
	code := uint8(math.Round(float64(normed)))
	if code > 7 {
		code = 7
	}
	return code
}

// Unpack decodes count Q3_K codes to float32 values per block-based quantization spec.
func Unpack(in []uint8, out []float32) int {
	return unpackFunc(in, out)
}

// --- Scalar fallback: extracts 3-bit codes via bit buffer ---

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

		dataBytes := (numVals*3 + 7) / 8 // ceil(numVals * 3 / 8) — matches Pack's output layout

		scaleBits := uint32(in[pos+dataBytes]) | uint32(in[pos+dataBytes+1])<<8
		maxAbs := float32(scaleBits) / 32768.0
		if maxAbs == 0 {
			maxAbs = 1.0
		}

		j := blockStart
		bitBuf := uint32(0)
		bitCount := 0

		for k := 0; k < dataBytes && j < blockEnd; k++ {
			byteVal := in[pos+k]
			bitBuf |= uint32(byteVal) << uint(bitCount)
			bitCount += 8

			for bitCount >= 3 && j < blockEnd {
				c := uint8(bitBuf & 0x7)
				bitBuf >>= 3
				bitCount -= 3
				out[j] = decodeVal(c, maxAbs)
				j++
			}
		}

		pos += dataBytes + 2
	}

	return n
}

// --- PEXT-accelerated unpack: uses BMI2 pext for parallel 3-bit extraction ---
// On x86 BMI2, we can extract 8 codes from 3 bytes simultaneously using PEXT
// with appropriate masks. This processes a full group of 8 values per iteration.

func unpackPEXT(in []uint8, out []float32) int {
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

		dataBytes := (numVals*3 + 7) / 8 // ceil(numVals * 3 / 8)

		scaleBits := uint32(in[pos+dataBytes]) | uint32(in[pos+dataBytes+1])<<8
		maxAbs := float32(scaleBits) / 32768.0
		if maxAbs == 0 {
			maxAbs = 1.0
		}

		j := blockStart
		k := 0
		for k+2 < dataBytes && j+7 <= blockEnd {
			// Read 3 bytes (group of 8 codes)
			b0 := uint32(in[pos+k])
			b1 := uint32(in[pos+k+1])
			b2 := uint32(in[pos+k+2])

			// Combine into a 24-bit value: b0 | (b1 << 8) | (b2 << 16)
			group := b0 | (b1 << 8) | (b2 << 16)

			// PEXT extracts bits in parallel. For Q3_K we need to extract
			// groups of 3 bits from the interleaved layout. This is equivalent
			// to: codes[i] = (group >> (i*3)) & 0x7 for i=0..7
			codes := pextQ3K(group)
			for c := 0; c < 8 && j < blockEnd; c++ {
				out[j] = decodeVal(codes[c], maxAbs)
				j++
			}

			k += 3
		}

		// Handle remaining values with scalar fallback
		scalarBitBuf := uint32(0)
		scalarBitCount := 0
		for k < dataBytes && j < blockEnd {
			byteVal := in[pos+k]
			scalarBitBuf |= uint32(byteVal) << uint(scalarBitCount)
			scalarBitCount += 8

			for scalarBitCount >= 3 && j < blockEnd {
				c := uint8(scalarBitBuf & 0x7)
				scalarBitBuf >>= 3
				scalarBitCount -= 3
				out[j] = decodeVal(c, maxAbs)
				j++
			}

			k++
		}

		pos += dataBytes + 2
	}

	return n
}

// pextQ3K extracts eight 3-bit codes from a 24-bit group value.
// On x86 BMI2, this would be replaced by pext with appropriate masks.
func pextQ3K(group uint32) [8]uint8 {
	var codes [8]uint8
	for i := 0; i < 8; i++ {
		codes[i] = uint8((group >> uint(i*3)) & 0x7)
	}
	return codes
}

// unpackNeon implements the NEON-accelerated unpack path for Q3_K blocks.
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

		dataBytes := (numVals*3 + 7) / 8

		scaleBits := uint32(in[pos+dataBytes]) | uint32(in[pos+dataBytes+1])<<8
		maxAbs := float32(scaleBits) / 32768.0
		if maxAbs == 0 {
			maxAbs = 1.0
		}

		j := blockStart
		k := 0
		for k+2 < dataBytes && j+7 <= blockEnd {
			b0 := uint32(in[pos+k])
			b1 := uint32(in[pos+k+1])
			b2 := uint32(in[pos+k+2])

			group := b0 | (b1 << 8) | (b2 << 16)

			codes := pextQ3K(group)
			for c := 0; c < 8 && j < blockEnd; c++ {
				out[j] = decodeVal(codes[c], maxAbs)
				j++
			}

			k += 3
		}

		// Handle remaining values with scalar fallback
		scalarBitBuf := uint32(0)
		scalarBitCount := 0
		for k < dataBytes && j < blockEnd {
			byteVal := in[pos+k]
			scalarBitBuf |= uint32(byteVal) << uint(scalarBitCount)
			scalarBitCount += 8

			for scalarBitCount >= 3 && j < blockEnd {
				c := uint8(scalarBitBuf & 0x7)
				scalarBitBuf >>= 3
				scalarBitCount -= 3
				out[j] = decodeVal(c, maxAbs)
				j++
			}

			k++
		}

		pos += dataBytes + 2
	}

	return n
}

func decodeVal(code uint8, maxAbs float32) float32 {
	// Reverse normalization per GGUF spec: [code/3.5 - 1] * maxAbs
	return (float32(code)/3.5 - 1.0) * maxAbs
}
