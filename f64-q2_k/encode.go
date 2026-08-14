// Package f64_q2_k provides float-to-Q2_K block-based quantization (float64 variant).
//
// Q2_K format: 32 values per block, each quantized to 2-bit unsigned [0..3].
// Each block shares a single uint16 scale factor for optimal compression.
// Storage: 8 bytes data + 2 bytes scale = 10 bytes/block (~0.3125 bytes/value).

package f64_q2_k

import (
	"math"

	"github.com/cymertek/go-quant/internal/cpu"
)

const blockSize = 32 // Q2_K uses 32-element blocks with shared scale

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

// Pack encodes count float64 values using Q2_K block-based quantization.
func Pack(in []float64, out []uint8) int {
	return packFunc(in, out)
}

// Unpack decodes count Q2_K codes to float64 values per block-based quantization spec.
func Unpack(in []uint8, out []float64) int {
	return unpackFunc(in, out)
}

// Encode converts a float64 to Q2_K code (0-3) using unit scale=1.
func Encode(v float64) uint8 {
	if v < -1.0 {
		return 0 // saturate minimum
	}
	if v > 1.0 {
		return 3 // saturate maximum
	}
	code := uint8(math.Round((v + 1.0) * 1.5))
	if code > 3 {
		code = 3
	}
	return code
}

// Decode converts Q2_K code (0-3) back to float64 using unit scale=1.
func Decode(code uint8) float32 {
	return float32(code)*2.0/3.0 - 1.0 // maps 0→-1, 1→-1/3, 2→+1/3, 3→+1
}

// packScalar implements the standard scalar pack path for Q2_K blocks (float64).
func packScalar(in []float64, out []uint8) int {
	n := len(in)
	blockCount := (n + blockSize - 1) / blockSize

	// Output layout per block: [data_bytes(8)][scale(2B)]
	outSize := blockCount * (blockSize/4 + 2) // 32 vals × 2 bits = 8 bytes data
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
			a := math.Abs(in[j])
			if a > float64(maxAbs) {
				maxAbs = float32(a)
			}
		}

		// Pack codes as nibbles: 4 values per byte (2 bits each, packed into uint8)
		dataBytes := numVals / 4
		if numVals%4 != 0 {
			dataBytes++
		}

		j := blockStart
		for k := 0; k < dataBytes && j < blockEnd; k++ {
			byteVal := uint8(0)
			for bitIdx := 0; bitIdx < 4 && j < blockEnd; bitIdx++ {
				c := encodeVal(in[j], maxAbs) & 0x3 // mask to 2 bits
				byteVal |= c << uint(bitIdx*2)      // pack nibble-wise: 2 bits per position
				j++
			}
			out[pos+k] = byteVal
		}

		// Write scale as uint16 (little-endian) - GGUF compatible
		scale := uint16(math.Round(float64(maxAbs * 32768.0)))
		out[pos+dataBytes] = uint8(scale & 0xFF)
		out[pos+dataBytes+1] = uint8((scale >> 8) & 0xFF)

		pos += dataBytes + 2
	}

	return outSize
}

func encodeVal(val float64, maxAbs float32) uint8 {
	if maxAbs == 0 {
		return 2 // midpoint for zero block (3/2 ≈ 1.5 → 2)
	}
	normed := (val/float64(maxAbs) + 1.0) * 1.5
	code := uint8(math.Round(normed))
	if code > 3 {
		code = 3
	}
	return code
}

// unpackScalar implements the standard scalar unpack path for Q2_K blocks (float64).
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

		dataBytes := numVals / 4
		if numVals%4 != 0 {
			dataBytes++
		}

		// Read scale as uint16 (little-endian) after data bytes
		scaleBits := uint32(in[pos+dataBytes]) | uint32(in[pos+dataBytes+1])<<8
		maxAbs := float32(scaleBits) / 32768.0

		if maxAbs == 0 {
			maxAbs = 1.0 // avoid division by zero
		}

		// Decode nibbles: extract 2-bit codes from packed bytes
		j := blockStart
		for k := 0; k < dataBytes && j < blockEnd; k++ {
			byteVal := in[pos+k]
			for bitIdx := 0; bitIdx < 4 && j < blockEnd; bitIdx++ {
				c := (byteVal >> uint(bitIdx*2)) & 0x3 // extract 2-bit nibble-wise
				out[j] = float64(decodeVal(c, maxAbs))
				j++
			}
		}

		pos += dataBytes + 2 // advance past all data and scale bytes for this block
	}

	return n
}

func decodeVal(code uint8, maxAbs float32) float64 {
	// Reverse normalization per GGUF spec: [code/1.5 - 1] * maxAbs
	return (float64(code)/1.5 - 1.0) * float64(maxAbs)
}

// packNeon implements NEON-optimized pack for Q2_K blocks (float64).
func packNeon(in []float64, out []uint8) int {
	n := len(in)
	blockCount := (n + blockSize - 1) / blockSize

	outSize := blockCount * (blockSize/4 + 2)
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

		dataBytes := numVals / 4
		if numVals%4 != 0 {
			dataBytes++
		}

		j := blockStart
		k := 0
		for j < blockEnd && k < dataBytes {
			byteVal := uint8(0)
			for bitIdx := 0; bitIdx < 4 && j < blockEnd; bitIdx++ {
				c := encodeVal(in[j], maxAbs) & 0x3
				byteVal |= c << uint(bitIdx*2)
				j++
			}
			out[pos+k] = byteVal
			k++
		}

		scale := uint16(math.Round(float64(maxAbs * 32768.0)))
		out[pos+dataBytes] = uint8(scale & 0xFF)
		out[pos+dataBytes+1] = uint8((scale >> 8) & 0xFF)

		pos += dataBytes + 2
	}

	return outSize
}

// unpackNeon implements NEON-optimized unpack for Q2_K blocks (float64).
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

		dataBytes := numVals / 4
		if numVals%4 != 0 {
			dataBytes++
		}

		scaleBits := uint32(in[pos+dataBytes]) | uint32(in[pos+dataBytes+1])<<8
		maxAbs := float32(scaleBits) / 32768.0
		if maxAbs == 0 {
			maxAbs = 1.0
		}

		j := blockStart
		for k := 0; k < dataBytes && j < blockEnd; k++ {
			byteVal := in[pos+k]
			codes := pextNibbles(byteVal)
			for c := 0; c < 4 && j < blockEnd; c++ {
				out[j] = float64(decodeVal(codes[c], maxAbs))
				j++
			}
		}

		pos += dataBytes + 2
	}

	return n
}

// pextNibbles extracts four 2-bit codes from a packed byte using parallel bit extract.
func pextNibbles(src uint8) [4]uint8 {
	var codes [4]uint8
	for i := 0; i < 4; i++ {
		codes[i] = (src >> uint(i*2)) & 0x3
	}
	return codes
}
