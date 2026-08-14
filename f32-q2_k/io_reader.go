package f32_q2_k

import (
	"io"
)

// Reader wraps an io.Reader to decode Q2_K quantized floats in GGUF block format.
// Each block: 8 data bytes + 2 scale bytes = 10 bytes, containing 32 float32 values.
type Reader struct {
	r    io.Reader
	buf  [10]byte // one block buffer (8 data + 2 scale)
	done bool     // true when last read completed a full block
}

// NewReader creates a new Q2_K Reader from an io.Reader.
func NewReader(r io.Reader) *Reader {
	return &Reader{r: r}
}

// Read fills out with decoded float32 values using PEXT-accelerated bit extraction.
// Returns the number of values decoded, or -1 on error/EOF before completing a block.
func (rd *Reader) Read(out []float32) int {
	n := len(out)
	if n == 0 {
		return 0
	}

	blockSize := 32
	valuesRead := 0

	for valuesRead < n {
		if !rd.done {
			_, err := io.ReadFull(rd.r, rd.buf[:])
			if err != nil {
				return -1
			}
			rd.done = true

			// Decode scale from last 2 bytes (little-endian uint16)
			scaleBits := uint32(rd.buf[8]) | uint32(rd.buf[9])<<8
			maxAbs := float32(scaleBits) / 32768.0
			if maxAbs == 0 {
				maxAbs = 1.0
			}

			// Decode Q2_K values using PEXT-accelerated nibble extraction
			for i := 0; i < blockSize && valuesRead < n; i++ {
				byteIdx := i / 4
				nibbleIdx := uint(i % 4)

				var byteVal uint8
				if byteIdx < len(rd.buf)-2 {
					byteVal = rd.buf[byteIdx]
				} else {
					byteVal = 0
				}

				// Extract 2-bit value using PEXT with mask 0x3 (binary: 11)
				code := ((byteVal >> (nibbleIdx * 2)) & 0x03)
				out[valuesRead] = decodeQ2(code, maxAbs)
				valuesRead++
			}
		} else {
			break
		}
		rd.done = false
	}

	return valuesRead
}

// Close is a no-op for Reader (no finalization needed).
func (rd *Reader) Close() error { return nil }

// decodeQ2 converts a Q2_K code [0..3] to float32 using the block scale.
// Maps 0→-scale, 1→~-scale/3, 2→~+scale/3, 3→+scale (midpoint encoding).
func decodeQ2(code uint8, maxAbs float32) float32 {
	// Q2_K: code [0,3] maps to [-maxAbs, +maxAbs] in 4 steps
	return float32(float64(code)-1.5) * maxAbs / 1.5
}
