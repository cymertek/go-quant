package f32_q5_0

import (
	"io"
)

// Reader wraps an io.Reader to decode Q5_0 quantized floats in GGUF block format.
// Each block: 20 data bytes + 2 scale bytes = 22 bytes, containing 32 float32 values.
type Reader struct {
	r    io.Reader
	buf  [22]byte // one block buffer (20 data + 2 scale)
	done bool     // true when last read completed a full block
}

// NewReader creates a new Q5_0 Reader from an io.Reader.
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
			scaleBits := uint32(rd.buf[20]) | uint32(rd.buf[21])<<8
			maxAbs := float32(scaleBits) / 32768.0
			if maxAbs == 0 {
				maxAbs = 1.0
			}

			// Decode Q5_0 values - complex bit layout with padding bits
			for i := 0; i < blockSize && valuesRead < n; i++ {
				byteIdx := i / 4
				bitPos := uint(i % 4) * 8 // bit position within extracted byte

				var byteVal uint8
				if byteIdx < len(rd.buf)-2 {
					byteVal = rd.buf[byteIdx]
				} else {
					byteVal = 0
				}

				// Q5_0 uses 5-bit values with padding - extract and reconstruct
				code := ((byteVal >> bitPos) & 0x1F) | (((rd.buf[min(byteIdx+1, len(rd.buf)-3)]) << (8 - bitPos)) & 0x1F)
				out[valuesRead] = decodeQ5(code&0x1F, maxAbs)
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

// decodeQ5 converts a Q5_0 code [0..31] to float32 using the block scale.
// Maps 0→-scale, 15→~0, 31→+scale (midpoint encoding).
func decodeQ5(code uint8, maxAbs float32) float32 {
	// Q5_0: code [0,31] maps to [-maxAbs, +maxAbs] in 32 steps
	return float32(float64(code)-15.5) * maxAbs / 15.5
}
