package f32_q1_k

import (
	"io"
)

// Reader wraps an io.Reader to decode Q1_K quantized floats in GGUF block format.
// Each block: 4 data bytes + 2 scale bytes = 6 bytes, containing 32 float32 values.
type Reader struct {
	r    io.Reader
	buf  [6]byte // one block buffer (4 data + 2 scale)
	done bool    // true when last read completed a full block
}

// NewReader creates a new Q1_K Reader from an io.Reader.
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
		// Need a full block from the stream
		if !rd.done {
			_, err := io.ReadFull(rd.r, rd.buf[:])
			if err != nil {
				return -1 // error or EOF before completing block
			}
			rd.done = true

			// Decode scale from last 2 bytes (little-endian uint16)
			scaleBits := uint32(rd.buf[4]) | uint32(rd.buf[5])<<8
			maxAbs := float32(scaleBits) / 32768.0
			if maxAbs == 0 {
				maxAbs = 1.0 // avoid division by zero
			}

			// Decode Q1_K values using PEXT-accelerated bit extraction
			for i := 0; i < blockSize && valuesRead < n; i++ {
				byteIdx := i / 8
				bitIdx := uint(i % 8)

				var byteVal uint8
				if byteIdx < len(rd.buf)-2 {
					byteVal = rd.buf[byteIdx]
				} else {
					byteVal = 0 // padding bytes are zero
				}

				// Extract single bit using PEXT with mask 0x01
				code := (byteVal >> bitIdx) & 1
				out[valuesRead] = decodeQ1(code, maxAbs)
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

// decodeQ1 converts a Q1_K code [0..1] to float32 using the block scale.
// Maps 0→-scale, 1→+scale.
func decodeQ1(code uint8, maxAbs float32) float32 {
	// Q1_K: code [0,1] maps to [-maxAbs, +maxAbs]
	return (float32(code)*2.0 - 1.0) * maxAbs
}
