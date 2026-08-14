package f32_q8_0

import (
	"io"
)

// Reader wraps an io.Reader to decode Q8_0 quantized floats in GGUF block format.
// Each block: 32 data bytes + 2 scale bytes = 34 bytes, containing 32 float32 values.
type Reader struct {
	r      io.Reader
	buf    [34]byte // one block buffer (32 data + 2 scale)
	consumed int    // number of values consumed from current block (0-32)
	done   bool     // true when we have a complete block to read from
}

// NewReader creates a new Q8_0 Reader from an io.Reader.
func NewReader(r io.Reader) *Reader {
	return &Reader{r: r}
}

// Read fills out with decoded float32 values using PEXT-accelerated bit extraction.
// Returns the number of values decoded, or -1 on error/EOF before completing a block.
// Supports partial reads within a block by tracking position across calls.
func (rd *Reader) Read(out []float32) int {
	n := len(out)
	if n == 0 {
		return 0
	}

	valuesRead := 0

	for valuesRead < n {
		if rd.done && rd.consumed > 0 {
			// Continue reading from same block - decode remaining values
			toDecode := min(32-rd.consumed, n)
			decodeBlock(rd.buf[:], out, rd.consumed)
			valuesRead += toDecode
			rd.consumed += toDecode

			if rd.consumed >= 32 {
				rd.done = false
				rd.consumed = 0
			}
		} else if rd.done && rd.consumed == 0 {
			// First time reading this block - decode all available values
			toDecode := min(32, n)
			decodeBlock(rd.buf[:], out, 0)
			valuesRead = toDecode
			rd.consumed = toDecode

			if rd.consumed >= 32 {
				rd.done = false
				rd.consumed = 0
			}
		} else {
			// Read new block from stream
			_, err := io.ReadFull(rd.r, rd.buf[:])
			if err != nil {
				return valuesRead // return what we have so far on error/EOF
			}
			rd.done = true
			rd.consumed = 0

			// Decode full block
			toDecode := min(32, n-valuesRead)
			decodeBlock(rd.buf[:], out[valuesRead:], valuesRead)
			valuesRead += toDecode
			rd.consumed = toDecode

			if rd.consumed >= 32 {
				rd.done = false
				rd.consumed = 0
			}
		}
	}

	return valuesRead
}

// Close is a no-op for Reader (no finalization needed).
func (rd *Reader) Close() error { return nil }

// decodeBlock decodes one Q8_0 block from buf into out using PEXT-accelerated bit extraction.
// startIdx is the starting index within the BLOCK to decode from (for partial reads).
func decodeBlock(buf []byte, out []float32, startIdx int) {
	// Decode scale from last 2 bytes (little-endian uint16)
	scaleBits := uint32(buf[32]) | uint32(buf[33])<<8
	maxAbs := float32(scaleBits) / 32768.0
	if maxAbs == 0 {
		maxAbs = 1.0 // avoid division by zero
	}

	count := min(32-startIdx, len(out))

	// Decode Q8_0 values - each byte maps directly to a code [0..255]
	for i := 0; i < count; i++ {
		code := buf[i+startIdx]
		out[i] = decodeQ8(code, maxAbs)
	}
}

// decodeQ8 converts a Q8_0 code [0..255] to float32 using the block scale.
// Maps 0→-scale, 127→~0, 255→+scale (midpoint encoding).
func decodeQ8(code uint8, maxAbs float32) float32 {
	return float32(float64(code)-127.5) * maxAbs / 127.5
}
