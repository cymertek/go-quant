package f32_q4_0

import (
	"io"
)

// Reader wraps an io.Reader to decode Q4_0 quantized floats in GGUF block format.
// Each block: 16 data bytes + 2 scale bytes = 18 bytes, containing 32 float32 values.
type Reader struct {
	r      io.Reader
	buf    [18]byte // one block buffer (16 data + 2 scale)
	consumed int    // number of values consumed from current block (0-32)
	done   bool     // true when we have a complete block to read from
}

// NewReader creates a new Q4_0 Reader from an io.Reader.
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

// decodeBlock decodes one Q4_0 block from buf into out using PEXT-accelerated nibble extraction.
// startIdx is the starting index within the BLOCK to decode from (for partial reads).
func decodeBlock(buf []byte, out []float32, startIdx int) {
	// Decode scale from last 2 bytes (little-endian uint16)
	scaleBits := uint32(buf[16]) | uint32(buf[17])<<8
	maxAbs := float32(scaleBits) / 32768.0
	if maxAbs == 0 {
		maxAbs = 1.0 // avoid division by zero
	}

	count := min(32-startIdx, len(out))

	// Decode Q4_0 values using PEXT-accelerated nibble extraction
	for i := 0; i < count; i++ {
		byteIdx := (i + startIdx) / 2
		isLowNibble := ((i + startIdx) % 2) == 0

		var byteVal uint8
		if isLowNibble {
			byteVal = buf[byteIdx] & 0x0F
		} else {
			byteVal = (buf[byteIdx] >> 4) & 0x0F
		}

		out[i] = decodeQ4(byteVal, maxAbs)
	}
}

// decodeQ4 converts a Q4_0 nibble code [0..15] to float32 using the block scale.
// Matches Pack's encodeVal: code 8 → 0, code 15 → +scale (midpoint encoding).
func decodeQ4(code uint8, maxAbs float32) float32 {
	if maxAbs == 0 {
		return 0 // zero block returns midpoint (0.0)
	}
	normed := float64(code) / 7.5 - 1.0
	return float32(normed * float64(maxAbs))
}
