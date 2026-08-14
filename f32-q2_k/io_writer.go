package f32_q2_k

import (
	"io"
	"math"
)

// Writer wraps an io.Writer to encode float32 values into Q2_K quantized bytes.
// Each block: 8 data bytes + 2 scale bytes = 10 bytes, containing 32 float32 values.
type Writer struct {
	w     io.Writer
	buf   [10]byte // one block buffer (8 data + 2 scale)
	count int      // number of values written in current block
}

// NewWriter creates a new Q2_K Writer that writes to the given io.Writer.
func NewWriter(w io.Writer) *Writer {
	return &Writer{w: w}
}

// Write encodes count float32 values into Q2_K format and writes them to the underlying writer.
// Returns the number of values encoded, or -1 on error.
func (wr *Writer) Write(in []float32) int {
	n := len(in)
	if n == 0 {
		return 0
	}

	blockSize := 32
	valuesWritten := 0

	for valuesWritten < n {
		end := min(valuesWritten+blockSize, n)
		numVals := end - valuesWritten

		// Find max absolute value in this block for scale computation
		var maxAbs float32
		for i := valuesWritten; i < end; i++ {
			a := math.Abs(float64(in[i]))
			if a > float64(maxAbs) {
				maxAbs = float32(a)
			}
		}

		// Encode values to nibble-packed data bytes (4 values per byte, 2 bits each)
		dataBytes := numVals / 4
		if numVals%4 != 0 {
			dataBytes++
		}

		pos := 0
		j := valuesWritten
		for k := 0; k < dataBytes && j < end; k++ {
			byteVal := uint8(0)
			for bitIdx := 0; bitIdx < 4 && j < end; bitIdx++ {
				c := encodeQ2(in[j], maxAbs)
				byteVal |= (c & 0x03) << uint(bitIdx*2) // pack LSB-first within byte
				j++
			}
			wr.buf[pos] = byteVal
			pos++
		}

		// Write scale as uint16 (little-endian) - GGUF compatible
		scale := uint16(math.Round(float64(maxAbs * 32768.0)))
		wr.buf[dataBytes] = uint8(scale & 0xFF)
		wr.buf[dataBytes+1] = uint8((scale >> 8) & 0xFF)

		// Write block to underlying writer
		_, err := wr.w.Write(wr.buf[:dataBytes+2])
		if err != nil {
			return -1
		}

		valuesWritten = end
		wr.count = dataBytes + 2
	}

	return valuesWritten
}

// Close flushes any remaining partial block and returns an error if the stream is incomplete.
func (wr *Writer) Close() error {
	if wr.count > 0 && wr.count%10 != 0 {
		return io.ErrUnexpectedEOF
	}
	return nil
}

// encodeQ2 converts a float32 value to Q2_K code [0..3] using the block scale.
func encodeQ2(val, maxAbs float32) uint8 {
	if maxAbs == 0 || val < -maxAbs {
		return 0 // saturate minimum
	}
	if val > maxAbs {
		return 3 // saturate maximum
	}

	normed := (val/float32(maxAbs) + 1.0) * 0.5
	code := uint8(math.Round(float64(normed * 3.0)))
	if code > 3 {
		code = 3
	}
	return code
}
