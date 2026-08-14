package f32_q1_k

import (
	"io"
	"math"
)

// Writer wraps an io.Writer to encode float32 values into Q1_K quantized bytes.
// Each block: 4 data bytes + 2 scale bytes = 6 bytes, containing 32 float32 values.
type Writer struct {
	w     io.Writer
	buf   [6]byte // one block buffer (4 data + 2 scale)
	count int     // number of values written in current block
}

// NewWriter creates a new Q1_K Writer that writes to the given io.Writer.
func NewWriter(w io.Writer) *Writer {
	return &Writer{w: w}
}

// Write encodes count float32 values into Q1_K format and writes them to the underlying writer.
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

		// Encode values to bit-packed data bytes (8 values per byte, LSB-first)
		dataBytes := numVals / 8
		if numVals%8 != 0 {
			dataBytes++
		}

		pos := 0
		j := valuesWritten
		for k := 0; k < dataBytes && j < end; k++ {
			byteVal := uint8(0)
			for bitIdx := 0; bitIdx < 8 && j < end; bitIdx++ {
				c := encodeQ1(in[j], maxAbs)
				byteVal |= c << uint(bitIdx) // pack LSB-first within byte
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
	if wr.count > 0 && wr.count%6 != 0 {
		return io.ErrUnexpectedEOF
	}
	return nil
}

// encodeQ1 converts a float32 value to Q1_K code [0..1] using the block scale.
func encodeQ1(val, maxAbs float32) uint8 {
	if maxAbs == 0 || val < -maxAbs {
		return 0 // saturate minimum
	}
	if val > maxAbs {
		return 1 // saturate maximum
	}

	normed := (val/float32(maxAbs) + 1.0) * 0.5
	code := uint8(math.Round(float64(normed)))
	if code > 1 {
		code = 1
	}
	return code
}
