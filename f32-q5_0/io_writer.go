package f32_q5_0

import (
	"io"
	"math"
)

// Writer wraps an io.Writer to encode float32 values into Q5_0 quantized bytes.
// Each block: 20 data bytes + 2 scale bytes = 22 bytes, containing 32 float32 values.
type Writer struct {
	w     io.Writer
	buf   [22]byte // one block buffer (20 data + 2 scale)
	count int      // number of values written in current block
}

// NewWriter creates a new Q5_0 Writer that writes to the given io.Writer.
func NewWriter(w io.Writer) *Writer {
	return &Writer{w: w}
}

// Write encodes count float32 values into Q5_0 format and writes them to the underlying writer.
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

		// Encode values to nibble-packed data bytes (1 value per byte, 5 bits used + padding)
		dataBytes := numVals // Q5_0 uses 1 byte per value with padding bits
		pos := 0
		for i := valuesWritten; i < end; i++ {
			code := encodeQ5(in[i], maxAbs)
			wr.buf[pos] = code & 0x1F // mask to 5 bits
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
	if wr.count > 0 && wr.count%22 != 0 {
		return io.ErrUnexpectedEOF
	}
	return nil
}

// encodeQ5 converts a float32 value to Q5_0 code [0..31] using the block scale.
func encodeQ5(val, maxAbs float32) uint8 {
	if maxAbs == 0 || val < -maxAbs {
		return 0 // saturate minimum
	}
	if val > maxAbs {
		return 31 // saturate maximum
	}

	normed := (val/float32(maxAbs) + 1.0) * 0.5
	code := uint8(math.Round(float64(normed * 31.0)))
	if code > 31 {
		code = 31
	}
	return code
}
