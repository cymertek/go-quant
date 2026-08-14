package f32_q4_0

import (
	"io"
)

// Writer wraps an io.Writer to encode float32 values into Q4_0 quantized bytes.
// Each block: 16 data bytes + 2 scale bytes = 18 bytes, containing 32 float32 values.
type Writer struct {
	w     io.Writer
	buf   [18]byte // one block buffer (16 data + 2 scale)
	count int      // number of values written in current block
}

// NewWriter creates a new Q4_0 Writer that writes to the given io.Writer.
func NewWriter(w io.Writer) *Writer {
	return &Writer{w: w}
}

// Write encodes count float32 values into Q4_0 format and writes them to the underlying writer.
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

		// Use Pack to encode the block (handles scale computation and nibble packing)
		dataBytes := numVals / 2
		if numVals%2 != 0 {
			dataBytes++
		}
		blockSizeBytes := dataBytes + 2 // +2 for scale

		nWritten := Pack(in[valuesWritten:end], wr.buf[:blockSizeBytes])
		if nWritten < 0 {
			return -1
		}

		// Write block to underlying writer
		_, err := wr.w.Write(wr.buf[:nWritten])
		if err != nil {
			return -1
		}

		valuesWritten = end
		wr.count += nWritten
	}

	return valuesWritten
}

// Close flushes any remaining partial block and returns an error if the stream is incomplete.
func (wr *Writer) Close() error {
	if wr.count > 0 && wr.count%18 != 0 {
		return io.ErrUnexpectedEOF
	}
	return nil
}

