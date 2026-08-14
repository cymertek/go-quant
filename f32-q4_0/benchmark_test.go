package f32_q4_0_test

import (
	"bytes"
	"math/rand"
	"testing"
	f32_q4_0 "github.com/cymertek/go-quant/f32-q4_0"
)

// BenchmarkPack benchmarks the bulk Pack function.
func BenchmarkPack(b *testing.B) {
	input := make([]float32, 1024*32) // 32K values (1024 blocks)
	for i := range input {
		input[i] = rand.Float32()*2 - 1
	}
	out := make([]uint8, len(input)*2)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		f32_q4_0.Pack(input, out)
	}
}

// BenchmarkUnpack benchmarks the bulk Unpack function.
func BenchmarkUnpack(b *testing.B) {
	input := make([]float32, 1024*32) // 32K values (1024 blocks)
	for i := range input {
		input[i] = rand.Float32()*2 - 1
	}
	outBuf := make([]uint8, len(input)*2)
	nBytes := f32_q4_0.Pack(input, outBuf)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		f32_q4_0.Unpack(outBuf[:nBytes], input[:])
	}
}

// BenchmarkReaderRead benchmarks the io.Reader Read method.
func BenchmarkReaderRead(b *testing.B) {
	input := make([]float32, 1024*32) // 32K values (1024 blocks)
	for i := range input {
		input[i] = rand.Float32()*2 - 1
	}
	outBuf := make([]uint8, len(input)*2)
	nBytes := f32_q4_0.Pack(input, outBuf)

	reader := f32_q4_0.NewReader(bytes.NewReader(outBuf[:nBytes]))
	buf := make([]float32, 32) // one block at a time

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		reader.Read(buf)
	}
}

// BenchmarkReaderPartialRead benchmarks reading partial blocks.
func BenchmarkReaderPartialRead(b *testing.B) {
	input := make([]float32, 1024*32) // 32K values (1024 blocks)
	for i := range input {
		input[i] = rand.Float32()*2 - 1
	}
	outBuf := make([]uint8, len(input)*2)
	nBytes := f32_q4_0.Pack(input, outBuf)

	reader := f32_q4_0.NewReader(bytes.NewReader(outBuf[:nBytes]))
	buf := make([]float32, 8) // read 8 values at a time (partial block)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		reader.Read(buf)
	}
}

// TestRoundTrip verifies that Pack/Unpack round-trips within quantization tolerance.
func TestRoundTrip(t *testing.T) {
	input := make([]float32, 1024*32) // 32K values (1024 blocks)
	for i := range input {
		input[i] = float32(i)*0.00001 - 0.1 // values from -0.1 to ~0.1 (well within Q4_0 range)
	}

	outBuf := make([]uint8, len(input)*2)
	nBytes := f32_q4_0.Pack(input, outBuf)
	if nBytes < 0 {
		t.Fatal("Pack failed")
	}

	decoded := make([]float32, len(input))
	f32_q4_0.Unpack(outBuf[:nBytes], decoded)

	// Q4_0 has ~6% quantization error (1/15 steps per block)
	maxError := float32(0.02) // 2% tolerance for rounding
	for i := range input {
		diff := abs(decoded[i] - input[i])
		if diff > maxError {
			t.Errorf("Round-trip error too large at index %d: got %.6f want %.6f (diff=%.6f)", i, decoded[i], input[i], diff)
		}
	}
}

func abs(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}

// TestReaderPartialRead verifies that partial reads work correctly.
func TestReaderPartialRead(t *testing.T) {
	input := make([]float32, 32) // one full block
	for i := range input {
		input[i] = float32(i)*0.1 - 1.5
	}

	outBuf := make([]uint8, len(input)*2)
	nBytes := f32_q4_0.Pack(input, outBuf)
	if nBytes < 0 {
		t.Fatal("Pack failed")
	}

	reader := f32_q4_0.NewReader(bytes.NewReader(outBuf[:nBytes]))
	buf := make([]float32, 8) // read partial block

	var decoded []float32
	for {
		n := reader.Read(buf)
		if n < 0 {
			break // error or EOF
		}
		if n == 0 {
			break
		}
		decoded = append(decoded, buf[:n]...)
		if len(decoded) >= 32 {
			break
		}
	}

	if len(decoded) != 32 {
		t.Errorf("Expected 32 decoded values, got %d", len(decoded))
		return
	}

	// Verify round-trip within quantization tolerance (Q4_0 has ~6% error)
	maxError := float32(0.15) // 15% tolerance for Q4_0 quantization
	for i := range input {
		diff := abs(decoded[i] - input[i])
		if diff > maxError {
			t.Errorf("Round-trip error too large at index %d: got %.6f want %.6f (diff=%.6f)", i, decoded[i], input[i], diff)
		}
	}
}
