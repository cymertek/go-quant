package f32_q1_k_test

import (
	"bytes"
	"fmt"
	f32_q1_k "github.com/cymertek/go-quant/f32-q1_k"
)

func ExampleReader() {
	input := make([]float32, 32) // one full Q1_K block
	for i := range input {
		input[i] = float32(i)*0.1 - 1.5
	}

	out := make([]uint8, 6) // one Q1_K block = 4 data + 2 scale bytes
	n := f32_q1_k.Pack(input, out)
	if n < 0 {
		fmt.Println("Pack failed")
		return
	}

	reader := f32_q1_k.NewReader(bytes.NewReader(out[:n]))
	var decoded []float32
	buf := make([]float32, 32)
	for {
		m := reader.Read(buf)
		if m < 0 {
			break // error or EOF
		}
		if m == 0 {
			break
		}
		decoded = append(decoded, buf[:m]...)
	}

	fmt.Printf("Decoded %d values\n", len(decoded))
	for i := 0; i < len(decoded) && i < 8; i++ {
		fmt.Printf("decoded[%d] = %.4f (input was %.4f)\n", i, decoded[i], input[i])
	}
	// Output:
	// Decoded 32 values
	// decoded[0] = -1.6000 (input was -1.5000)
	// decoded[1] = -1.6000 (input was -1.4000)
	// decoded[2] = -1.6000 (input was -1.3000)
	// decoded[3] = -1.6000 (input was -1.2000)
	// decoded[4] = -1.6000 (input was -1.1000)
	// decoded[5] = -1.6000 (input was -1.0000)
	// decoded[6] = -1.6000 (input was -0.9000)
	// decoded[7] = -1.6000 (input was -0.8000)
}

func ExampleWriter() {
	input := make([]float32, 32) // one full Q1_K block
	for i := range input {
		input[i] = float32(i)*0.1 - 1.5
	}

	var buf bytes.Buffer
	writer := f32_q1_k.NewWriter(&buf)
	n := writer.Write(input)
	if n < 0 {
		fmt.Println("Write failed")
		return
	}
	err := writer.Close()
	if err != nil {
		fmt.Printf("Close error: %v\n", err)
		return
	}

	fmt.Printf("Wrote %d bytes for %d values (block size=%d)\n", buf.Len(), n, 32)
	for i := 0; i < len(input) && i < 8; i++ {
		code := f32_q1_k.Encode(input[i])
		fmt.Printf("Encode(%v) = %d\n", input[i], code)
	}
	// Output:
	// Wrote 6 bytes for 32 values (block size=32)
	// Encode(-1.5) = 0
	// Encode(-1.4) = 0
	// Encode(-1.3) = 0
	// Encode(-1.2) = 0
	// Encode(-1.1) = 0
	// Encode(-1) = 0
	// Encode(-0.9) = 0
	// Encode(-0.8) = 0
}
