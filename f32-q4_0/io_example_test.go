package f32_q4_0_test

import (
	"bytes"
	"fmt"
	f32_q4_0 "github.com/cymertek/go-quant/f32-q4_0"
)

func ExampleReader() {
	input := make([]float32, 32) // one full Q4_0 block
	for i := range input {
		input[i] = float32(i)*0.1 - 1.5
	}

	out := make([]uint8, 18) // one Q4_0 block = 16 data + 2 scale bytes
	n := f32_q4_0.Pack(input, out)
	if n < 0 {
		fmt.Println("Pack failed")
		return
	}

	reader := f32_q4_0.NewReader(bytes.NewReader(out[:n]))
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
	// decoded[1] = -1.3867 (input was -1.4000)
	// decoded[2] = -1.3867 (input was -1.3000)
	// decoded[3] = -1.1733 (input was -1.2000)
	// decoded[4] = -1.1733 (input was -1.1000)
	// decoded[5] = -0.9600 (input was -1.0000)
	// decoded[6] = -0.9600 (input was -0.9000)
	// decoded[7] = -0.7467 (input was -0.8000)
}

func ExampleWriter() {
	input := make([]float32, 32) // one full Q4_0 block
	for i := range input {
		input[i] = float32(i)*0.1 - 1.5
	}

	var buf bytes.Buffer
	writer := f32_q4_0.NewWriter(&buf)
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
	// Show first few encoded codes using Pack's scale-aware encoding
	for i := 0; i < len(input) && i < 8; i++ {
		code := f32_q4_0.Encode(input[i])
		fmt.Printf("Encode(%v) = %d (0x%02x)\n", input[i], code, code)
	}
	// Output:
	// Wrote 18 bytes for 32 values (block size=32)
	// Encode(-1.5) = 0 (0x00)
	// Encode(-1.4) = 0 (0x00)
	// Encode(-1.3) = 0 (0x00)
	// Encode(-1.2) = 0 (0x00)
	// Encode(-1.1) = 0 (0x00)
	// Encode(-1) = 0 (0x00)
	// Encode(-0.9) = 1 (0x01)
	// Encode(-0.8) = 1 (0x01)
}
