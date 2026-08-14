package f32_q3_k_test

import (
	"fmt"
	"github.com/cymertek/go-quant/f32-q3_k"
)

func ExamplePack() {
	input := []float32{-1.0, -0.5, 0.0, 0.5, 1.0}
	out := make([]uint8, 14) // blockSize=32 → ceil(5/32)*14 = 14 bytes
	n := f32_q3_k.Pack(input, out)

	fmt.Printf("Pack returned %d bytes\n", n)
	for i := 0; i < n && i < 14; i++ {
		fmt.Printf("out[%d] = 0x%02x\n", i, out[i])
	}
	// Output: Pack returned 14 bytes
	// out[0] = 0x10
	// out[1] = 0x7b
	// out[2] = 0x00
	// out[3] = 0x80
	// out[4] = 0x00
	// out[5] = 0x00
	// out[6] = 0x00
	// out[7] = 0x00
	// out[8] = 0x00
	// out[9] = 0x00
	// out[10] = 0x00
	// out[11] = 0x00
	// out[12] = 0x00
	// out[13] = 0x00
}

func ExampleUnpack() {
	input := []uint8{0x10, 0x7b, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}
	out := make([]float32, 5)
	n := f32_q3_k.Unpack(input, out)

	fmt.Printf("Unpack returned %d values\n", n)
	for i := 0; i < n && i < 5; i++ {
		fmt.Printf("out[%d] = %v\n", i, out[i])
	}
	// Output: Unpack returned 5 values
	// out[0] = -1
	// out[1] = -0.4285714
	// out[2] = 0.1428572
	// out[3] = 0.42857146
	// out[4] = 1
}

func ExampleEncode() {
	vals := []float32{-1.0, -0.5, 0.0, 0.5, 1.0}
	for _, v := range vals {
		code := f32_q3_k.Encode(v)
		fmt.Printf("Encode(%v) = %d\n", v, code)
	}
	// Output: Encode(-1) = 0
	// Encode(-0.5) = 2
	// Encode(0) = 4
	// Encode(0.5) = 5
	// Encode(1) = 7
}

func ExampleDecode() {
	codes := []uint8{0, 2, 4, 5, 7}
	for _, c := range codes {
		v := f32_q3_k.Decode(c)
		fmt.Printf("Decode(%d) = %v\n", c, v)
	}
	// Output: Decode(0) = -1
	// Decode(2) = -0.4285714
	// Decode(4) = 0.1428572
	// Decode(5) = 0.42857146
	// Decode(7) = 1
}
