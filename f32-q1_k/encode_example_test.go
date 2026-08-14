package f32_q1_k_test

import (
	"fmt"
	"github.com/cymertek/go-quant/f32-q1_k"
)

func ExamplePack() {
	input := []float32{-1.0, -0.5, 0.0, 0.5, 1.0}
	out := make([]uint8, len(input)*2)
	n := f32_q1_k.Pack(input, out)

	fmt.Printf("Pack returned %d bytes\n", n)
	for i := 0; i < n && i < 6; i++ {
		fmt.Printf("out[%d] = 0x%02x\n", i, out[i])
	}
	// Output: Pack returned 6 bytes
	// out[0] = 0x1c
	// out[1] = 0x00
	// out[2] = 0x80
	// out[3] = 0x00
	// out[4] = 0x00
	// out[5] = 0x00
}

func ExampleUnpack() {
	input := []uint8{0x1c, 0x00, 0x80, 0x00, 0x00, 0x00}
	out := make([]float32, 5)
	n := f32_q1_k.Unpack(input, out)

	fmt.Printf("Unpack returned %d values\n", n)
	for i := 0; i < n && i < 5; i++ {
		fmt.Printf("out[%d] = %v\n", i, out[i])
	}
	// Output: Unpack returned 5 values
	// out[0] = -1
	// out[1] = -1
	// out[2] = 1
	// out[3] = 1
	// out[4] = 1
}

func ExampleEncode() {
	vals := []float32{-1.0, -0.5, 0.0, 0.5, 1.0}
	for _, v := range vals {
		code := f32_q1_k.Encode(v)
		fmt.Printf("Encode(%v) = %d\n", v, code)
	}
	// Output: Encode(-1) = 0
	// Encode(-0.5) = 0
	// Encode(0) = 1
	// Encode(0.5) = 1
	// Encode(1) = 1
}

func ExampleDecode() {
	codes := []uint8{0, 1}
	for _, c := range codes {
		v := f32_q1_k.Decode(c)
		fmt.Printf("Decode(%d) = %v\n", c, v)
	}
	// Output: Decode(0) = -0.5
	// Decode(1) = 0.5
}
