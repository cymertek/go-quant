package f64_q2_k_test

import (
	"fmt"
	"github.com/cymertek/go-quant/f64-q2_k"
)

func ExamplePack() {
	input := []float64{-1.0, -0.5, 0.0, 0.5, 1.0}
	out := make([]uint8, len(input)*2)
	n := f64_q2_k.Pack(input, out)

	fmt.Printf("Pack returned %d bytes\n", n)
	for i := 0; i < n && i < 10; i++ {
		fmt.Printf("out[%d] = 0x%02x\n", i, out[i])
	}
	// Output: Pack returned 10 bytes
	// out[0] = 0xa4
	// out[1] = 0x03
	// out[2] = 0x00
	// out[3] = 0x80
	// out[4] = 0x00
	// out[5] = 0x00
	// out[6] = 0x00
	// out[7] = 0x00
	// out[8] = 0x00
	// out[9] = 0x00
}

func ExampleUnpack() {
	input := []uint8{0xa4, 0x03, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}
	out := make([]float64, 5)
	n := f64_q2_k.Unpack(input, out)

	fmt.Printf("Unpack returned %d values\n", n)
	for i := 0; i < n && i < 5; i++ {
		fmt.Printf("out[%d] = %v\n", i, out[i])
	}
	// Output: Unpack returned 5 values
	// out[0] = -1
	// out[1] = -0.33333333333333337
	// out[2] = 0.33333333333333326
	// out[3] = 0.33333333333333326
	// out[4] = 1
}

func ExampleEncode() {
	vals := []float64{-1.0, -0.5, 0.0, 0.5, 1.0}
	for _, v := range vals {
		code := f64_q2_k.Encode(v)
		fmt.Printf("Encode(%v) = %d\n", v, code)
	}
	// Output: Encode(-1) = 0
	// Encode(-0.5) = 1
	// Encode(0) = 2
	// Encode(0.5) = 2
	// Encode(1) = 3
}

func ExampleDecode() {
	codes := []uint8{0, 1, 2, 3}
	for _, c := range codes {
		v := f64_q2_k.Decode(c)
		fmt.Printf("Decode(%d) = %v\n", c, v)
	}
	// Output: Decode(0) = -1
	// Decode(1) = -0.3333333
	// Decode(2) = 0.33333337
	// Decode(3) = 1
}
