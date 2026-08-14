package f64_q8_0_test

import (
	"fmt"
	"github.com/cymertek/go-quant/f64-q8_0"
)

func ExamplePack() {
	input := []float64{-1.0, -0.5, 0.0, 0.5, 1.0}
	outSize := ((len(input)+31)/32 * (32 + 2))
	if outSize < len(input) {
		outSize = len(input)
	}
	out := make([]uint8, outSize)
	n := f64_q8_0.Pack(input, out)

	fmt.Printf("Pack returned %d bytes\n", n)
	for i := 0; i < n && i < 10; i++ {
		fmt.Printf("out[%d] = 0x%02x\n", i, out[i])
	}
	// Output: Pack returned 34 bytes
	// out[0] = 0x00
	// out[1] = 0x40
	// out[2] = 0x80
	// out[3] = 0xbf
	// out[4] = 0xff
	// out[5] = 0x00
	// out[6] = 0x80
	// out[7] = 0x00
	// out[8] = 0x00
	// out[9] = 0x00
}

func ExampleUnpack() {
	input := []uint8{0x00, 0x40, 0x80, 0xbf, 0xff, 0x00, 0x80, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00}
	out := make([]float64, 5)
	n := f64_q8_0.Unpack(input, out)

	fmt.Printf("Unpack returned %d values\n", n)
	for i := 0; i < n && i < 5; i++ {
		fmt.Printf("out[%d] = %v\n", i, out[i])
	}
	// Output: Unpack returned 5 values
	// out[0] = -1
	// out[1] = -0.4980392156862745
	// out[2] = 0.0039215686274509665
	// out[3] = 0.4980392156862745
	// out[4] = 1
}

func ExampleEncode() {
	vals := []float64{-1.0, -0.5, 0.0, 0.5, 1.0}
	for _, v := range vals {
		code := f64_q8_0.Encode(v)
		fmt.Printf("Encode(%v) = %d\n", v, code)
	}
	// Output: Encode(-1) = 0
	// Encode(-0.5) = 64
	// Encode(0) = 128
	// Encode(0.5) = 191
	// Encode(1) = 255
}

func ExampleDecode() {
	codes := []uint8{0, 64, 128, 191, 255}
	for _, c := range codes {
		v := f64_q8_0.Decode(c)
		fmt.Printf("Decode(%d) = %v\n", c, v)
	}
	// Output: Decode(0) = -1
	// Decode(64) = -0.4980392
	// Decode(128) = 0.003921628
	// Decode(191) = 0.49803925
	// Decode(255) = 1
}
