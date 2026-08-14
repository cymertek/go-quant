package f32_test

import (
	"fmt"
	"sort"
	f32 "github.com/cymertek/go-quant/f32"
)

// ExampleQuants demonstrates iterating over all available quantization formats.
func ExampleQuants() {
	fmt.Println("Available f32 quantization formats:")
	names := make([]string, 0, len(f32.Quants))
	for n := range f32.Quants {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, name := range names {
		qfmt := f32.Quants[name]
		fmt.Printf("  %-10s bit=%d block_based=%v\n", name, qfmt.BitWidth, qfmt.BlockBased)
	}
	// Output:
	// Available f32 quantization formats:
	//   bf16       bit=16 block_based=false
	//   fp16       bit=16 block_based=false
	//   fp4        bit=4 block_based=false
	//   fp6e2m3    bit=6 block_based=false
	//   fp6e3m2    bit=6 block_based=false
	//   fp8e4m3    bit=8 block_based=false
	//   fp8e5m2    bit=8 block_based=false
	//   fp8e5m4    bit=8 block_based=false
	//   fp8e8m0    bit=8 block_based=false
	//   nvfp4      bit=4 block_based=false
	//   q1_k       bit=1 block_based=true
	//   q2_k       bit=2 block_based=true
	//   q3_k       bit=3 block_based=true
	//   q4_0       bit=4 block_based=true
	//   q5_0       bit=5 block_based=true
	//   q8_0       bit=8 block_based=true
}

// ExampleQuantBytes shows constant byte values for encoding 1.5 in each format.
func ExampleQuantBytes() {
	fmt.Println("Byte value of encoding 1.5:")
	for _, name := range f32.AllFormats() {
		if b, ok := f32.QuantBytes[name]; ok {
			fmt.Printf("  %-10s -> %d (0x%02x)\n", name, b, b)
		}
	}
	// Output:
	// Byte value of encoding 1.5:
	//   fp4        -> 3 (0x03)
	//   fp6e2m3    -> 12 (0x0c)
	//   fp6e3m2    -> 14 (0x0e)
	//   fp8e4m3    -> 60 (0x3c)
	//   fp8e5m2    -> 62 (0x3e)
	//   fp8e5m4    -> 248 (0xf8)
	//   fp8e8m0    -> 125 (0x7d)
	//   nvfp4      -> 3 (0x03)
	//   q1_k       -> 1 (0x01)
	//   q2_k       -> 3 (0x03)
	//   q3_k       -> 7 (0x07)
	//   q4_0       -> 15 (0x0f)
	//   q5_0       -> 31 (0x1f)
	//   q8_0       -> 255 (0xff)
}

// ExampleQuantUint16Bytes shows uint16 codes for BF16 and FP16 formats.
func ExampleQuantUint16Bytes() {
	fmt.Println("Uint16 code of encoding 1.5:")
	for _, name := range f32.AllFormats() {
		if b, ok := f32.QuantUint16Bytes[name]; ok {
			fmt.Printf("  %-10s -> %d (0x%04x)\n", name, b, b)
		}
	}
	// Output:
	// Uint16 code of encoding 1.5:
	//   bf16       -> 16320 (0x3fc0)
	//   fp16       -> 15872 (0x3e00)
}
