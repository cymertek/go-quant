// Package f64 aggregates all float64 quantization formats into a single importable unit.
//
// It exposes a unified Quants map keyed by format name, where each entry contains typed
// Encode/Decode/Pack/Unpack function pointers (nil where inapplicable). Iterate to discover
// every available format without hardcoding package names. FP8 variants accept float32 inputs
// even in the f64 context via their EncodeFloat32 field.
package f64

import (
	"sort"

	f64bf16   "github.com/cymertek/go-quant/f64-bf16"
	f64fp16   "github.com/cymertek/go-quant/f64-fp16"
	f64fp4    "github.com/cymertek/go-quant/f64-fp4"
	f64fp6e2m3 "github.com/cymertek/go-quant/f64-fp6e2m3"
	f64fp6e3m2 "github.com/cymertek/go-quant/f64-fp6e3m2"
	f64fp8e4m3 "github.com/cymertek/go-quant/f64-fp8e4m3"
	f64fp8e5m2 "github.com/cymertek/go-quant/f64-fp8e5m2"
	f64fp8e5m4 "github.com/cymertek/go-quant/f64-fp8e5m4"
	f64fp8e8m0 "github.com/cymertek/go-quant/f64-fp8e8m0"
	f64nvfp4  "github.com/cymertek/go-quant/f64-nvfp4"
	f64q1_k   "github.com/cymertek/go-quant/f64-q1_k"
	f64q2_k   "github.com/cymertek/go-quant/f64-q2_k"
	f64q4_0   "github.com/cymertek/go-quant/f64-q4_0"
	f64q5_0   "github.com/cymertek/go-quant/f64-q5_0"
	f64q8_0   "github.com/cymertek/go-quant/f64-q8_0"

	"github.com/cymertek/go-quant/internal/cpu"
)

// Quant describes a single quantization format. All function pointer fields are nil when the
// operation is not applicable (e.g. bf16 has no uint8 path, Q formats have no scalar Encode).
type Quant struct {
	Name         string // human-readable name (e.g. "Q4_0", "NVFP4")
	BitWidth     int    // number of quantization bits
	BlockBased   bool   // true if Pack/Unpack use block-based layout

	EncodeFloat64 func(float64) uint8  // nil for bf16/fp16 and FP8 variants (use EncodeFloat32 or EncodeUint16 instead)
	Decode        func(uint8) float32  // nil for bf16/fp16
	Pack          func(in []float64, out []uint8) int
	Unpack        func(in []uint8, out []float64) int

	EncodeFloat32 func(float32) uint8  // nil except for FP8 variants (fp8e4m3/5m2/5m4/8m0 accept float32 even in f64 context)
	DecodeUint8   func(uint8) float32  // alias for Decode, kept for symmetry

	EncodeUint16 func(float32) uint16 // nil except for bf16/fp16 (these encode float32 input)
	DecodeUint16 func(uint16) float32 // nil except for bf16/fp16
}

// Quants maps every f64 quantization format name to its function pointers.
var Quants = map[string]*Quant{
	"q1_k":    {Name: "Q1_K", BitWidth: 1, BlockBased: true, EncodeFloat64: f64q1_k.Encode, Decode: f64q1_k.Decode, Pack: f64q1_k.Pack, Unpack: f64q1_k.Unpack},
	"q2_k":    {Name: "Q2_K", BitWidth: 2, BlockBased: true, EncodeFloat64: f64q2_k.Encode, Decode: f64q2_k.Decode, Pack: f64q2_k.Pack, Unpack: f64q2_k.Unpack},
	"q4_0":    {Name: "Q4_0", BitWidth: 4, BlockBased: true, EncodeFloat64: f64q4_0.Encode, Decode: f64q4_0.Decode, Pack: f64q4_0.Pack, Unpack: f64q4_0.Unpack},
	"q5_0":    {Name: "Q5_0", BitWidth: 5, BlockBased: true, EncodeFloat64: f64q5_0.Encode, Decode: f64q5_0.Decode, Pack: f64q5_0.Pack, Unpack: f64q5_0.Unpack},
	"q8_0":    {Name: "Q8_0", BitWidth: 8, BlockBased: true, EncodeFloat64: f64q8_0.Encode, Decode: f64q8_0.Decode, Pack: f64q8_0.Pack, Unpack: f64q8_0.Unpack},
	"fp4":     {Name: "FP4 E2M1", BitWidth: 4, EncodeFloat64: f64fp4.Encode, Decode: f64fp4.Decode},
	"fp6e2m3": {Name: "FP6 E2M3", BitWidth: 6, EncodeFloat64: f64fp6e2m3.Encode, Decode: f64fp6e2m3.Decode},
	"fp6e3m2": {Name: "FP6 E3M2", BitWidth: 6, EncodeFloat64: f64fp6e3m2.Encode, Decode: f64fp6e3m2.Decode},
	"nvfp4":   {Name: "NVFP4", BitWidth: 4, EncodeFloat64: f64nvfp4.Encode, Decode: f64nvfp4.Decode},
	"fp8e4m3": {Name: "FP8 E4M3", BitWidth: 8, EncodeFloat32: f64fp8e4m3.Encode, DecodeUint8: f64fp8e4m3.Decode},
	"fp8e5m2": {Name: "FP8 E5M2", BitWidth: 8, EncodeFloat32: f64fp8e5m2.Encode, DecodeUint8: f64fp8e5m2.Decode},
	"fp8e5m4": {Name: "FP8 E5M4", BitWidth: 8, EncodeFloat32: f64fp8e5m4.Encode, DecodeUint8: f64fp8e5m4.Decode},
	"fp8e8m0": {Name: "FP8 E8M0", BitWidth: 8, EncodeFloat32: f64fp8e8m0.Encode, DecodeUint8: f64fp8e8m0.Decode},
	"bf16":    {Name: "BF16", BitWidth: 16, EncodeUint16: f64bf16.Encode, DecodeUint16: f64bf16.Decode},
	"fp16":    {Name: "FP16", BitWidth: 16, EncodeUint16: f64fp16.Encode, DecodeUint16: f64fp16.Decode},
}

// QuantBytes maps format names to the byte value produced by encoding 1.5 in that format.
// Only uint8-code formats are included; bf16/fp16 use uint16 codes (see QuantUint16Bytes).
var QuantBytes = map[string]uint8{
	"q1_k":    f64q1_k.Encode(1.5),
	"q2_k":    f64q2_k.Encode(1.5),
	"q4_0":    f64q4_0.Encode(1.5),
	"q5_0":    f64q5_0.Encode(1.5),
	"q8_0":    f64q8_0.Encode(1.5),
	"fp4":     f64fp4.Encode(1.5),
	"fp6e2m3": f64fp6e2m3.Encode(1.5),
	"fp6e3m2": f64fp6e3m2.Encode(1.5),
	"nvfp4":   f64nvfp4.Encode(1.5),
}

// QuantUint16Bytes maps bf16/fp16 names to the uint16 code produced by encoding 1.5.
var QuantUint16Bytes = map[string]uint16{
	"bf16": f64bf16.Encode(1.5),
	"fp16": f64fp16.Encode(1.5),
}

// AllFormats returns a sorted list of all available format names across Quants.
func AllFormats() []string {
	names := make([]string, 0, len(Quants))
	for k := range Quants {
		names = append(names, k)
	}
	sort.Strings(names)
	return names
}

// HasPEXT reports whether the current CPU supports PEXT (BMI2).
func HasPEXT() bool { return cpu.HasBMI2() }
