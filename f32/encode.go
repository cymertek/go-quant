// Package f32 aggregates all float32 quantization formats into a single importable unit.
//
// It exposes a unified Quants map keyed by format name, where each entry contains typed
// Encode/Decode/Pack/Unpack function pointers (nil where inapplicable). Iterate to discover
// every available format without hardcoding package names.
package f32

import (
	"sort"

	f32bf16   "github.com/cymertek/go-quant/f32-bf16"
	f32fp16   "github.com/cymertek/go-quant/f32-fp16"
	f32fp4    "github.com/cymertek/go-quant/f32-fp4"
	f32fp6e2m3 "github.com/cymertek/go-quant/f32-fp6e2m3"
	f32fp6e3m2 "github.com/cymertek/go-quant/f32-fp6e3m2"
	f32fp8e4m3 "github.com/cymertek/go-quant/f32-fp8e4m3"
	f32fp8e5m2 "github.com/cymertek/go-quant/f32-fp8e5m2"
	f32fp8e5m4 "github.com/cymertek/go-quant/f32-fp8e5m4"
	f32fp8e8m0 "github.com/cymertek/go-quant/f32-fp8e8m0"
	f32nvfp4  "github.com/cymertek/go-quant/f32-nvfp4"
	f32q1_k   "github.com/cymertek/go-quant/f32-q1_k"
	f32q2_k   "github.com/cymertek/go-quant/f32-q2_k"
	f32q3_k   "github.com/cymertek/go-quant/f32-q3_k"
	f32q4_0   "github.com/cymertek/go-quant/f32-q4_0"
	f32q5_0   "github.com/cymertek/go-quant/f32-q5_0"
	f32q8_0   "github.com/cymertek/go-quant/f32-q8_0"

	"github.com/cymertek/go-quant/internal/cpu"
)

// Quant describes a single quantization format. All function pointer fields are nil when the
// operation is not applicable (e.g. bf16 has no uint8 Encode, Q formats have no scalar Encode).
type Quant struct {
	Name         string // human-readable name (e.g. "Q4_0", "NVFP4")
	BitWidth     int    // number of quantization bits
	BlockBased   bool   // true if Pack/Unpack use block-based layout

	EncodeUint8  func(float32) uint8  // nil for bf16/fp16 (use EncodeUint16 instead)
	DecodeUint8  func(uint8) float32  // nil for bf16/fp16
	Pack         func(in []float32, out []uint8) int
	Unpack       func(in []uint8, out []float32) int

	EncodeUint16 func(float32) uint16 // nil for all formats except bf16/fp16
	DecodeUint16 func(uint16) float32 // nil for all formats except bf16/fp16
}

// Quants maps every f32 quantization format name to its function pointers.
// Iterate with: for name, q := range Quants { ... }
var Quants = map[string]*Quant{
	"q1_k":    {Name: "Q1_K", BitWidth: 1, BlockBased: true, EncodeUint8: f32q1_k.Encode, DecodeUint8: f32q1_k.Decode, Pack: f32q1_k.Pack, Unpack: f32q1_k.Unpack},
	"q2_k":    {Name: "Q2_K", BitWidth: 2, BlockBased: true, EncodeUint8: f32q2_k.Encode, DecodeUint8: f32q2_k.Decode, Pack: f32q2_k.Pack, Unpack: f32q2_k.Unpack},
	"q3_k":    {Name: "Q3_K", BitWidth: 3, BlockBased: true, EncodeUint8: f32q3_k.Encode, DecodeUint8: f32q3_k.Decode, Pack: f32q3_k.Pack, Unpack: f32q3_k.Unpack},
	"q4_0":    {Name: "Q4_0", BitWidth: 4, BlockBased: true, EncodeUint8: f32q4_0.Encode, DecodeUint8: f32q4_0.Decode, Pack: f32q4_0.Pack, Unpack: f32q4_0.Unpack},
	"q5_0":    {Name: "Q5_0", BitWidth: 5, BlockBased: true, EncodeUint8: f32q5_0.Encode, DecodeUint8: f32q5_0.Decode, Pack: f32q5_0.Pack, Unpack: f32q5_0.Unpack},
	"q8_0":    {Name: "Q8_0", BitWidth: 8, BlockBased: true, EncodeUint8: f32q8_0.Encode, DecodeUint8: f32q8_0.Decode, Pack: f32q8_0.Pack, Unpack: f32q8_0.Unpack},
	"fp4":     {Name: "FP4 E2M1", BitWidth: 4, EncodeUint8: f32fp4.Encode, DecodeUint8: f32fp4.Decode},
	"fp6e2m3": {Name: "FP6 E2M3", BitWidth: 6, EncodeUint8: f32fp6e2m3.Encode, DecodeUint8: f32fp6e2m3.Decode},
	"fp6e3m2": {Name: "FP6 E3M2", BitWidth: 6, EncodeUint8: f32fp6e3m2.Encode, DecodeUint8: f32fp6e3m2.Decode},
	"fp8e4m3": {Name: "FP8 E4M3", BitWidth: 8, EncodeUint8: f32fp8e4m3.Encode, DecodeUint8: f32fp8e4m3.Decode},
	"fp8e5m2": {Name: "FP8 E5M2", BitWidth: 8, EncodeUint8: f32fp8e5m2.Encode, DecodeUint8: f32fp8e5m2.Decode},
	"fp8e5m4": {Name: "FP8 E5M4", BitWidth: 8, EncodeUint8: f32fp8e5m4.Encode, DecodeUint8: f32fp8e5m4.Decode},
	"fp8e8m0": {Name: "FP8 E8M0", BitWidth: 8, EncodeUint8: f32fp8e8m0.Encode, DecodeUint8: f32fp8e8m0.Decode},
	"nvfp4":   {Name: "NVFP4", BitWidth: 4, EncodeUint8: f32nvfp4.Encode, DecodeUint8: f32nvfp4.Decode},
	"bf16":    {Name: "BF16", BitWidth: 16, EncodeUint16: f32bf16.Encode, DecodeUint16: f32bf16.Decode},
	"fp16":    {Name: "FP16", BitWidth: 16, EncodeUint16: f32fp16.Encode, DecodeUint16: f32fp16.Decode},
}

// QuantBytes maps format names to the byte value produced by encoding 1.5 in that format.
// Only uint8-code formats are included; bf16/fp16 use uint16 codes (see QuantUint16Bytes).
var QuantBytes = map[string]uint8{
	"q1_k":    f32q1_k.Encode(1.5),
	"q2_k":    f32q2_k.Encode(1.5),
	"q3_k":    f32q3_k.Encode(1.5),
	"q4_0":    f32q4_0.Encode(1.5),
	"q5_0":    f32q5_0.Encode(1.5),
	"q8_0":    f32q8_0.Encode(1.5),
	"fp4":     f32fp4.Encode(1.5),
	"fp6e2m3": f32fp6e2m3.Encode(1.5),
	"fp6e3m2": f32fp6e3m2.Encode(1.5),
	"fp8e4m3": f32fp8e4m3.Encode(1.5),
	"fp8e5m2": f32fp8e5m2.Encode(1.5),
	"fp8e5m4": f32fp8e5m4.Encode(1.5),
	"fp8e8m0": f32fp8e8m0.Encode(1.5),
	"nvfp4":   f32nvfp4.Encode(1.5),
}

// QuantUint16Bytes maps bf16/fp16 names to the uint16 code produced by encoding 1.5.
var QuantUint16Bytes = map[string]uint16{
	"bf16": f32bf16.Encode(1.5),
	"fp16": f32fp16.Encode(1.5),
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
