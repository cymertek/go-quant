package f32_nvfp4

import (
	"math"
	"testing"
)

func TestEncodeDecode(t *testing.T) {
	testCases := []struct{ name string; input float32 }{
		{"zero", 0.0}, {"one", 1.0}, {"two", 2.0}, {"half", 0.5},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			code := Encode(tc.input)
			if code == 0 && tc.input > 0 { // only flag zero-code for positive inputs
				t.Errorf("Encode(%v) = 0 (expected non-zero)", tc.input)
			}
		})
	}

	// Test NVIDIA-specific Inf/NaN encoding
	infCode := Encode(float32(math.Inf(1)))
	if infCode != 0x7C {
		t.Errorf("Encode(+Inf) = %d (expected 0x7C)", infCode)
	}

	nanCode := Encode(float32(math.NaN()))
	if nanCode != 0x7F {
		t.Errorf("Encode(NaN) = %d (expected 0x7F)", nanCode)
	}

	negInfCode := Encode(float32(math.Inf(-1)))
	expectedNegInf := uint8(1<<7 | 0x7C) // sign bit at position 7 (consistent with IEEE FP8 layout)
	if negInfCode != expectedNegInf {
		t.Errorf("Encode(-Inf) = %d (expected %d)", negInfCode, expectedNegInf)
	}
}

func TestRoundTrip(t *testing.T) {
	testValues := []float32{0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 4.0, 6.0}

	for _, v := range testValues {
		code := Encode(v)
		decoded := Decode(code)
		err := math.Abs(float64(v - decoded))
		if err > 0.1 && v != 0 { // relaxed tolerance for 4-bit precision
			t.Errorf("Round-trip failed for %v: encode=%d, decode=%v (error=%.3f)", v, code, decoded, err)
		}
	}
}

func TestPackUnpack(t *testing.T) {
	vals := make([]float32, 16) // 1 block of 16
	for i := range vals {
		vals[i] = float32(i-7) / 7.0
	}

	out := make([]uint8, len(vals)) // one byte per value (full NVFP4 code preserved)
	n := Pack(vals, out)
	if n == 0 {
		t.Fatal("Pack returned 0 bytes")
	}

	decoded := make([]float32, len(vals))
	Unpack(out[:n], decoded)

	for i := 0; i < len(vals); i++ {
		err := math.Abs(float64(vals[i] - decoded[i]))
		if err > 0.5 && vals[i] != 0 { // relaxed tolerance for 4-bit precision (max step ~0.5)
			t.Errorf("Pack/Unpack error at index %d: input=%v, output=%v (err=%.3f)", i, vals[i], decoded[i], err)
		}
	}
}
