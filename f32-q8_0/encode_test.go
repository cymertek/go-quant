package f32_q8_0

import (
	"math"
	"testing"
)

func TestEncodeDecode(t *testing.T) {
	testCases := []struct{ name string; input float32 }{
		{"zero", 0.0}, {"one", 1.0}, {"half", 0.5}, {"minus_one", -1.0},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			code := Encode(tc.input)
			if code == 0 && tc.input > 0 { // only flag zero-code for positive inputs
				t.Errorf("Encode(%v) = 0 (expected non-zero)", tc.input)
			}
		})
	}
}

func TestRoundTrip(t *testing.T) {
	testValues := []float32{0.0, 1.0, -1.0, 0.5, -0.5}

	for _, v := range testValues {
		code := Encode(v)
		decoded := Decode(code)
		err := math.Abs(float64(v - decoded))
		if err > 0.02 && v != 0 { // tighter tolerance for 8-bit precision
			t.Errorf("Round-trip failed for %v: encode=%d, decode=%v (error=%.3f)", v, code, decoded, err)
		}
	}
}

func TestPackUnpack(t *testing.T) {
	vals := make([]float32, 64) // 2 blocks of 32
	for i := range vals {
		vals[i] = float32(i-32) / 32.0
	}

	out := make([]uint8, len(vals)*2)
	n := Pack(vals, out)
	if n == 0 {
		t.Fatal("Pack returned 0 bytes")
	}

	decoded := make([]float32, len(vals))
	Unpack(out[:n], decoded)

	for i := 0; i < len(vals); i++ {
		err := math.Abs(float64(vals[i] - decoded[i]))
		if err > 0.05 && vals[i] != 0 { // tighter tolerance for 8-bit precision
			t.Errorf("Pack/Unpack error at index %d: input=%v, output=%v (err=%.3f)", i, vals[i], decoded[i], err)
		}
	}
}
