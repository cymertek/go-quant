package f32_fp16

import (
	"math"
	"testing"
)

func TestEncodeDecode(t *testing.T) {
	testCases := []struct{ name string; input float32 }{
		{"zero", 0.0}, {"one", 1.0}, {"two", 2.0},
		{"half", 0.5}, {"inf_pos", float32(math.Inf(1))},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			code := Encode(tc.input)
			if code == 0 && tc.input != 0 {
				t.Errorf("Encode(%v) = 0 (expected non-zero)", tc.input)
			}
		})
	}
}

func TestRoundTrip(t *testing.T) {
	testValues := []float32{0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5}

	for _, v := range testValues {
		code := Encode(v)
		decoded := Decode(code)
		if !(v == decoded || (v != 0 && decoded != 0 && math.Abs(float64(v-decoded))/float64(math.Abs(float64(v))) < 1e-3)) {
			t.Errorf("Round-trip failed for %v: encode=%d, decode=%v", v, code, decoded)
		}
	}
}
