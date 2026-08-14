package f64_q8_0

import (
	"math"
	"testing"
)

func TestEncodeDecode(t *testing.T) {
	testCases := []struct{ name string; input float64 }{
		{"zero", 0.0}, {"one", 1.0}, {"two", 2.0},
		{"half", 0.5}, {"inf_pos", math.Inf(1)},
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
	testValues := []float64{0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5}

	for _, v := range testValues {
		code := Encode(v)
		decoded := Decode(code)
		if !(float64(decoded) == v || (v != 0 && decoded != 0 && math.Abs(float64(v-float64(decoded)))/math.Abs(v) < 1e-6)) {
			t.Errorf("Round-trip failed for %v: encode=%d, decode=%v", v, code, decoded)
		}
	}
}
