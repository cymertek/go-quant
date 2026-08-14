package f64_fp6e2m3

import (
	"math"
	"testing"
)

func TestEncodeDecode(t *testing.T) {
	testCases := []struct{ name string; input float64 }{
		{"zero", 0.0}, {"one", 1.0}, {"two", 2.0}, {"half", 0.5}, {"minus_one", -1.0},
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
	testValues := []float64{0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 4.0, 7.5}

	for _, v := range testValues {
		code := Encode(v)
		decoded := Decode(code)
		err := math.Abs(float64(v - float64(decoded)))
		if err > 0.1 && v != 0 { // relaxed tolerance for 6-bit precision
			t.Errorf("Round-trip failed for %v: encode=%d, decode=%v (error=%.3f)", v, code, decoded, err)
		}
	}
}

func TestPackUnpack(t *testing.T) {
	vals := make([]float64, 64) // 2 blocks of 32
	for i := range vals {
		vals[i] = float64(i-31) / 31.0 * 7.5
	}

	out := make([]uint8, len(vals)*3/2+1) // 2 values per 3 bytes
	n := Pack(vals, out)
	if n == 0 {
		t.Fatal("Pack returned 0 bytes")
	}

	decoded := make([]float64, len(vals))
	Unpack(out[:n], decoded)

	for i := 0; i < len(vals); i++ {
		err := math.Abs(float64(vals[i] - decoded[i]))
		if err > 0.3 && vals[i] != 0 { // relaxed tolerance for 6-bit precision (max step ~0.25)
			t.Errorf("Pack/Unpack error at index %d: input=%v, output=%v (err=%.3f)", i, vals[i], decoded[i], err)
		}
	}
}
