package f32_q4_0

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
	// Q4_0 Encode/Decode uses unit scale (maxAbs=1), valid range is [-1, 1]
	testValues := []float32{-1.0, -0.5, 0.0, 0.5, 1.0}

	for _, v := range testValues {
		code := Encode(v)
		decoded := Decode(code)
		err := math.Abs(float64(v - decoded))
		if err > 0.15 && v != 0 { // relaxed tolerance for 4-bit precision
			t.Errorf("Round-trip failed for %v: encode=%d, decode=%v (error=%.3f)", v, code, decoded, err)
		}
	}
}

func TestPackUnpack(t *testing.T) {
	// Test block-based packing with proper scale computation
	vals := make([]float32, 64) // 2 blocks of 32
	for i := range vals {
		vals[i] = float32(i-32) / 32.0 // -1.0 to +1.0
	}

	out := make([]uint8, len(vals)*2) // over-allocate for safety
	n := Pack(vals, out)
	if n == 0 {
		t.Fatal("Pack returned 0 bytes")
	}

	decoded := make([]float32, len(vals))
	Unpack(out[:n], decoded)

	for i := 0; i < len(vals); i++ {
		err := math.Abs(float64(vals[i] - decoded[i]))
		if err > 0.15 && vals[i] != 0 { // relaxed tolerance for 4-bit precision
			t.Errorf("Pack/Unpack error at index %d: input=%v, output=%v (err=%.3f)", i, vals[i], decoded[i], err)
		}
	}
}
