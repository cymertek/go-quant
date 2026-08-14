package f32_fp8e4m3

import "testing"

func BenchmarkEncode(b *testing.B) {
	vals := make([]float32, b.N)
	for i := range vals { vals[i] = float32(i-512) / 100.0 }
	b.ResetTimer()
	Pack(vals, nil)
}

func BenchmarkDecode(b *testing.B) {
	codes := make([]uint8, b.N)
	for i := range codes { codes[i] = uint8(i % 256) }
	b.ResetTimer()
	Unpack(codes, nil)
}
