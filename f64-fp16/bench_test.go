package f64_fp16

import "testing"

func BenchmarkEncode(b *testing.B) {
	vals := make([]float32, b.N)
	for i := range vals { vals[i] = float32(i-512) / 100.0 }
	out := make([]uint8, len(vals)*2)
	b.ResetTimer()
	Pack(vals, out)
}

func BenchmarkDecode(b *testing.B) {
	codes := make([]uint8, b.N*2)
	for i := range codes { codes[i] = uint8(i % 256) }
	out := make([]float32, b.N/2)
	b.ResetTimer()
	Unpack(codes, out)
}
