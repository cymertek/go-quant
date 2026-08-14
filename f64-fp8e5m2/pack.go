package f64_fp8e5m2

// Pack encodes count float32 values to FP8 bytes.
func Pack(in []float32, out []uint8) int {
	n := len(in)
	if n > len(out) { n = len(out) }
	for i := 0; i < n; i++ { out[i] = Encode(in[i]) }
	return n
}

// Unpack decodes count FP8 bytes to float32 values.
func Unpack(in []uint8, out []float32) int {
	n := len(out)
	if len(in) < n { n = len(in) }
	for i := 0; i < n; i++ { out[i] = Decode(in[i]) }
	return n
}
