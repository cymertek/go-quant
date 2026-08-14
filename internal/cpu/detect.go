// Package cpu provides runtime CPU feature detection for SIMD instruction sets.
//
// It exposes detection functions that check the current platform's capabilities:
//
//   HasNEON() bool    -- true on arm64/aarch64 (NEON is mandatory)
//   HasAVX2() bool    -- true if the CPU supports AVX2 + FMA + BMI2
//   HasAVX512() bool  -- true if the CPU supports AVX-512 foundation + F16C
//   HasBMI2() bool    -- true if the CPU supports BMI2 (PEXT/PDEP instructions)
//
// On non-amd64/non-arm64 platforms, SIMD detection returns false and scalar
// fallbacks are used. The scalar implementations are always available.
package cpu

import (
	"os"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
)

var (
	hasNEONVal    int32 // 1 = true, 0 = false
	hasAVX2Val    int32
	hasAVX512Val  int32
	hasBMI2Val    int32
	hasPEXTVal    int32 // BMI2 PEXT instruction available
	initOnce      sync.Once
)

// HasNEON reports whether the current CPU supports ARM NEON SIMD.
// On arm64/aarch64 this is always true (NEON is mandatory on AArch64).
func HasNEON() bool {
	initOnce.Do(detect)
	return atomic.LoadInt32(&hasNEONVal) == 1
}

// HasAVX2 reports whether the current CPU supports AVX2.
// Requires avx2 + fma + bmi2 flags on amd64 Linux/macOS/Windows.
func HasAVX2() bool {
	initOnce.Do(detect)
	return atomic.LoadInt32(&hasAVX2Val) == 1
}

// HasAVX512 reports whether the current CPU supports AVX-512 foundation + F16C.
func HasAVX512() bool {
	initOnce.Do(detect)
	return atomic.LoadInt32(&hasAVX512Val) == 1
}

// HasBMI2 reports whether the current CPU supports BMI2 (PEXT/PDEP instructions).
// BMI2 is required for hardware-accelerated parallel bit extract/deposit.
func HasBMI2() bool {
	initOnce.Do(detect)
	return atomic.LoadInt32(&hasBMI2Val) == 1
}

// HasPEXT reports whether the current CPU supports the PEXT (parallel bits extract) instruction.
// PEXT is part of BMI2 and allows extracting arbitrary bit positions in a single instruction.
// On x86: requires bmi2 flag. On ARM/NEON: returns false (no direct equivalent).
func HasPEXT() bool {
	initOnce.Do(detect)
	return atomic.LoadInt32(&hasPEXTVal) == 1
}

func detect() {
	switch runtime.GOARCH {
	case "arm64", "aarch64":
		atomic.StoreInt32(&hasNEONVal, 1)
	default:
		detectOS()
	}
}

// detectOS checks the OS-specific CPU feature flags.
func detectOS() {
	switch runtime.GOOS {
	case "linux":
		detectLinux()
	case "darwin", "freebsd", "openbsd", "netbsd":
		detectBSD()
	default:
		// Windows or unknown -- scalar fallback is always available.
	}
}

// detectLinux reads /proc/cpuinfo for CPU feature flags.
func detectLinux() {
	data, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return
	}
	flags := extractFlags(string(data))
	checkAVX2(flags)
	checkAVX512(flags)
	checkBMI2(flags)
	checkPEXT(flags)
}

// detectBSD uses sysctl to read CPU feature flags.
func detectBSD() {
	// On macOS/BSD, we'd normally use sysctlbyname("hw.optional").
	// Without CGO this is not directly accessible from pure Go.
	// We rely on the scalar fallback; for production builds that need
	// AVX detection on Darwin, link with a small C helper or use cgo.
}

// extractFlags parses CPU flags from /proc/cpuinfo-style data.
func extractFlags(data string) map[string]bool {
	flags := make(map[string]bool)
	for _, line := range strings.Split(data, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "flags") && !strings.HasPrefix(line, "Features") {
			continue
		}
		colonIdx := strings.Index(line, ":")
		if colonIdx < 0 {
			continue
		}
		val := line[colonIdx+1:]
		for _, f := range strings.Fields(val) {
			flags[strings.ToLower(f)] = true
		}
	}
	return flags
}

func checkAVX2(flags map[string]bool) {
	if flags["avx2"] && flags["fma"] && flags["bmi2"] {
		atomic.StoreInt32(&hasAVX2Val, 1)
	}
}

func checkAVX512(flags map[string]bool) {
	if flags["avx512f"] && flags["avx512dq"] && flags["avx512bw"] &&
		flags["avx512vl"] && flags["f16c"] {
		atomic.StoreInt32(&hasAVX512Val, 1)
	}
}

func checkBMI2(flags map[string]bool) {
	if flags["bmi2"] {
		atomic.StoreInt32(&hasBMI2Val, 1)
	}
}

// checkPEXT verifies PEXT instruction support (subset of BMI2).
// On x86, PEXT requires bmi2 flag in /proc/cpuinfo.
func checkPEXT(flags map[string]bool) {
	if flags["bmi2"] {
		atomic.StoreInt32(&hasPEXTVal, 1)
	}
}
