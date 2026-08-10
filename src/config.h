#pragma once
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace vsx {

inline constexpr int kDim = 256;          // embedding dimension
inline constexpr int kLayers = 6;         // transformer layers
inline constexpr int kHeads = 8;          // attention heads
inline constexpr int kHeadDim = kDim / kHeads;  // 32
inline constexpr int kMaxSeq = 512;       // context window
inline constexpr int kBatch = 8;          // training batch
inline constexpr int kThreads = 4;        // worker threads (CPU has 4 cores)
inline constexpr int kVocabTarget = 12288;// BPE target vocab size
inline constexpr double kRoPEBase = 10000.0;
inline constexpr double kEps = 1e-5f;     // RMSNorm epsilon

inline const char* kCkptPath = "models/vsx.wts";
inline const char* kVocabPath = "models/vsx.vocab";

inline void utf8_console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

}  // namespace vsx
