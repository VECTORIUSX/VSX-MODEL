#pragma once
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace vsx {

inline constexpr int kDim = 256;
inline constexpr int kLayers = 6;
inline constexpr int kHeads = 8;
inline constexpr int kHeadDim = kDim / kHeads;
inline constexpr int kMaxSeq = 512;
inline constexpr int kBatch = 8;
inline constexpr int kThreads = 4;
inline constexpr int kVocabTarget = 12288;
inline constexpr double kRoPEBase = 10000.0;
inline constexpr double kEps = 1e-5f;

inline const char* kCkptPath = "models/vsx.wts";
inline const char* kVocabPath = "models/vsx.vocab";

inline void utf8_console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

}
