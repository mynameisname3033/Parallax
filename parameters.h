#pragma once

#include <string>
#include <cstdint>

inline constexpr int KING_BUCKETS = 32;
inline constexpr int PIECE_PLANES = 11;
inline constexpr int CASTLING_INPUTS = 4;
inline constexpr int EMBEDDINGS = KING_BUCKETS * PIECE_PLANES * 64 + CASTLING_INPUTS; // 22532
inline constexpr int EMBEDDING_DIM = 384;
inline constexpr int INPUT = EMBEDDING_DIM * 2;
inline constexpr int H1 = 32;
inline constexpr int H2 = 32;
inline constexpr int OUTPUT = 1;
inline constexpr int OUTPUT_BUCKETS = 1;

inline constexpr int QA = 255;
inline constexpr int QB = 64;

// Network file header: NET_HEADER_WORDS little-endian uint32 values in front of the weights.
// Written by convert() / add_header() in nn_train/train.py; keep the two in step.
//   0 magic "PLXN"  1 format version  2 king buckets  3 piece planes  4 castling inputs
//   5 embeddings  6 embedding dim  7 H1  8 H2  9 OUTPUT  10 output buckets  11 QA  12 QB
//   13 payload bytes (everything after the header)  14-15 reserved, 0
inline constexpr uint32_t NET_MAGIC = 0x4E584C50; // "PLXN"
inline constexpr uint32_t NET_FORMAT_VERSION = 1;
inline constexpr int NET_HEADER_WORDS = 16;

extern alignas(32) int16_t* __restrict embeddings;
// First layer, rearranged at load time for NNUE::forward():
//   fc1_w is [INPUT / 2][H1][2], so one pair of inputs meets all H1 outputs in 64 bytes.
//   fc1_b also holds 32768 * (sum of that output's weights), because forward() feeds the
//   layer (squared input - 32768) to make it fit in int16.
extern alignas(32) int8_t* __restrict fc1_w;
extern alignas(32) int32_t* __restrict fc1_b;
extern alignas(32) float* __restrict fc2_w;
extern alignas(32) float* __restrict fc2_b;
extern alignas(32) float* __restrict fc3_w;
extern alignas(32) float* __restrict fc3_b;

void init_parameters();
void destroy_parameters();
