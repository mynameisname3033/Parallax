#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define NOUSER

#include <windows.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <string>
#include <vector>
#include <iostream>
#ifdef _MSC_VER
	#include <malloc.h>
#endif
#include "parameters.h"

#define NNUE_RESOURCE_ID 101

alignas(32) int16_t* __restrict embeddings = nullptr;
alignas(32) int8_t* __restrict fc1_w = nullptr;
alignas(32) int32_t* __restrict fc1_b = nullptr;
alignas(32) float* __restrict fc2_w = nullptr;
alignas(32) float* __restrict fc2_b = nullptr;
alignas(32) float* __restrict fc3_w = nullptr;
alignas(32) float* __restrict fc3_b = nullptr;

void init_parameters()
{
	HRSRC res = FindResourceW(nullptr, reinterpret_cast<LPCWSTR>(static_cast<ULONG_PTR>(NNUE_RESOURCE_ID)), reinterpret_cast<LPCWSTR>(static_cast<ULONG_PTR>(10)) /* RT_RCDATA */);
	HGLOBAL hres = res ? LoadResource(nullptr, res) : nullptr;
	const unsigned char* data = hres ? static_cast<const unsigned char*>(LockResource(hres)) : nullptr;
	if (!data)
	{
		std::cerr << "Cannot load embedded NNUE weights." << std::endl;
		exit(1);
	}
	const size_t size = SizeofResource(nullptr, res);

	// Check the header against the sizes this build was compiled with; refuse anything
	// that doesn't match exactly, so a net of another shape can't load as garbage.
	constexpr size_t header_bytes = sizeof(uint32_t) * NET_HEADER_WORDS;
	constexpr size_t payload_bytes =
		sizeof(int16_t) * EMBEDDINGS * EMBEDDING_DIM +
		sizeof(int8_t) * H1 * INPUT +
		sizeof(int32_t) * H1 +
		sizeof(float) * (H2 * H1 + H2 + OUTPUT * H2 + OUTPUT);

	if (size < header_bytes)
	{
		std::cerr << "Embedded NNUE file is too short for a header (" << size << " bytes)." << std::endl;
		exit(1);
	}

	uint32_t header[NET_HEADER_WORDS];
	memcpy(header, data, header_bytes);

	if (header[0] != NET_MAGIC)
	{
		std::cerr << "Embedded NNUE file has no PLXN header (old headerless file? run add_header() in train.py)." << std::endl;
		exit(1);
	}

	struct field { const char* name; uint32_t expected; };
	const field fields[NET_HEADER_WORDS] = {
		{ "magic", NET_MAGIC },
		{ "format version", NET_FORMAT_VERSION },
		{ "king buckets", KING_BUCKETS },
		{ "piece planes", PIECE_PLANES },
		{ "castling inputs", CASTLING_INPUTS },
		{ "embeddings", EMBEDDINGS },
		{ "embedding dim", EMBEDDING_DIM },
		{ "H1", H1 },
		{ "H2", H2 },
		{ "output", OUTPUT },
		{ "output buckets", OUTPUT_BUCKETS },
		{ "QA", QA },
		{ "QB", QB },
		{ "payload bytes", static_cast<uint32_t>(payload_bytes) },
		{ "reserved", 0 },
		{ "reserved", 0 },
	};

	bool ok = true;
	for (int i = 0; i < NET_HEADER_WORDS; i++)
	{
		if (header[i] != fields[i].expected)
		{
			std::cerr << "Embedded NNUE " << fields[i].name << " is " << header[i]
				<< ", this build expects " << fields[i].expected << "." << std::endl;
			ok = false;
		}
	}
	if (ok && size != header_bytes + payload_bytes)
	{
		std::cerr << "Embedded NNUE file is " << size << " bytes, expected exactly "
			<< header_bytes + payload_bytes << "." << std::endl;
		ok = false;
	}
	if (!ok)
		exit(1);

	size_t offset = header_bytes;

	embeddings = (int16_t*)_mm_malloc(sizeof(int16_t) * EMBEDDINGS * EMBEDDING_DIM, 32);
	fc1_w = (int8_t*)_mm_malloc(sizeof(int8_t) * H1 * INPUT, 64); // one input pair = one cache line
	fc1_b = (int32_t*)_mm_malloc(sizeof(int32_t) * H1, 32);
	fc2_w = (float*)_mm_malloc(sizeof(float) * H2 * H1, 32);
	fc2_b = (float*)_mm_malloc(sizeof(float) * H2, 32);
	fc3_w = (float*)_mm_malloc(sizeof(float) * OUTPUT * H2, 32);
	fc3_b = (float*)_mm_malloc(sizeof(float) * OUTPUT, 32);

	auto read = [&](void* dst, size_t elem, size_t count)
	{
		size_t bytes = elem * count;
		memcpy(dst, data + offset, bytes);
		offset += bytes;
	};

	read(embeddings, sizeof(int16_t), EMBEDDINGS * EMBEDDING_DIM);

	// The file stores the first layer row by row; see parameters.h for the layout used here.
	std::vector<int8_t> file_w(H1 * INPUT);
	std::vector<int32_t> file_b(H1);
	read(file_w.data(), sizeof(int8_t), H1 * INPUT);
	read(file_b.data(), sizeof(int32_t), H1);

	for (int o = 0; o < H1; ++o)
	{
		int64_t weight_sum = 0, positive = 0, negative = 0;

		for (int i = 0; i < INPUT; ++i)
		{
			int8_t w = file_w[o * INPUT + i];
			fc1_w[(i / 2) * (H1 * 2) + o * 2 + (i & 1)] = w;

			weight_sum += w;
			(w > 0 ? positive : negative) += std::abs((int)w);
		}

		// forward() sums in 32 bits. Intermediate wraparound is harmless, but the true sum has to fit.
		if (std::max(positive, negative) * QA * QA + std::abs((int64_t)file_b[o]) > INT32_MAX)
		{
			std::cerr << "Embedded NNUE first layer output " << o << " can overflow 32 bits." << std::endl;
			exit(1);
		}

		fc1_b[o] = (int32_t)(uint32_t)(file_b[o] + 32768 * weight_sum);
	}

	read(fc2_w, sizeof(float), H2 * H1);
	read(fc2_b, sizeof(float), H2);
	read(fc3_w, sizeof(float), OUTPUT * H2);
	read(fc3_b, sizeof(float), OUTPUT);
}

void destroy_parameters()
{
	_mm_free(embeddings);
	_mm_free(fc1_w);
	_mm_free(fc1_b);
	_mm_free(fc2_w);
	_mm_free(fc2_b);
	_mm_free(fc3_w);
	_mm_free(fc3_b);
}
