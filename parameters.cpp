#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define NOUSER

#include <windows.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <string>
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
	fc1_w = (int8_t*)_mm_malloc(sizeof(int8_t) * H1 * INPUT, 32);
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
	read(fc1_w, sizeof(int8_t), H1 * INPUT);
	read(fc1_b, sizeof(int32_t), H1);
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
