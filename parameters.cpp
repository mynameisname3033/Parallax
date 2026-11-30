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
	size_t offset = 0;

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
		if (offset + bytes > size)
		{
			std::cerr << "Embedded parameters corrupted" << std::endl;
			exit(1);
		}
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
