#pragma once

#include <immintrin.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <ostream>
#include <cmath>
#include "parameters.h"
#include "bits.h"
#include "action.h"
#include "board.h"
#include "piece.h"

static inline constexpr int CASTLING_BASE = EMBEDDINGS - 4;

struct NNUE
{
	private:
		struct piece_on_square
		{
			uint8_t color;
			uint8_t piece;
			uint8_t square;
		};

		// Lazily updated: after set_move() these are only filled in once evaluate() needs them,
		// so positions that are never evaluated cost almost nothing.
		alignas(32) mutable int16_t accumulator[COLOR_NB][EMBEDDING_DIM];
		mutable bool accumulator_ready[COLOR_NB];

		// Network output per side to move (a null move is searched on the same NNUE object).
		mutable bool output_ready[COLOR_NB];
		mutable int output[COLOR_NB];

		// How this position differs from *parent. The parent lives in the caller's stack frame
		// for as long as this object is used.
		const NNUE* parent;
		piece_on_square added[2];
		piece_on_square removed[2];
		uint8_t added_count;
		uint8_t removed_count;
		uint8_t lost_castling_rights;
		uint8_t moved_king_color; // COLOR_NB if the move was not a king move

		// The last accumulator built for each perspective and own-king square, with the pieces it
		// was built from. A king move changes every index of its own perspective; starting from
		// the entry for the new square only costs the pieces that differ. Used by the search
		// thread only.
		struct refresh_entry
		{
			alignas(32) int16_t accumulator[EMBEDDING_DIM];
			uint64_t pieces[COLOR_NB][PIECE_NB];
			uint8_t castling_rights;
		};

		static inline refresh_entry refresh_cache[COLOR_NB][64] = {};

		static __forceinline float hsum_ps_avx(__m256 v)
		{
			__m128 lo = _mm256_castps256_ps128(v);
			__m128 hi = _mm256_extractf128_ps(v, 1);
			__m128 s = _mm_add_ps(lo, hi);
			s = _mm_add_ps(s, _mm_movehl_ps(s, s));
			s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
			return _mm_cvtss_f32(s);
		}

		static __forceinline int get_embedding_index(uint8_t king_square, int perspective, int color, int piece, int square)
		{
			int king_sq = (perspective == BLACK) ? (king_square ^ 56) : king_square;
			bool mirror = (king_sq & 7) >= 4;

			if (mirror)
				king_sq ^= 7;

			int king_bucket = ((king_sq >> 3) * 4) + (king_sq & 3);
			int actual_square = (perspective == BLACK) ? (square ^ 56) : square;

			if (mirror)
				actual_square ^= 7;

			int plane;

			if (piece == KING)
				plane = 10;
			else if (color == perspective)
				plane = piece;
			else
				plane = 5 + piece;

			return king_bucket * (11 * 64) + plane * 64 + actual_square;
		}

		static __forceinline bool perspective_mirror(uint8_t king_square, int perspective)
		{
			int king_sq = (perspective == BLACK) ? (king_square ^ 56) : king_square;
			return (king_sq & 7) >= 4;
		}

		static __forceinline int get_castling_embedding_index(int perspective, int castling_right_index, bool mirror)
		{
			int slot;

			if (perspective == WHITE)
			{
				slot = castling_right_index;
			}
			else
			{
				switch (castling_right_index)
				{
					case 0:  slot = 2; break;
					case 1:  slot = 3; break;
					case 2:  slot = 0; break;
					default: slot = 1; break;
				}
			}

			if (mirror)
				slot ^= 1;

			return CASTLING_BASE + slot;
		}

		__forceinline void add_embedding(int perspective, int index)
		{
			const int16_t* __restrict row = embeddings + index * EMBEDDING_DIM;
			int16_t* __restrict acc = accumulator[perspective];

			for (int i = 0; i < EMBEDDING_DIM; i += 16)
			{
				__m256i a = _mm256_load_si256((const __m256i*)(acc + i));
				__m256i b = _mm256_load_si256((const __m256i*)(row + i));
				_mm256_store_si256((__m256i*)(acc + i), _mm256_add_epi16(a, b));
			}
		}

		__forceinline void add_piece(const uint8_t(&king_square)[COLOR_NB], int color, int piece, int square)
		{
			for (int perspective = 0; perspective < COLOR_NB; ++perspective)
			{
				if (piece == KING && color == perspective)
					continue;

				int idx = get_embedding_index(king_square[perspective], perspective, color, piece, square);
				add_embedding(perspective, idx);
			}
		}

		__forceinline void add_castling_right(int perspective, int rights_index, bool mirror)
		{
			add_embedding(perspective, get_castling_embedding_index(perspective, rights_index, mirror));
		}

		static __forceinline const int16_t* embedding_row(int index)
		{
			return embeddings + (size_t)index * EMBEDDING_DIM;
		}

		// dst = src + every row in `add` - every row in `sub`, in one pass. dst may equal src.
		static __forceinline void apply_rows(int16_t* dst, const int16_t* src, const int16_t* const* add, int add_count, const int16_t* const* sub, int sub_count)
		{
			// A quiet move and a capture: by far the most common cases.
			if (add_count == 1 && (sub_count == 1 || sub_count == 2))
			{
				const int16_t* add_0 = add[0];
				const int16_t* sub_0 = sub[0];

				if (sub_count == 1)
				{
					for (int i = 0; i < EMBEDDING_DIM; i += 16)
					{
						__m256i v = _mm256_load_si256((const __m256i*)(src + i));
						v = _mm256_add_epi16(v, _mm256_load_si256((const __m256i*)(add_0 + i)));
						v = _mm256_sub_epi16(v, _mm256_load_si256((const __m256i*)(sub_0 + i)));
						_mm256_store_si256((__m256i*)(dst + i), v);
					}
				}
				else
				{
					const int16_t* sub_1 = sub[1];

					for (int i = 0; i < EMBEDDING_DIM; i += 16)
					{
						__m256i v = _mm256_load_si256((const __m256i*)(src + i));
						v = _mm256_add_epi16(v, _mm256_load_si256((const __m256i*)(add_0 + i)));
						v = _mm256_sub_epi16(v, _mm256_load_si256((const __m256i*)(sub_0 + i)));
						v = _mm256_sub_epi16(v, _mm256_load_si256((const __m256i*)(sub_1 + i)));
						_mm256_store_si256((__m256i*)(dst + i), v);
					}
				}

				return;
			}

			// Any number of rows: keep a block of 8 registers loaded while going through them.
			constexpr int BLOCK = 8 * 16;
			static_assert(EMBEDDING_DIM % BLOCK == 0);

			for (int start = 0; start < EMBEDDING_DIM; start += BLOCK)
			{
				__m256i v[8];

				for (int k = 0; k < 8; ++k)
					v[k] = _mm256_load_si256((const __m256i*)(src + start + k * 16));

				for (int row = 0; row < add_count; ++row)
					for (int k = 0; k < 8; ++k)
						v[k] = _mm256_add_epi16(v[k], _mm256_load_si256((const __m256i*)(add[row] + start + k * 16)));

				for (int row = 0; row < sub_count; ++row)
					for (int k = 0; k < 8; ++k)
						v[k] = _mm256_sub_epi16(v[k], _mm256_load_si256((const __m256i*)(sub[row] + start + k * 16)));

				for (int k = 0; k < 8; ++k)
					_mm256_store_si256((__m256i*)(dst + start + k * 16), v[k]);
			}
		}

		// Builds one perspective from the refresh cache instead of from the parent.
		__declspec(noinline) void refresh_accumulator(const board& chess_board, int perspective) const
		{
			uint8_t king_square = chess_board.king_square[perspective];
			bool mirror = perspective_mirror(king_square, perspective);
			refresh_entry& entry = refresh_cache[perspective][king_square];

			// Up to 32 pieces and 4 castling rights either way.
			const int16_t* add[36];
			const int16_t* sub[36];
			int add_count = 0;
			int sub_count = 0;

			for (int color = 0; color < COLOR_NB; ++color)
			{
				for (int piece = 0; piece < PIECE_NB; ++piece)
				{
					if (piece == KING && color == perspective)
						continue;

					uint64_t now = chess_board.pieces[color][piece];
					uint64_t before = entry.pieces[color][piece];

					uint64_t appeared = now & ~before;
					while (appeared)
						add[add_count++] = embedding_row(get_embedding_index(king_square, perspective, color, piece, pop_lsb(appeared)));

					uint64_t disappeared = before & ~now;
					while (disappeared)
						sub[sub_count++] = embedding_row(get_embedding_index(king_square, perspective, color, piece, pop_lsb(disappeared)));

					entry.pieces[color][piece] = now;
				}
			}

			for (int right = 0; right < 4; ++right)
			{
				bool now = (chess_board.castling_rights >> right) & 1;
				bool before = (entry.castling_rights >> right) & 1;

				if (now && !before)
					add[add_count++] = embedding_row(get_castling_embedding_index(perspective, right, mirror));
				else if (before && !now)
					sub[sub_count++] = embedding_row(get_castling_embedding_index(perspective, right, mirror));
			}
			entry.castling_rights = chess_board.castling_rights;

			apply_rows(entry.accumulator, entry.accumulator, add, add_count, sub, sub_count);
			std::memcpy(accumulator[perspective], entry.accumulator, sizeof(entry.accumulator));
			accumulator_ready[perspective] = true;
		}

		// Fills in one perspective: walks back to the nearest ancestor that has it, then applies
		// the moves since then. If this side's king moved on the way, refreshes instead.
		__forceinline void ensure_accumulator(const board& chess_board, int perspective) const
		{
			if (accumulator_ready[perspective])
				return;

			const NNUE* pending[MAX_DEPTH + 2];
			int pending_count = 0;
			const NNUE* node = this;

			while (!node->accumulator_ready[perspective])
			{
				if (node->moved_king_color == perspective)
				{
					refresh_accumulator(chess_board, perspective);
					return;
				}

				pending[pending_count++] = node;
				node = node->parent;
			}

			// This side's king has not moved since `node`, so one king square serves the whole path.
			uint8_t king_square = chess_board.king_square[perspective];
			bool mirror = perspective_mirror(king_square, perspective);

			while (pending_count > 0)
			{
				const NNUE* next = pending[--pending_count];

				const int16_t* add[2];
				const int16_t* sub[2 + 4];
				int add_count = 0;
				int sub_count = 0;

				for (int i = 0; i < next->added_count; ++i)
				{
					const piece_on_square& p = next->added[i];
					add[add_count++] = embedding_row(get_embedding_index(king_square, perspective, p.color, p.piece, p.square));
				}

				for (int i = 0; i < next->removed_count; ++i)
				{
					const piece_on_square& p = next->removed[i];
					sub[sub_count++] = embedding_row(get_embedding_index(king_square, perspective, p.color, p.piece, p.square));
				}

				if (next->lost_castling_rights)
				{
					for (int right = 0; right < 4; ++right)
						if ((next->lost_castling_rights >> right) & 1)
							sub[sub_count++] = embedding_row(get_castling_embedding_index(perspective, right, mirror));
				}

				apply_rows(next->accumulator[perspective], node->accumulator[perspective], add, add_count, sub, sub_count);
				next->accumulator_ready[perspective] = true;
				node = next;
			}
		}

	public:
		// Needs both accumulators to be ready: call it after build_accumulator(), or use evaluate().
		__forceinline int forward(int color) const
		{
			const int16_t* __restrict us = accumulator[color];
			const int16_t* __restrict them = accumulator[color ^ 1];

			const __m256i zero = _mm256_setzero_si256();
			const __m256i qa = _mm256_set1_epi16((short)QA);
			const __m256i half_step = _mm256_set1_epi16(256);

			// Clamped inputs, squared and rounded to 7 bits: 0..127 in steps of 512. That loses a
			// little precision, but lets the int8 weights be used without widening them first.
			alignas(32) uint8_t squared[INPUT];

			for (int half = 0; half < 2; ++half)
			{
				const int16_t* __restrict in = half == 0 ? us : them;

				for (int i = 0; i < EMBEDDING_DIM; i += 32)
				{
					__m256i lo = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(in + i)), zero), qa);
					__m256i hi = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(in + i + 16)), zero), qa);

					// 255 * 255 + 256 still fits an unsigned 16-bit lane.
					lo = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(lo, lo), half_step), 9);
					hi = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(hi, hi), half_step), 9);

					// packus works per 128-bit lane; the permute restores the order.
					__m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xD8);
					_mm256_store_si256((__m256i*)(squared + half * EMBEDDING_DIM + i), packed);
				}
			}

			static_assert(H1 == 32, "the four accumulators below hold exactly 32 outputs");

			const __m256i ones = _mm256_set1_epi16(1);
			__m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;

			for (int i = 0; i < INPUT; i += 4)
			{
				int group_bits;
				std::memcpy(&group_bits, squared + i, sizeof(group_bits));

				const __m256i group = _mm256_set1_epi32(group_bits);
				const __m256i* w = (const __m256i*)(fc1_w + (size_t)i * H1);

				// maddubs can't saturate: 2 * 127 * 128 = 32512.
				a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(group, _mm256_load_si256(w + 0)), ones));
				a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(group, _mm256_load_si256(w + 1)), ones));
				a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(group, _mm256_load_si256(w + 2)), ones));
				a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(group, _mm256_load_si256(w + 3)), ones));
			}

			// Back to the scale of the exact squares, which is the scale of the biases.
			const __m256i* bias = (const __m256i*)fc1_b;
			a0 = _mm256_add_epi32(_mm256_slli_epi32(a0, 9), _mm256_load_si256(bias + 0));
			a1 = _mm256_add_epi32(_mm256_slli_epi32(a1, 9), _mm256_load_si256(bias + 1));
			a2 = _mm256_add_epi32(_mm256_slli_epi32(a2, 9), _mm256_load_si256(bias + 2));
			a3 = _mm256_add_epi32(_mm256_slli_epi32(a3, 9), _mm256_load_si256(bias + 3));

			alignas(32) float h1[H1];

			const __m256 fc1_dequant = _mm256_set1_ps(1.0f / (float)((int64_t)QA * QA * QB));
			const __m256 zero_ps = _mm256_setzero_ps();

			_mm256_store_ps(h1 + 0, _mm256_max_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a0), fc1_dequant), zero_ps));
			_mm256_store_ps(h1 + 8, _mm256_max_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a1), fc1_dequant), zero_ps));
			_mm256_store_ps(h1 + 16, _mm256_max_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a2), fc1_dequant), zero_ps));
			_mm256_store_ps(h1 + 24, _mm256_max_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a3), fc1_dequant), zero_ps));

			alignas(32) float h2[H2];
			for (int o = 0; o < H2; ++o)
			{
				float s = fc2_b[o];
				const float* __restrict w = fc2_w + o * H1;
				for (int i = 0; i < H1; ++i)
					s += w[i] * h1[i];
				h2[o] = s > 0.0f ? s : 0.0f;
			}

			float out = fc3_b[0];
			for (int i = 0; i < H2; ++i)
				out += fc3_w[i] * h2[i];

			out = fminf(fmaxf(out, -0.999999f), 0.999999f);
			return (int)(atanh(out) * 400.0f);
		}

		__forceinline void build_accumulator(const board& chess_board)
		{
			std::memset(accumulator, 0, sizeof(accumulator));

			accumulator_ready[WHITE] = accumulator_ready[BLACK] = true;
			output_ready[WHITE] = output_ready[BLACK] = false;

			for (int color = 0; color < COLOR_NB; ++color)
			{
				for (int piece = 0; piece < PIECE_NB; ++piece)
				{
					uint64_t pieces = chess_board.pieces[color][piece];
					while (pieces)
					{
						int square = pop_lsb(pieces);

						if (pieces)
						{
							int next_square = lsb(pieces);
							for (int perspective = 0; perspective < COLOR_NB; ++perspective)
							{
								int next_idx = get_embedding_index(chess_board.king_square[perspective], perspective, color, piece, next_square);
								_mm_prefetch((const char*)(embeddings + next_idx * EMBEDDING_DIM), _MM_HINT_T0);
							}
						}

						add_piece(chess_board.king_square, color, piece, square);
					}
				}
			}

			for (int perspective = 0; perspective < COLOR_NB; ++perspective)
			{
				bool mirror = perspective_mirror(chess_board.king_square[perspective], perspective);

				if (chess_board.castling_rights & CASTLE_WHITE_KINGSIDE_RIGHT)
					add_castling_right(perspective, 0, mirror);

				if (chess_board.castling_rights & CASTLE_WHITE_QUEENSIDE_RIGHT)
					add_castling_right(perspective, 1, mirror);

				if (chess_board.castling_rights & CASTLE_BLACK_KINGSIDE_RIGHT)
					add_castling_right(perspective, 2, mirror);

				if (chess_board.castling_rights & CASTLE_BLACK_QUEENSIDE_RIGHT)
					add_castling_right(perspective, 3, mirror);
			}
		}

		// Makes this the network state after `action`, played on prev_board to reach new_board.
		// Only records the change; `previous` must outlive this object.
		__forceinline void set_move(const NNUE& previous, const board& new_board, const board& prev_board, uint16_t action)
		{
			parent = &previous;
			accumulator_ready[WHITE] = accumulator_ready[BLACK] = false;
			output_ready[WHITE] = output_ready[BLACK] = false;

			int from = from_sq(action);
			int to = to_sq(action);
			int action_flags = flags(action);

			uint8_t color = (uint8_t)full_piece_color(prev_board.squares[from]);
			uint8_t piece = (uint8_t)full_piece_piece(prev_board.squares[from]);
			uint8_t new_piece = is_promo(action_flags) ? (uint8_t)promo_piece(action_flags) : piece;

			moved_king_color = piece == KING ? color : (uint8_t)COLOR_NB;
			lost_castling_rights = prev_board.castling_rights & ~new_board.castling_rights;

			removed[0] = { color, piece, (uint8_t)from };
			removed_count = 1;
			added[0] = { color, new_piece, (uint8_t)to };
			added_count = 1;

			uint8_t captured = prev_board.squares[to];

			if (captured != 0xFF)
			{
				removed[removed_count++] = { (uint8_t)full_piece_color(captured), (uint8_t)full_piece_piece(captured), (uint8_t)to };
			}
			else if (action_flags == EN_PASSANT)
			{
				removed[removed_count++] = { (uint8_t)(color ^ 1), PAWN, (uint8_t)(color == WHITE ? to - 8 : to + 8) };
			}
			else if (action_flags >= CASTLE_WHITE_KINGSIDE)
			{
				bool kingside = to > from;
				removed[removed_count++] = { color, ROOK, (uint8_t)(kingside ? to + 1 : to - 2) };
				added[added_count++] = { color, ROOK, (uint8_t)(kingside ? to - 1 : to + 1) };
			}
		}

		// Network score of chess_board, the position this object stands for, for the side to move.
		__forceinline int evaluate(const board& chess_board) const
		{
			int color = chess_board.side_to_move;

			if (!output_ready[color])
			{
				ensure_accumulator(chess_board, WHITE);
				ensure_accumulator(chess_board, BLACK);

				output[color] = forward(color);
				output_ready[color] = true;
			}

			return output[color];
		}

		__forceinline void test(const board& chess_board)
		{
			ensure_accumulator(chess_board, WHITE);
			ensure_accumulator(chess_board, BLACK);

			NNUE temp = *this;
			temp.build_accumulator(chess_board);

			for (int perspective = 0; perspective < COLOR_NB; ++perspective)
			{
				for (int i = 0; i < EMBEDDING_DIM; ++i)
				{
					if (accumulator[perspective][i] != temp.accumulator[perspective][i])
					{
						std::cout << "Mismatch at perspective " << perspective << " index " << i << ": " << accumulator[perspective][i] << " vs " << temp.accumulator[perspective][i] << std::endl;
						return;
					}
				}
			}
		}
	};