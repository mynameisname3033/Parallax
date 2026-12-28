#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <cctype>
#include <sstream>
#include <intrin0.inl.h>
#include "piece.h"
#include "action.h"
#include "zobrist_hash.h"
#include "options.h"
#include "init.h"

enum castling_rights : uint8_t
{
	CASTLE_WHITE_KINGSIDE_RIGHT = 1 << 0,
	CASTLE_WHITE_QUEENSIDE_RIGHT = 1 << 1,
	CASTLE_BLACK_KINGSIDE_RIGHT = 1 << 2,
	CASTLE_BLACK_QUEENSIDE_RIGHT = 1 << 3
};

struct board
{
	uint64_t pieces[COLOR_NB][PIECE_NB];
	uint64_t occupied[COLOR_NB];
	uint8_t squares[64];
	uint64_t hash;

	// Hashes of parts of the position, used as keys by the correction history: the pawns, the
	// minor pieces with both kings, and each side's pieces other than pawns (king included).
	uint64_t pawn_hash;
	uint64_t minor_hash;
	uint64_t non_pawn_hash[COLOR_NB];

	// Hashes of the positions leading to this one, for repetition detection. The ring is shared
	// by all boards so that copying a board stays cheap: each board owns the entries up to its
	// own history_idx, and a copy that makes moves only writes after them. That fits copy-make
	// search (a line is finished before its sibling starts), but only one thread at a time may
	// make moves, and a board must not be used again after a copy of it has made more than
	// HISTORY_SLOTS - REPETITION_SLOTS moves.
	static constexpr int HISTORY_SLOTS = 1024;
	static inline uint64_t history[HISTORY_SLOTS];
	unsigned history_idx;

	// Positions since the last irreversible move, this one included. Only the newest
	// REPETITION_SLOTS are looked at, which is plenty since a repetition that old cannot
	// change the search.
	static constexpr int REPETITION_SLOTS = 128;
	int repetition_idx;
	int halfmove_clock;

	uint8_t king_square[COLOR_NB];
	int8_t en_passant_square;
	uint8_t castling_rights;

	int side_to_move;

	__forceinline bool load_fen(const std::string& fen)
	{
		for (int color = 0; color < COLOR_NB; ++color)
		{
			occupied[color] = 0;
			for (int piece = 0; piece < PIECE_NB; ++piece)
				pieces[color][piece] = 0;
		}

		for (int square = 0; square < 64; ++square)
			squares[square] = 0xFF;

		castling_rights = 0;
		en_passant_square = -1;

		std::istringstream iss(fen);
		std::string placement, side, castling, ep;
		iss >> placement >> side >> castling >> ep;

		int fen_halfmove = 0;
		if (iss >> fen_halfmove)
		{
			halfmove_clock = fen_halfmove;
		}
		else
		{
			halfmove_clock = 0;
		}

		// Every rank must describe exactly 8 squares, and there must be 8 ranks.
		int rank = 7;
		int file = 0;

		for (char c : placement)
		{
			if (c == '/')
			{
				if (file != 8 || rank == 0)
					return false;

				--rank;
				file = 0;
			}
			else if (c >= '1' && c <= '8')
			{
				file += c - '0';
				if (file > 8)
					return false;
			}
			else
			{
				if (file >= 8)
					return false;

				int square = rank * 8 + file;
				int color = isupper(c) ? WHITE : BLACK;
				int piece;

				switch (tolower(c))
				{
					case 'p': piece = PAWN;   break;
					case 'n': piece = KNIGHT; break;
					case 'b': piece = BISHOP; break;
					case 'r': piece = ROOK;   break;
					case 'q': piece = QUEEN;  break;
					case 'k': piece = KING;   break;
					default: return false;
				}

				uint64_t mask = 1ull << square;
				pieces[color][piece] |= mask;
				occupied[color] |= mask;
				squares[square] = create_full_piece(color, piece);

				if (piece == KING)
					king_square[color] = square;

				++file;
			}
		}

		if (rank != 0 || file != 8)
			return false;

		side_to_move = (side == "w") ? WHITE : BLACK;

		if (castling != "-")
		{
			for (char c : castling)
			{
				switch (c)
				{
					case 'K': castling_rights |= CASTLE_WHITE_KINGSIDE_RIGHT; break;
					case 'Q': castling_rights |= CASTLE_WHITE_QUEENSIDE_RIGHT; break;
					case 'k': castling_rights |= CASTLE_BLACK_KINGSIDE_RIGHT; break;
					case 'q': castling_rights |= CASTLE_BLACK_QUEENSIDE_RIGHT; break;
				}
			}
		}

		// Drop castling rights the FEN claims but the pieces don't allow: castling
		// would otherwise move a rook that isn't there.
		if (squares[4] != create_full_piece(WHITE, KING))
			castling_rights &= ~(CASTLE_WHITE_KINGSIDE_RIGHT | CASTLE_WHITE_QUEENSIDE_RIGHT);
		if (squares[7] != create_full_piece(WHITE, ROOK))
			castling_rights &= ~CASTLE_WHITE_KINGSIDE_RIGHT;
		if (squares[0] != create_full_piece(WHITE, ROOK))
			castling_rights &= ~CASTLE_WHITE_QUEENSIDE_RIGHT;
		if (squares[60] != create_full_piece(BLACK, KING))
			castling_rights &= ~(CASTLE_BLACK_KINGSIDE_RIGHT | CASTLE_BLACK_QUEENSIDE_RIGHT);
		if (squares[63] != create_full_piece(BLACK, ROOK))
			castling_rights &= ~CASTLE_BLACK_KINGSIDE_RIGHT;
		if (squares[56] != create_full_piece(BLACK, ROOK))
			castling_rights &= ~CASTLE_BLACK_QUEENSIDE_RIGHT;

		if (ep != "-")
		{
			if (ep.size() < 2)
				return false;

			int file = ep[0] - 'a';
			int rank = ep[1] - '1';
			if (file < 0 || file > 7 || rank != (side_to_move == WHITE ? 5 : 2))
				return false;

			en_passant_square = rank * 8 + file;

			// As in make_action: drop an en passant square no pawn can capture onto.
			if (!(pawn_attacks[side_to_move ^ 1][en_passant_square] & pieces[side_to_move][PAWN]))
				en_passant_square = -1;
		}

		pawn_hash = 0;
		minor_hash = 0;
		non_pawn_hash[WHITE] = 0;
		non_pawn_hash[BLACK] = 0;
		for (int square = 0; square < 64; ++square)
		{
			if (squares[square] != 0xFF)
				toggle_correction_hashes(full_piece_color(squares[square]), full_piece_piece(squares[square]), square);
		}

		hash = zobrist_hash(*this);

		repetition_idx = 0;
		push_repetition();

		return true;
	}

	// Adds the piece to, or removes it from, the correction history keys it belongs to.
	__forceinline void toggle_correction_hashes(int color, int piece, int square)
	{
		uint64_t key = zobrist_piece[color][piece][square];

		if (piece == PAWN)
		{
			pawn_hash ^= key;
			return;
		}

		non_pawn_hash[color] ^= key;
		if (piece == KNIGHT || piece == BISHOP || piece == KING)
			minor_hash ^= key;
	}

	__forceinline void make_action(uint16_t action)
	{
		hash ^= zobrist_side;
		if (en_passant_square != -1)
			hash ^= zobrist_ep[en_passant_square & 7];

		int from = from_sq(action);
		int to = to_sq(action);
		int action_flags = flags(action);

		int piece = full_piece_piece(squares[from]);
		int color = full_piece_color(squares[from]);

		uint64_t from_mask = 1ull << from;
		uint64_t to_mask = 1ull << to;

		pieces[color][piece] &= ~from_mask;
		occupied[color] &= ~from_mask;

		pieces[color][piece] |= to_mask;
		occupied[color] |= to_mask;

		hash ^= zobrist_piece[color][piece][from];
		hash ^= zobrist_piece[color][piece][to];

		toggle_correction_hashes(color, piece, from);
		toggle_correction_hashes(color, piece, to);

		uint8_t full_captured_piece = squares[to];
		if (full_captured_piece != 0xFF)
		{
			int captured_piece = full_piece_piece(full_captured_piece);
			int captured_color = full_piece_color(full_captured_piece);

			pieces[captured_color][captured_piece] &= ~to_mask;
			occupied[captured_color] &= ~to_mask;

			hash ^= zobrist_piece[captured_color][captured_piece][to];

			toggle_correction_hashes(captured_color, captured_piece, to);

			if (captured_piece == ROOK)
			{
				hash ^= zobrist_castle[castling_rights];

				if (to == 0)
					castling_rights &= ~CASTLE_WHITE_QUEENSIDE_RIGHT;
				if (to == 7)
					castling_rights &= ~CASTLE_WHITE_KINGSIDE_RIGHT;
				if (to == 56)
					castling_rights &= ~CASTLE_BLACK_QUEENSIDE_RIGHT;
				if (to == 63)
					castling_rights &= ~CASTLE_BLACK_KINGSIDE_RIGHT;

				hash ^= zobrist_castle[castling_rights];
			}
		}

		if ((piece == PAWN) || (full_captured_piece != 0xFF) || (action_flags == EN_PASSANT))
		{
			halfmove_clock = 0;
			repetition_idx = 0;
		}
		else
		{
			halfmove_clock++;
		}

		en_passant_square = -1;

		if (piece == PAWN)
		{
			if (is_promo(action_flags))
			{
				int promo = promo_piece(action_flags);

				pieces[color][PAWN] &= ~to_mask;
				pieces[color][promo] |= to_mask;

				squares[to] = create_full_piece(color, promo);
				squares[from] = 0xFF;

				hash ^= zobrist_piece[color][PAWN][to];
				hash ^= zobrist_piece[color][promo][to];

				toggle_correction_hashes(color, PAWN, to);
				toggle_correction_hashes(color, promo, to);

				side_to_move ^= 1;

				push_repetition();

				return;
			}

			// Only record an en passant square when an enemy pawn could capture onto it, so
			// positions that differ only by an unusable en passant square hash the same.
			if (action_flags == DOUBLE_PAWN)
			{
				int ep_square = color == WHITE ? to - 8 : to + 8;
				if (pawn_attacks[color][ep_square] & pieces[color ^ 1][PAWN])
				{
					en_passant_square = ep_square;
					hash ^= zobrist_ep[en_passant_square & 7];
				}
			}

			if (action_flags == EN_PASSANT)
			{
				int captured_pawn_square = color == WHITE ? to - 8 : to + 8;
				uint64_t captured_pawn_mask = 1ull << captured_pawn_square;

				pieces[color ^ 1][PAWN] &= ~captured_pawn_mask;
				occupied[color ^ 1] &= ~captured_pawn_mask;

				squares[captured_pawn_square] = 0xFF;
				hash ^= zobrist_piece[color ^ 1][PAWN][captured_pawn_square];

				toggle_correction_hashes(color ^ 1, PAWN, captured_pawn_square);
			}
		}
		else if (piece == KING)
		{
			hash ^= zobrist_castle[castling_rights];

			if (color == WHITE)
				castling_rights &= ~(CASTLE_WHITE_KINGSIDE_RIGHT | CASTLE_WHITE_QUEENSIDE_RIGHT);
			else
				castling_rights &= ~(CASTLE_BLACK_KINGSIDE_RIGHT | CASTLE_BLACK_QUEENSIDE_RIGHT);

			hash ^= zobrist_castle[castling_rights];

			if (action_flags == CASTLE_WHITE_KINGSIDE)
			{
				pieces[WHITE][ROOK] &= ~(1ull << 7);
				occupied[WHITE] &= ~(1ull << 7);

				pieces[WHITE][ROOK] |= (1ull << 5);
				occupied[WHITE] |= (1ull << 5);

				squares[5] = create_full_piece(WHITE, ROOK);
				squares[7] = 0xFF;

				hash ^= zobrist_piece[WHITE][ROOK][7];
				hash ^= zobrist_piece[WHITE][ROOK][5];

				toggle_correction_hashes(WHITE, ROOK, 7);
				toggle_correction_hashes(WHITE, ROOK, 5);
			}
			else if (action_flags == CASTLE_WHITE_QUEENSIDE)
			{
				pieces[WHITE][ROOK] &= ~(1ull << 0);
				occupied[WHITE] &= ~(1ull << 0);

				pieces[WHITE][ROOK] |= (1ull << 3);
				occupied[WHITE] |= (1ull << 3);

				squares[3] = create_full_piece(WHITE, ROOK);
				squares[0] = 0xFF;

				hash ^= zobrist_piece[WHITE][ROOK][0];
				hash ^= zobrist_piece[WHITE][ROOK][3];

				toggle_correction_hashes(WHITE, ROOK, 0);
				toggle_correction_hashes(WHITE, ROOK, 3);
			}
			else if (action_flags == CASTLE_BLACK_KINGSIDE)
			{
				pieces[BLACK][ROOK] &= ~(1ull << 63);
				occupied[BLACK] &= ~(1ull << 63);

				pieces[BLACK][ROOK] |= (1ull << 61);
				occupied[BLACK] |= (1ull << 61);

				squares[61] = create_full_piece(BLACK, ROOK);
				squares[63] = 0xFF;

				hash ^= zobrist_piece[BLACK][ROOK][63];
				hash ^= zobrist_piece[BLACK][ROOK][61];

				toggle_correction_hashes(BLACK, ROOK, 63);
				toggle_correction_hashes(BLACK, ROOK, 61);
			}
			else if (action_flags == CASTLE_BLACK_QUEENSIDE)
			{
				pieces[BLACK][ROOK] &= ~(1ull << 56);
				occupied[BLACK] &= ~(1ull << 56);

				pieces[BLACK][ROOK] |= (1ull << 59);
				occupied[BLACK] |= (1ull << 59);

				squares[59] = create_full_piece(BLACK, ROOK);
				squares[56] = 0xFF;

				hash ^= zobrist_piece[BLACK][ROOK][56];
				hash ^= zobrist_piece[BLACK][ROOK][59];

				toggle_correction_hashes(BLACK, ROOK, 56);
				toggle_correction_hashes(BLACK, ROOK, 59);
			}

			king_square[color] = to;

			squares[to] = squares[from];
			squares[from] = 0xFF;

			side_to_move ^= 1;

			push_repetition();

			return;
		}
		else if (piece == ROOK)
		{
			hash ^= zobrist_castle[castling_rights];

			if (from == 0)
				castling_rights &= ~CASTLE_WHITE_QUEENSIDE_RIGHT;
			else if (from == 7)
				castling_rights &= ~CASTLE_WHITE_KINGSIDE_RIGHT;
			else if (from == 56)
				castling_rights &= ~CASTLE_BLACK_QUEENSIDE_RIGHT;
			else if (from == 63)
				castling_rights &= ~CASTLE_BLACK_KINGSIDE_RIGHT;

			hash ^= zobrist_castle[castling_rights];
		}

		squares[to] = squares[from];
		squares[from] = 0xFF;

		side_to_move ^= 1;

		push_repetition();
	}

	__forceinline void push_repetition()
	{
		history[++history_idx & (HISTORY_SLOTS - 1)] = hash;
		++repetition_idx;
	}

	__forceinline void make_null_action()
	{
		hash ^= zobrist_side;

		if (en_passant_square != -1)
			hash ^= zobrist_ep[en_passant_square & 7];

		en_passant_square = -1;
		side_to_move ^= 1;

		++halfmove_clock;

		repetition_idx = 0;
		push_repetition();
	}

	__forceinline bool is_draw(int ply) const
	{
		if (halfmove_clock >= 100)
			return true;

		int start = repetition_idx - 3;

		int root_idx = repetition_idx - ply - 1;
		int matches = 0;

		int oldest = std::max(repetition_idx - REPETITION_SLOTS, 0);

		for (int i = start; i >= oldest; i -= 2)
		{
			// This position is number repetition_idx - 1 and sits at history_idx.
			if (history[(history_idx - (repetition_idx - 1 - i)) & (HISTORY_SLOTS - 1)] == hash)
			{
				if (i >= root_idx)
					return true;

				if (++matches >= 2)
					return true;
			}
		}

		if (pieces[WHITE][PAWN] || pieces[BLACK][PAWN] ||
			pieces[WHITE][ROOK] || pieces[BLACK][ROOK] ||
			pieces[WHITE][QUEEN] || pieces[BLACK][QUEEN])
		{
			return false;
		}

		int white_knights = __popcnt64(pieces[WHITE][KNIGHT]);
		int black_knights = __popcnt64(pieces[BLACK][KNIGHT]);
		int white_bishops = __popcnt64(pieces[WHITE][BISHOP]);
		int black_bishops = __popcnt64(pieces[BLACK][BISHOP]);

		int total_minors = white_knights + black_knights + white_bishops + black_bishops;

		if (total_minors <= 1)
		{
			return true;
		}

		if (total_minors == 2 && white_bishops == 1 && black_bishops == 1)
		{
			int white_bishop_square = _tzcnt_u64(pieces[WHITE][BISHOP]);
			int black_bishop_square = _tzcnt_u64(pieces[BLACK][BISHOP]);

			int white_bishop_color = ((white_bishop_square >> 3) + (white_bishop_square & 7)) % 2;
			int black_bishop_color = ((black_bishop_square >> 3) + (black_bishop_square & 7)) % 2;

			if (white_bishop_color == black_bishop_color)
			{
				return true;
			}
		}

		return false;
	}
};