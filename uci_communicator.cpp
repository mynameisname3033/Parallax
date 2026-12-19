#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>
#include "uci_communicator.h"
#include "action.h"
#include "action_generator.h"
#include "board.h"
#include "search.h"

static std::vector<std::string> split(const std::string& s)
{
	std::stringstream ss(s);
	std::vector<std::string> tokens;
	std::string tok;

	while (ss >> tok)
		tokens.push_back(tok);

	return tokens;
}

// Parses a GUI-supplied integer without throwing. An out-of-range value is clamped
// to [lo, hi]; anything that is not a number returns false and leaves `out` alone.
static bool parse_int(const std::string& token, int64_t lo, int64_t hi, int64_t& out)
{
	int64_t value;

	try
	{
		value = std::stoll(token);
	}
	catch (const std::out_of_range&)
	{
		value = (!token.empty() && token[0] == '-') ? LLONG_MIN : LLONG_MAX;
	}
	catch (...)
	{
		return false;
	}

	out = std::clamp(value, lo, hi);
	return true;
}

template <typename T>
static void parse_into(const std::string& token, int64_t lo, int64_t hi, T& field)
{
	int64_t value;
	if (parse_int(token, lo, hi, value))
		field = (T)value;
}

// Finds the legal move written as `action_str` (UCI long algebraic, e.g. e2e4, e1g1, e7e8q).
// Returns 0 if it is not a legal move in this position.
static uint16_t find_legal_action(const board& chess_board, std::string action_str)
{
	for (char& c : action_str)
		c = (char)tolower((unsigned char)c);

	action_list legal_actions = generate_legal_actions(chess_board);
	for (int i = 0; i < legal_actions.count; ++i)
	{
		if (action_to_string(legal_actions.actions[i], chess_board.side_to_move) == action_str)
			return legal_actions.actions[i];
	}

	return 0;
}

static bool has_one_king_each(const board& chess_board)
{
	return __popcnt64(chess_board.pieces[WHITE][KING]) == 1 && __popcnt64(chess_board.pieces[BLACK][KING]) == 1;
}

void set_position(board& chess_board, const std::string& command)
{
	std::vector<std::string> tokens = split(command);

	if (tokens.size() < 2)
		return;

	int idx = 1;
	board new_board = chess_board;

	if (tokens[idx] == "startpos")
	{
		new_board.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
		++idx;
	}
	else if (tokens[idx] == "fen")
	{
		++idx;

		// A FEN has up to six fields; GUIs may leave out the trailing ones (the move
		// counters, sometimes also castling and en passant), so read until "moves".
		std::vector<std::string> fields;
		while (idx < (int)tokens.size() && tokens[idx] != "moves" && fields.size() < 6)
			fields.push_back(tokens[idx++]);

		if (fields.empty())
			return;

		static const char* defaults[] = { "", "w", "-", "-" };
		for (size_t i = fields.size(); i < 4; ++i)
			fields.push_back(defaults[i]);

		std::string fen;
		for (size_t i = 0; i < fields.size(); ++i)
			fen += (i ? " " : "") + fields[i];

		if (!new_board.load_fen(fen) || !has_one_king_each(new_board))
		{
			uci_send("info string Invalid FEN, position not changed: " + fen);
			return;
		}
	}

	if (idx < (int)tokens.size() && tokens[idx++] == "moves")
	{
		while (idx < (int)tokens.size())
		{
			const std::string& action_str = tokens[idx++];
			uint16_t current_action = find_legal_action(new_board, action_str);

			if (current_action == 0)
			{
				// Later moves would be played from the wrong position, so stop here.
				uci_send("info string Illegal move " + action_str + ", ignoring it and the moves after it");
				break;
			}

			new_board.make_action(current_action);
		}
	}

	chess_board = new_board;
}

go_params parse_go_command(const std::string& input)
{
	go_params params;
	std::vector<std::string> tokens = split(input);

	for (int i = 1; i < (int)tokens.size(); i++)
	{
		std::string t = tokens[i];

		if (t == "wtime" && i + 1 < (int)tokens.size())
			parse_into(tokens[++i], INT_MIN, INT_MAX, params.wtime);

		else if (t == "btime" && i + 1 < (int)tokens.size())
			parse_into(tokens[++i], INT_MIN, INT_MAX, params.btime);

		else if (t == "winc" && i + 1 < (int)tokens.size())
			parse_into(tokens[++i], 0, INT_MAX, params.winc);

		else if (t == "binc" && i + 1 < (int)tokens.size())
			parse_into(tokens[++i], 0, INT_MAX, params.binc);

		else if (t == "movetime" && i + 1 < (int)tokens.size())
			parse_into(tokens[++i], 1, INT_MAX, params.movetime);

		else if (t == "depth" && i + 1 < (int)tokens.size())
			parse_into(tokens[++i], 1, INT_MAX, params.depth);

		else if (t == "nodes" && i + 1 < (int)tokens.size())
			parse_into(tokens[++i], 0, LLONG_MAX, params.nodes);

		else if (t == "infinite")
			params.infinite = true;

		else if (t == "ponder")
			params.ponder = true;
	}

	return params;
}
