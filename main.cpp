#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#include <thread>
#include <chrono>
#include "action_generator.h"
#include "board.h"
#include "action.h"
#include "init.h"
#include "search.h"
#include "nnue.h"
#include "zobrist_hash.h"
#include "uci_communicator.h"
#include "parameters.h"
#include "options.h"

// PARALLAX_VERSION (e.g. 1.0.1) is injected by the build from ParallaxVersion in Chess.vcxproj.
#define PARALLAX_STR2(x) #x
#define PARALLAX_STR(x) PARALLAX_STR2(x)
#ifdef PARALLAX_VERSION
#define PARALLAX_VER_STR PARALLAX_STR(PARALLAX_VERSION)
#else
#define PARALLAX_VER_STR "dev"
#endif

static uint64_t perft(const board& chess_board, int depth)
{
	if (depth == 0)
		return 1;

	action_list legal_actions = generate_legal_actions(chess_board);
	uint64_t nodes = 0;

	for (int i = 0; i < legal_actions.count; ++i)
	{
		uint16_t action = legal_actions.actions[i];

		board temp = chess_board;
		temp.make_action(action);
		nodes += perft(temp, depth - 1);
	}

	return nodes;
}

static uint64_t perft_divide(board& chess_board, int depth)
{
	uint64_t total_nodes = 0;
	action_list legal_actions = generate_legal_actions(chess_board);

	for (int i = 0; i < legal_actions.count; ++i)
	{
		uint16_t action = legal_actions.actions[i];

		board temp = chess_board;
		temp.make_action(action);

		uint64_t nodes = perft(temp, depth - 1);
		std::cout << action_to_string(action, temp.side_to_move) << ", nodes: " << nodes << std::endl;

		total_nodes += nodes;
	}

	return total_nodes;
}

static std::vector<std::string> split(const std::string& s)
{
	std::stringstream ss(s);
	std::vector<std::string> tokens;
	std::string tok;

	while (ss >> tok)
		tokens.push_back(tok);

	return tokens;
}

// Fixed positions for "bench": openings, middlegames and endgames, each with at least
// two legal moves (a single legal move returns without searching).
static const char* const BENCH_FENS[] =
{
	"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
	"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
	"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 11",
	"4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
	"rq3rk1/ppp2ppp/1bnpb3/3N2B1/3NP3/7P/PPPQ1PP1/2KR3R w - - 7 14",
	"r1bq1r1k/1pp1n1pp/1p1p4/4p2Q/4Pp2/1BNP4/PPP2PPP/3R1RK1 w - - 2 14",
	"r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
	"r1bbk1nr/pp3p1p/2n5/1N4p1/2Np1B2/8/PPP2PPP/2KR1B1R w kq - 0 13",
	"r1bq1rk1/ppp1nppp/4n3/3p3Q/3P4/1BP1B3/PP1N2PP/R4RK1 w - - 1 16",
	"4r1k1/r1q2ppp/ppp2n2/4P3/5Rb1/1N1BQ3/PPP3PP/R5K1 w - - 1 17",
	"2rqkb1r/ppp2p2/2npb1p1/1N1Nn2p/2P1PP2/8/PP2B1PP/R1BQK2R b KQ - 0 11",
	"r1bq1r1k/b1p1npp1/p2p3p/1p6/3PP3/1B2NN2/PP3PPP/R2Q1RK1 w - - 1 16",
	"3r1rk1/p5pp/bpp1pp2/8/q1PP1P2/b3P3/P2NQRPP/1R2B1K1 b - - 6 22",
	"r1q2rk1/2p1bppp/2Pp4/p6b/Q1PNp3/4B3/PP1R1PPP/2K4R w - - 2 18",
	"4k2r/1pb2ppp/1p2p3/1R1p4/3P4/2r1PN2/P4PPP/1R4K1 b - - 3 22",
	"3q2k1/pb3p1p/4pbp1/2r5/PpN2N2/1P2P2P/5PP1/Q2R2K1 b - - 4 26",
	"6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/3N4 b - - 0 1",
	"3b4/5kp1/1p1p1p1p/pP1PpP1P/P1P1P3/3KN3/8/8 w - - 0 1",
	"2K5/p7/7P/5pR1/8/5k2/r7/8 w - - 0 1",
	"8/6pk/1p6/8/PP3p1p/5P2/4KP1q/3Q4 w - - 0 1",
	"7k/3p2pp/4q3/8/4Q3/5Kp1/P6b/8 w - - 0 1",
	"8/2p5/8/2kPKp1p/2p4P/2P5/3P4/8 w - - 0 1",
	"8/1p3pp1/7p/5P1P/2k3P1/8/2K2P2/8 w - - 0 1",
	"8/pp2r1k1/2p1p3/3pP2p/1P1P1P1P/P5KR/8/8 w - - 0 1",
	"8/3p4/p1bk3p/Pp6/1Kp1PpPp/2P2P1P/2P5/5B2 b - - 0 1",
	"5k2/7R/4P2p/5K2/p1r2P1p/8/8/8 b - - 0 1",
	"6k1/6p1/P6p/r1N5/5p2/7P/1b3PP1/4R1K1 w - - 0 1",
	"1r3k2/4q3/2Pp3b/3Bp3/2Q2p2/1p1P2P1/1P2KP2/3N4 w - - 0 1",
	"6k1/4pp1p/3p2p1/P1pPb3/R7/1r2P1PP/3B1P2/6K1 w - - 0 1",
	"8/3p3B/5p2/5P2/p7/PP5b/k7/6K1 w - - 0 1",
	"5rk1/q6p/2p3bR/1pPp1rP1/1P1Pp3/P3B1Q1/1K3P2/R7 w - - 93 90",
	"4rrk1/1p1nq3/p7/2p1P1pp/3P2bp/3Q1Bn1/PPPB4/1K2R1NR w - - 40 21",
	"r3k2r/3nnpbp/q2pp1p1/p7/Pp1PPPP1/4BNN1/1P5P/R2Q1RK1 w kq - 0 16",
	"3Qb1k1/1r2ppb1/pN1n2q1/Pp1Pp1Pr/4P2p/4BP2/4B1R1/1R5K b - - 11 40",
	"4k3/3q1r2/1N2r1b1/3ppN2/2nPP3/1B1R2n1/2R1Q3/3K4 w - - 5 1",
	"8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 1",
	"8/8/8/5N2/8/p7/8/2NK3k w - - 0 1",
	"8/3k4/8/8/8/4B3/4KB2/2B5 w - - 0 1",
	"8/8/1P6/5pr1/8/4R3/7k/2K5 w - - 0 1",
	"8/2p4P/8/kr6/6R1/8/8/1K6 w - - 0 1",
	"8/8/3P3k/8/1p6/8/1P6/1K3n2 b - - 0 1",
	"8/R7/2q5/8/6k1/8/1P5p/K6R w - - 0 124",
	"6k1/3b3r/1p1p4/p1n2p2/1PPNpP1q/P3Q1p1/1R1RB1P1/5K2 b - - 0 1",
	"r2r1n2/pp2bk2/2p1p2p/3q4/3PN1QP/2P3R1/P4PP1/5RK1 w - - 0 1",
	"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
	"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
	"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
	"rnbqkb1r/pp1p1ppp/4pn2/2p5/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
	"r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
	"r2q1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQ1RK1 w - - 0 9",
};

static constexpr int BENCH_DEFAULT_DEPTH = 11;
static constexpr int BENCH_HASH_MB = 16;

// Searches every bench position to a fixed depth from a cleared state (TT, histories) and
// prints the total node count and speed. The node count depends only on the search and
// evaluation, not on the machine or the Hash option, so a pure speed change must keep it
// exactly the same. Must not be called while a search is running.
static void run_bench(int depth)
{
	if (!resize_tt(BENCH_HASH_MB))
	{
		uci_send("info string bench: could not allocate " + std::to_string(BENCH_HASH_MB) + " MB for the hash table");
		return;
	}

	set_search_output(false);

	go_params params;
	params.depth = depth;

	uint64_t total_nodes = 0;
	long long total_ms = 0;
	int count = (int)(sizeof(BENCH_FENS) / sizeof(BENCH_FENS[0]));

	for (int i = 0; i < count; ++i)
	{
		board bench_board = {};
		bench_board.load_fen(BENCH_FENS[i]);
		reset_engine();

		action_list legal_actions = generate_legal_actions(bench_board);
		prepare_search(false);

		auto start = std::chrono::steady_clock::now();
		get_best_action(bench_board, legal_actions, params);
		auto end = std::chrono::steady_clock::now();

		uint64_t nodes = get_search_nodes();
		total_nodes += nodes;
		total_ms += std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

		uci_send("info string bench position " + std::to_string(i + 1) + "/" + std::to_string(count) + " nodes " + std::to_string(nodes));
	}

	set_search_output(true);

	uint64_t nps = total_ms > 0 ? total_nodes * 1000 / (uint64_t)total_ms : 0;

	std::ostringstream out;
	out << "===========================\n";
	out << "Depth          : " << depth << '\n';
	out << "Total time (ms): " << total_ms << '\n';
	out << "Nodes searched : " << total_nodes << '\n';
	out << "Nodes/second   : " << nps;
	uci_send(out.str());

	// Back to the user's Hash size and a clean state for the next game.
	if (!resize_tt(HASH_MB))
		uci_send("info string Could not reallocate " + std::to_string(HASH_MB) + " MB for Hash after bench; using " + std::to_string(BENCH_HASH_MB) + " MB");
	reset_engine();
}

static int parse_bench_depth(const std::vector<std::string>& tokens, size_t index)
{
	if (index >= tokens.size())
		return BENCH_DEFAULT_DEPTH;

	try { return std::clamp(std::stoi(tokens[index]), 1, MAX_DEPTH); }
	catch (...) { return BENCH_DEFAULT_DEPTH; }
}

int main(int argc, char* argv[])
{
	init_parameters();
	init_zobrist_rng();
	init_action_generator();
	init_LAR_table();
	reset_engine();

	// "Parallax.exe bench [depth]": run the bench and exit (for scripts and OpenBench-style use).
	if (argc >= 2 && std::string(argv[1]) == "bench")
	{
		std::vector<std::string> args(argv + 1, argv + argc);
		run_bench(parse_bench_depth(args, 1));
		destroy_parameters();
		return 0;
	}

	board chess_board = {};
	chess_board.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

	std::ios::sync_with_stdio(false);
	std::cin.tie(nullptr);

	std::string input;

	std::thread search_thread;

	auto join_search = [&search_thread]()
	{
		if (search_thread.joinable())
		{
			stop_search();
			search_thread.join();
		}
	};

	while (std::getline(std::cin, input))
	{
		if (input == "uci")
		{
			// Built up and sent in one piece, under the output lock like every other reply.
			std::ostringstream out;

			out << "id name Parallax " << PARALLAX_VER_STR << '\n';
			out << "id author Akhil" << '\n';

			out << "option name Hash type spin default 512 min 1 max 65536" << '\n';
			out << "option name Ponder type check default false" << '\n';
			out << "option name MoveOverhead type spin default 30 min 0 max 5000" << '\n';

#ifdef PARALLAX_TUNING
			// Tuning parameters are only advertised in tuning builds. They are always
			// accepted via setoption (see option_map), just not listed here.
			out << "option name MAX_THINKING_TIME_MS type spin default 15000 min 0 max 10000000" << '\n';
			out << "option name MIN_THINKING_TIME_MS type spin default 5 min 0 max 10000000" << '\n';
			out << "option name TIME_DIVISOR type spin default 25 min 1 max 500" << '\n';

			out << "option name NODE_TM_BASE type spin default 152 min 0 max 400" << '\n';
			out << "option name NODE_TM_SCALE type spin default 120 min 0 max 400" << '\n';
			out << "option name NODE_TM_MIN type spin default 60 min 1 max 400" << '\n';
			out << "option name NODE_TM_MAX type spin default 140 min 1 max 400" << '\n';

			out << "option name INC_FRACTION type spin default 75 min 0 max 200" << '\n';
			out << "option name HARD_LIMIT_MULTIPLIER type spin default 250 min 100 max 1000" << '\n';
			out << "option name INSTABILITY_DIVISOR type spin default 5 min 1 max 100" << '\n';
			out << "option name MAX_INSTABILITY_FACTOR type spin default 150 min 100 max 500" << '\n';
			out << "option name STABILITY_DECREMENT type spin default 2 min 0 max 50" << '\n';
			out << "option name MAX_STABILITY_STEPS type spin default 5 min 0 max 50" << '\n';
			out << "option name MIN_TIME_FACTOR type spin default 40 min 1 max 100" << '\n';
			out << "option name SOFT_TO_HARD_MULTIPLIER type spin default 2 min 1 max 10" << '\n';

			out << "option name GEN_AGE_WEIGHT type spin default 8 min 0 max 256" << '\n';

			out << "option name MIN_LAR_INDEX type spin default 4 min 0 max 218" << '\n';
			out << "option name MIN_LAR_DEPTH_REMAINING type spin default 3 min 0 max " << MAX_DEPTH << '\n';
			out << "option name LAR_REDUCTION_DIVISOR type spin default 7 min 1 max 100" << '\n';

			out << "option name MAX_HISTORY_EXTENSION type spin default 1 min 0 max 4" << '\n';
			out << "option name HISTORY_EXTENSION_THRESHOLD type spin default 3 min 1 max 20" << '\n';

			out << "option name USE_HISTORY_EXTENSION_CAP type spin default 1 min 0 max 1" << '\n';
			out << "option name MAX_HISTORY_EXTENSIONS_PER_LINE type spin default 3 min 0 max " << MAX_DEPTH << '\n';

			out << "option name PV_DEPTH_ADDITION type spin default 1 min 0 max 10" << '\n';

			out << "option name MAX_HEURISTIC_VALUE type spin default 16384 min 0 max 1000000" << '\n';

			out << "option name HISTORY_REDUCTION_DIVISOR type spin default 4000 min 1 max 100000" << '\n';
			out << "option name CONTINUATION_REDUCTION_DIVISOR type spin default 3000 min 1 max 100000" << '\n';
			out << "option name CAPTURE_REDUCTION_DIVISOR type spin default 3000 min 1 max 100000" << '\n';
			out << "option name HEURISTIC_REDUCTION_THRESHOLD type spin default 20 min 0 max 100000" << '\n';

			out << "option name CAPTURE_HISTORY_SEE_SCORE_DIVISOR type spin default 16 min 1 max 4096" << '\n';

			out << "option name CORR_WEIGHT type spin default 8 min 1 max 1024" << '\n';
			out << "option name CORR_GRAIN type spin default 256 min 1 max 4096" << '\n';
			out << "option name CORR_MAX type spin default 16384 min 1 max 1048576" << '\n';

			out << "option name BASE_LAP_INDEX type spin default 3 min 0 max 218" << '\n';
			out << "option name MAX_LAP_DEPTH_REMAINING type spin default 2 min 0 max " << MAX_DEPTH << '\n';

			out << "option name ASPIRATION_WINDOW type spin default 35 min 5 max 500" << '\n';

			out << "option name MAX_QUIESCENCE_DEPTH type spin default 30 min 0 max 64" << '\n';
			out << "option name MAX_QUIET_QUIESCENCE_CHECK_DEPTH type spin default 2 min 0 max " << MAX_DEPTH << '\n';

			out << "option name MAX_RFP_DEPTH_REMAINING type spin default 3 min 0 max " << MAX_DEPTH << '\n';
			out << "option name RFP_MARGIN_MULTIPLIER type spin default 150 min -2500 max 2500" << '\n';

			out << "option name MAX_FP_DEPTH_REMAINING type spin default 1 min 0 max " << MAX_DEPTH << '\n';
			out << "option name FP_MARGIN_MULTIPLIER type spin default 150 min -2500 max 2500" << '\n';

			out << "option name MAX_RAZOR_DEPTH_REMAINING type spin default 3 min 0 max " << MAX_DEPTH << '\n';
			out << "option name RAZOR_MARGIN type spin default 300 min 0 max 2000" << '\n';

			out << "option name MIN_NULL_PRUNING_DEPTH_REMAINING type spin default 3 min 0 max " << MAX_DEPTH << '\n';
			out << "option name BASE_NULL_PRUNING_VERIFICATION_REDUCTION type spin default 3 min 0 max 10" << '\n';
			out << "option name NULL_PRUNING_VERIFICATION_REDUCTION_DIVISOR type spin default 6 min 1 max 100" << '\n';

			out << "option name MIN_SE_DEPTH_REMAINING type spin default 6 min 0 max " << MAX_DEPTH << '\n';
			out << "option name SE_DEPTH_REMAINING_MIN_REDUCTION type spin default 3 min 0 max 100" << '\n';
			out << "option name SE_MARGIN_MULTIPLIER type spin default 2 min 0 max 1000" << '\n';
			out << "option name SE_REDUCTION_BASE type spin default 1 min 0 max 100" << '\n';
			out << "option name SE_REUCTION_DIVISOR type spin default 2 min 1 max 100" << '\n';
			out << "option name SE_DOUBLE_EXTENSION_MARGIN type spin default 300 min 0 max 2000" << '\n';

			out << "option name MIN_IID_DEPTH_REMAINING type spin default 6 min 0 max " << MAX_DEPTH << '\n';
			out << "option name IID_DEPTH_REDUCTION type spin default 3 min 0 max 10" << '\n';

			out << "option name MIN_CHECK_EXTENSION_DEPTH_REMAINING type spin default 2 min 0 max " << MAX_DEPTH << '\n';
			out << "option name MAX_CHECK_EXTENSIONS type spin default 2 min 0 max 10" << '\n';

#endif

			out << "uciok";
			uci_send(out.str());
		}
		else if (input == "isready")
		{
			uci_send("readyok");
		}
		else if (input == "eval")
		{
			NNUE net;
			net.build_accumulator(chess_board);
			uci_send("eval " + std::to_string(net.forward(chess_board.side_to_move)));
		}
		else if (input.rfind("setoption", 0) == 0)
		{
			join_search();

			std::vector<std::string> tokens = split(input);

			std::string name;
			std::string value_str;

			for (int i = 0; i < tokens.size(); i++)
			{
				if (tokens[i] == "name" && i + 1 < tokens.size())
					name = tokens[i + 1];

				if (tokens[i] == "value" && i + 1 < tokens.size())
					value_str = tokens[i + 1];
			}

			auto it = option_map.find(name);
			if (it != option_map.end())
			{
				try
				{
					int value = std::stoi(value_str);

					if (name == "Hash")
					{
						value = std::clamp(value, 1, 65536);

						if (!resize_tt(value))
						{
							uci_send("info string Could not allocate " + std::to_string(value) + " MB for Hash; keeping the previous " + std::to_string(HASH_MB) + " MB table");
							continue;
						}
					}
					else if (name == "MoveOverhead")
					{
						value = std::clamp(value, 0, 5000);
					}

					*it->second = value;
					init_LAR_table();
				}
				catch (...) {}
			}
		}
		else if (input == "bench" || input.rfind("bench ", 0) == 0)
		{
			join_search();

			run_bench(parse_bench_depth(split(input), 1));
		}
		else if (input == "ucinewgame")
		{
			join_search();

			chess_board.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
			reset_engine();
		}
		else if (input.rfind("position", 0) == 0)
		{
			join_search();

			set_position(chess_board, input);
		}
		else if (input.rfind("go", 0) == 0)
		{
			join_search();

			std::vector<std::string> go_tokens = split(input);

			if (go_tokens.size() >= 2 && go_tokens[1] == "perft")
			{
				int depth;
				try { depth = std::stoi(go_tokens.at(2)); }
				catch (...) { continue; }

				auto start = std::chrono::steady_clock::now();

				uint64_t total = 0;

				if (depth >= 1)
				{
					action_list perft_actions = generate_legal_actions(chess_board);
					for (int i = 0; i < perft_actions.count; ++i)
					{
						uint16_t action = perft_actions.actions[i];

						board temp = chess_board;
						temp.make_action(action);

						uint64_t n = perft(temp, depth - 1);
						std::cout << action_to_string(action, 0) << ": " << n << std::endl;

						total += n;
					}
				}
				else
				{
					total = 1;
				}

				auto end = std::chrono::steady_clock::now();
				long ms = (long)std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

				std::cout << "\nNodes searched: " << total << std::endl;
				std::cout << "Time: " << ms << " ms" << std::endl;

				continue;
			}

			action_list legal_actions = generate_legal_actions(chess_board);

			if (legal_actions.count == 0)
			{
				uci_send("bestmove 0000");
				continue;
			}

			go_params params = parse_go_command(input);

			prepare_search(params.ponder);

			search_thread = std::thread([&chess_board, legal_actions, params]() mutable
			{
				uint16_t best = get_best_action(chess_board, legal_actions, params);

				std::string out = "bestmove " + action_to_string(best, 0);
				uint16_t ponder = get_ponder_action();
				if (ponder != 0)
					out += " ponder " + action_to_string(ponder, 0);

				uci_send(out);
			});
		}
		else if (input == "stop")
		{
			join_search();
		}
		else if (input == "ponderhit")
		{
			ponderhit();
		}
		else if (input == "quit")
		{
			join_search();
			break;
		}
	}

	// stdin can close (EOF) mid-search without a "quit"; stop the worker before freeing
	// the weights it reads, and so std::thread's destructor doesn't call std::terminate.
	join_search();
	destroy_parameters();
	return 0;
}
