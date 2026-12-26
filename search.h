#pragma once

#include <cstdint>
#include <string>
#include "board.h"
#include "uci_communicator.h"
#include "action.h"

void reset_engine();
void init_LAR_table();
bool resize_tt(int mb);
uint16_t get_best_action(const board& chess_board, action_list& legal_actions, const go_params& params);

void prepare_search(bool ponder);
void stop_search();
void ponderhit();
uint16_t get_ponder_action();

// bench: silence per-depth info lines, and read the node count of the last search.
void set_search_output(bool enabled);
uint64_t get_search_nodes();
void uci_send(const std::string& line);