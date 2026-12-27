import chess
import chess.pgn
import hashlib
import random
import multiprocessing as mp
import os
import subprocess
import time

PGN_PATH = r"C:/Users/akhil/Downloads/lichess_5m_2016-11/lichess_5m.pgn"
OUT_PATH = "labels.txt"
CHECKPOINT_PATH = "pgn_checkpoint.txt"
STOCKFISH_PATH = r"C:/Users/akhil/Downloads/stockfish-windows-x86-64-universal/stockfish/stockfish-windows-x86-64-universal.exe"

MAX_GAMES = 1_000_000_000
MOVE_SAMPLE_PROB = 0.12

# Stockfish scales its eval toward 0 as the 50-move counter grows; the net cannot
# see the counter, so those labels would be noise. The engine applies that damping
# itself after inference instead.
MAX_HALFMOVE_CLOCK = 20

EVAL_NODES_SHALLOW = 1_500
EVAL_NODES_DEEP = 15_000

# Max allowed |deep - shallow| disagreement: a flat margin plus a fraction of the
# eval, so the filter is not too strict near 0 and too loose in won positions.
STABILITY_MARGIN_CP = 100
STABILITY_MARGIN_FRAC = 0.1

# A kept position needs |deep| <= MAX_LABEL_CP and |deep - shallow| <= MARGIN + FRAC * |deep|,
# so |shallow| can be at most this. Above it the deep search cannot produce a label: skip it.
MAX_LABEL_CP = 2000
SKIP_DEEP_ABOVE_CP = STABILITY_MARGIN_CP + (1 + STABILITY_MARGIN_FRAC) * MAX_LABEL_CP

# Deduplicate across games only up to this ply: that is where almost all duplicates
# are, and a set over every labelled position grows to 10+ GB at 100M+ labels. Later
# cross-game duplicates are labelled again and removed offline by compress() in
# train.py. Within one game every repeated position is still skipped.
DEDUP_MAX_PLY = 30

# Columns of each row in OUT_PATH, tab-separated. cp and result are from White's point of
# view; result is 1, 0 or -1. game is the Lichess game ID, unique across PGN files, so
# train/validation can be split by game and extra tags can be looked up later. Elo is -1 if
# the PGN has no rating tag.
OUTPUT_COLUMNS = ("fen", "cp", "result", "game", "white_elo", "black_elo")

RESULTS = {"1-0": 1, "1/2-1/2": 0, "0-1": -1}

# The result of a game that ended this way says nothing about the position.
SKIP_TERMINATIONS = {"Abandoned", "Rules infraction", "Unterminated"}

BATCH_SIZE = 4096
NUM_WORKERS = 14
STOCKFISH_THREADS_PER_WORKER = 1


def dedup_key(fen):
    # Placement, side to move, castling, en passant -- clocks ignored. Stored as an
    # 8-byte digest instead of the string to keep the set small at 100M+ positions.
    key = " ".join(fen.split(" ")[:4])
    return int.from_bytes(hashlib.blake2b(key.encode("ascii"), digest_size=8).digest(), "little")


def fen_ply(fen):
    # Plies played since the start position, from the fullmove number and side to move.
    fields = fen.split(" ")
    return 2 * (int(fields[5]) - 1) + (fields[1] == "b")


def parse_elo(text):
    return int(text) if text.isdecimal() else -1


def game_info(headers, game_index):
    """The (result, game, white_elo, black_elo) columns, or None if the game has no usable result."""
    result = RESULTS.get(headers.get("Result"))
    if result is None or headers.get("Termination") in SKIP_TERMINATIONS:
        return None

    # "https://lichess.org/31JqNSNn" -> "31JqNSNn"
    site = headers.get("Site", "")
    if "lichess.org/" in site:
        game_id = site.rsplit("/", 1)[1].strip()
    else:
        # Not a Lichess game: number it within its PGN file.
        game_id = f"{os.path.basename(PGN_PATH)}:{game_index}"

    return result, game_id, parse_elo(headers.get("WhiteElo", "")), parse_elo(headers.get("BlackElo", ""))


MATE_SCORE = 100_000


class EngineDied(Exception):
    pass


class UciEngine:
    """Bare-bones UCI client over pipes. python-chess's engine wrapper (an asyncio event
    loop, full parsing and validation of every info line) cost ~1.7 ms of the ~19.6 ms
    each position took; this reads only the final score and the first PV move."""

    def __init__(self, path, hash_mb):
        self.proc = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._send("uci")
        self._wait_for("uciok")
        self._send(f"setoption name Threads value {STOCKFISH_THREADS_PER_WORKER}")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, line):
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise EngineDied from e

    def _readline(self):
        line = self.proc.stdout.readline()
        if not line:
            raise EngineDied
        return line

    def _wait_for(self, token):
        while self._readline().strip() != token:
            pass

    def analyse(self, fen, nodes):
        """Search fen for `nodes` nodes. Returns (score, best): score in centipawns from
        the side to move's view, a mate as +-(MATE_SCORE - plies) like python-chess's
        score(mate_score=MATE_SCORE); best is the first PV move in UCI form. Either is
        None if the engine gave none (e.g. stalemate)."""
        self._send(f"position fen {fen}")
        self._send(f"go nodes {nodes}")
        score = best = None
        while True:
            line = self._readline()
            if line.startswith("bestmove"):
                return score, best
            if not line.startswith("info") or line.startswith("info string"):
                continue
            # Later lines overwrite earlier ones, as in python-chess's analyse().
            tokens = line.split()
            if "score" in tokens:
                i = tokens.index("score")
                kind, value = tokens[i + 1], int(tokens[i + 2])
                if kind == "cp":
                    score = value
                else:
                    score = MATE_SCORE - value if value > 0 else -MATE_SCORE - value
            if "pv" in tokens:
                i = tokens.index("pv")
                if i + 1 < len(tokens):
                    best = tokens[i + 1]

    def quit(self):
        try:
            self._send("quit")
            self.proc.wait(timeout=5)
        except (EngineDied, subprocess.TimeoutExpired):
            self.proc.kill()


def start_engine():
    # A 16.5k-node search barely fills 16 MB; more just spreads it over cold memory.
    return UciEngine(STOCKFISH_PATH, 16)


def eval_loop(input_queue, output_queue):
    engine = start_engine()
    nonvolatile_positions_evaluated = 0

    try:
        while True:
            batch = input_queue.get()
            if batch is None:
                break

            for fen, info in batch:
                try:
                    shallow_cp, _ = engine.analyse(fen, EVAL_NODES_SHALLOW)
                    if shallow_cp is None or abs(shallow_cp) > SKIP_DEEP_ABOVE_CP:
                        final_cp = best = None
                    else:
                        final_cp, best = engine.analyse(fen, EVAL_NODES_DEEP)
                except EngineDied:
                    # The engine process is gone: every later analyse() would fail too,
                    # silently discarding the rest of the data. Restart it and skip this FEN.
                    print(f"[Worker-{mp.current_process().pid}] Stockfish died on {fen}, restarting.")
                    try:
                        engine.quit()
                    except Exception:
                        pass
                    engine = start_engine()
                    continue

                if final_cp is None or best is None:
                    continue

                # Quiet == the deep search's best move is not a capture. No best move
                # means no legal move (stalemate), which is not a position we want to
                # train on either; that and a skipped deep search were handled above.
                board = chess.Board(fen)
                move = chess.Move.from_uci(best)
                if board.is_capture(move) or move.promotion:
                    continue

                if abs(final_cp - shallow_cp) > STABILITY_MARGIN_CP + STABILITY_MARGIN_FRAC * abs(final_cp):
                    continue

                cp_eval = final_cp if board.turn == chess.WHITE else -final_cp

                if abs(cp_eval) > MAX_LABEL_CP:
                    continue

                output_queue.put((fen, cp_eval, *info))
                nonvolatile_positions_evaluated += 1

                if nonvolatile_positions_evaluated % 2000 == 0:
                    print(f"[Worker-{mp.current_process().pid}] Nonvolatile positions evaluated: {nonvolatile_positions_evaluated}")

    finally:
        try:
            engine.quit()
        except Exception:
            pass


def writer_process(output_queue):
    # Deduplication happens in main(), before positions reach Stockfish.
    # main() sends the one None after every worker has exited, so nothing can follow it.
    positions_written = 0

    with open(OUT_PATH, "a", encoding="utf-8") as out:
        while True:
            item = output_queue.get()
            if item is None:
                break

            assert len(item) == len(OUTPUT_COLUMNS)
            out.write("\t".join(map(str, item)) + "\n")
            positions_written += 1
            if positions_written % 5000 == 0:
                print(f"[Writer] Positions written: {positions_written}")


def load_seen():
    # Only the positions the live run would have kept in the set (ply <= DEDUP_MAX_PLY).
    # Games read again after the checkpoint may get some later positions relabelled;
    # compress() drops those duplicates.
    seen = set()
    try:
        with open(OUT_PATH, "r", encoding="utf-8") as labels:
            for line in labels:
                fen = line.split("\t", 1)[0].strip()
                if not fen:
                    continue
                try:
                    ply = fen_ply(fen)
                except (IndexError, ValueError):
                    ply = 0  # malformed or clockless FEN: keep it in the set
                if ply <= DEDUP_MAX_PLY:
                    seen.add(dedup_key(fen))
    except FileNotFoundError:
        pass
    return seen


def save_checkpoint(pos, games_done):
    # Write a temp file and rename it over the old one, so a crash or power cut leaves
    # either the old checkpoint or the new one, never a half-written file.
    tmp_path = CHECKPOINT_PATH + ".tmp"
    with open(tmp_path, "w") as f:
        f.write(f"{pos}\n{games_done}\n")
        f.flush()
        os.fsync(f.fileno())
    for _ in range(20):
        try:
            os.replace(tmp_path, CHECKPOINT_PATH)
            return
        except PermissionError:
            # Windows refuses the rename while another program has the file open.
            time.sleep(0.05)
    print(f"[Main] Could not replace {CHECKPOINT_PATH} (open in another program?); keeping the old one.")


def check_processes(workers, writer, input_queue, output_queue):
    # Without this, main() would wait forever on queues that nobody empties.
    if not writer.is_alive():
        reason = "The writer died"
    elif all(p.exitcode not in (None, 0) for p in workers):
        reason = "All workers died"
    else:
        return

    # With the writer gone, workers would block on a full output queue.
    if not writer.is_alive():
        for p in workers:
            p.terminate()
    for p in workers:
        p.join()
    if writer.is_alive():
        output_queue.put(None)
        writer.join()
    # Don't wait at exit for queued items that nobody will read.
    input_queue.cancel_join_thread()
    output_queue.cancel_join_thread()
    raise SystemExit(f"[Main] {reason}; stopping. Rerun to resume from the last checkpoint.")


def main():
    mp.set_start_method("spawn", force=True)
    input_queue = mp.Queue(maxsize=100_000)
    output_queue = mp.Queue(maxsize=50_000)

    seen = load_seen()
    print(f"[Main] Loaded {len(seen)} already-labelled positions (ply <= {DEDUP_MAX_PLY}) for deduplication.")

    workers = []
    for _ in range(NUM_WORKERS):
        p = mp.Process(target=eval_loop, args=(input_queue, output_queue))
        p.start()
        workers.append(p)

    writer = mp.Process(target=writer_process, args=(output_queue,))
    writer.start()

    games_done = 0
    fens_sent = 0
    duplicates_skipped = 0
    games_skipped = 0
    start = time.time()
    batch = []
    start_offset = 0

    try:
        with open(CHECKPOINT_PATH, "r") as f:
            start_offset = int(f.readline().strip())
            games_done = int(f.readline().strip())
        print(f"[Main] Resuming from byte {start_offset}, game {games_done}")
    except FileNotFoundError:
        print("[Main] Starting from beginning.")
    except ValueError:
        raise SystemExit(f"[Main] {CHECKPOINT_PATH} is corrupt; fix or delete it before running.")

    with open(PGN_PATH, "r", encoding="utf-8") as pgn:
        pgn.seek(start_offset)
        while games_done < MAX_GAMES:
            game = chess.pgn.read_game(pgn)
            if game is None:
                print("Finished PGN file.")
                break

            games_done += 1
            board = game.board()
            seen_in_game = set()

            info = game_info(game.headers, games_done)
            if info is None:
                games_skipped += 1
            moves = game.mainline_moves() if info is not None else ()

            for ply, move in enumerate(moves, start=1):
                board.push(move)

                if random.random() > MOVE_SAMPLE_PROB:
                    continue

                if board.is_check():
                    continue

                if board.halfmove_clock > MAX_HALFMOVE_CLOCK:
                    continue

                # Quietness is decided in the worker from the deep search's best move,
                # not here. Rejecting every position that merely *has* a legal capture
                # discards ~70% of plies and halves middlegame representation while
                # tripling endgames; "best move is not a capture" keeps the phase
                # distribution within a few percent of the true one.
                fen = board.fen()

                # Deduplicate before evaluation so Stockfish never spends time on a
                # position that would be thrown away (common in the opening).
                # Across games only in the opening (bounded memory); within this game always.
                key = dedup_key(fen)
                if key in seen or key in seen_in_game:
                    duplicates_skipped += 1
                    continue
                if ply <= DEDUP_MAX_PLY:
                    seen.add(key)
                else:
                    seen_in_game.add(key)

                batch.append((fen, info))
                fens_sent += 1

                if len(batch) >= BATCH_SIZE:
                    check_processes(workers, writer, input_queue, output_queue)
                    while input_queue.qsize() > 20_000 / BATCH_SIZE:
                        time.sleep(0.05)
                        check_processes(workers, writer, input_queue, output_queue)

                    input_queue.put(batch)
                    batch = []

            if games_done % 5000 == 0:
                check_processes(workers, writer, input_queue, output_queue)
                save_checkpoint(pgn.tell(), games_done)
                end = time.time()
                print(f"[Main] Games processed: {games_done}, FENs queued: {fens_sent}, Duplicates skipped: {duplicates_skipped}, Games without a usable result: {games_skipped}, Input queue size: {input_queue.qsize()}, Time: {end - start:.2f}s")

        if batch:
            input_queue.put(batch)
        end_offset = pgn.tell()

    print("[Main] Finished parsing PGN. Sending shutdown signals...")
    for _ in range(NUM_WORKERS):
        input_queue.put(None)

    # A worker that exits cleanly took a None, which is queued behind every batch, so the
    # queue was drained. If none did, every worker died and batches were left behind.
    while not any(p.exitcode == 0 for p in workers):
        check_processes(workers, writer, input_queue, output_queue)
        time.sleep(0.05)
    while any(p.is_alive() for p in workers):
        if not writer.is_alive():
            check_processes(workers, writer, input_queue, output_queue)
        time.sleep(0.05)
    output_queue.put(None)
    writer.join()
    if writer.exitcode != 0:
        raise SystemExit("[Main] The writer failed; not saving the final checkpoint.")
    # Only now is every label on disk. A rerun starts at the end of the PGN and does nothing.
    save_checkpoint(end_offset, games_done)
    print(f"Done! All jobs complete. Games processed: {games_done}")


if __name__ == "__main__":
    main()
