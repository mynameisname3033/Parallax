import chess
import chess.pgn
import chess.engine
import hashlib
import random
import multiprocessing as mp
import time

PGN_PATH = "dataset.pgn"
OUT_PATH = "labels.txt"
CHECKPOINT_PATH = "pgn_checkpoint.txt"
STOCKFISH_PATH = r"C:/Users/akhil/Downloads/stockfish-windows-x86-64-avx2/stockfish/stockfish-windows-x86-64-avx2.exe"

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

# Deduplicate across games only up to this ply: that is where almost all duplicates
# are, and a set over every labelled position grows to 10+ GB at 100M+ labels. Later
# cross-game duplicates are labelled again and removed offline by compress() in
# train.py. Within one game every repeated position is still skipped.
DEDUP_MAX_PLY = 30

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


def start_engine():
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    # A 16.5k-node search barely fills 16 MB; more just spreads it over cold memory.
    engine.configure({"Threads": STOCKFISH_THREADS_PER_WORKER, "Hash": 16})
    return engine


def eval_loop(input_queue, output_queue):
    engine = start_engine()
    nonvolatile_positions_evaluated = 0

    try:
        while True:
            batch = input_queue.get()
            if batch is None:
                break

            for fen in batch:
                board = chess.Board(fen)

                try:
                    shallow_res = engine.analyse(board, chess.engine.Limit(nodes=EVAL_NODES_SHALLOW))
                    final_res = engine.analyse(board, chess.engine.Limit(nodes=EVAL_NODES_DEEP))
                except chess.engine.EngineTerminatedError:
                    # The engine process is gone: every later analyse() would fail too,
                    # silently discarding the rest of the data. Restart it and skip this FEN.
                    print(f"[Worker-{mp.current_process().pid}] Stockfish died on {fen}, restarting.")
                    try:
                        engine.quit()
                    except Exception:
                        pass
                    engine = start_engine()
                    continue
                except chess.engine.EngineError:
                    continue

                shallow_score_obj = shallow_res.get("score")
                final_score_obj = final_res.get("score")

                if shallow_score_obj is None or final_score_obj is None:
                    continue

                # Quiet == the deep search's best move is not a capture. An empty PV
                # means no legal move (stalemate), which is not a position we want to
                # train on either.
                final_pv = final_res.get("pv")
                if not final_pv:
                    continue

                if board.is_capture(final_pv[0]) or final_pv[0].promotion:
                    continue

                shallow_cp = shallow_score_obj.relative.score(mate_score=100_000)
                final_cp = final_score_obj.relative.score(mate_score=100_000)

                if abs(final_cp - shallow_cp) > STABILITY_MARGIN_CP + STABILITY_MARGIN_FRAC * abs(final_cp):
                    continue

                cp_eval = final_score_obj.white().score(mate_score=100_000)

                if abs(cp_eval) > 2000:
                    continue

                output_queue.put((fen, cp_eval))
                nonvolatile_positions_evaluated += 1

                if nonvolatile_positions_evaluated % 2000 == 0:
                    print(f"[Worker-{mp.current_process().pid}] Nonvolatile positions evaluated: {nonvolatile_positions_evaluated}")

    finally:
        try:
            engine.quit()
        except Exception:
            pass
        output_queue.put(None)


def writer_process(output_queue):
    # Deduplication happens in main(), before positions reach Stockfish.
    finished_workers = 0
    positions_written = 0

    with open(OUT_PATH, "a", encoding="utf-8") as out:
        while True:
            item = output_queue.get()
            if item is None:
                finished_workers += 1
                if finished_workers == NUM_WORKERS:
                    break
                continue

            fen, cp_eval = item
            out.write(f"{fen}\t{cp_eval}\n")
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

            for ply, move in enumerate(game.mainline_moves(), start=1):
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

                batch.append(fen)
                fens_sent += 1

                if len(batch) >= BATCH_SIZE:
                    while input_queue.qsize() > 20_000 / BATCH_SIZE:
                        time.sleep(0.05)

                    input_queue.put(batch)
                    batch = []

            if games_done % 5000 == 0:
                pos = pgn.tell()
                with open(CHECKPOINT_PATH, "w") as f:
                    f.write(f"{pos}\n{games_done}\n")
                end = time.time()
                print(f"[Main] Games processed: {games_done}, FENs queued: {fens_sent}, Duplicates skipped: {duplicates_skipped}, Input queue size: {input_queue.qsize()}, Time: {end - start:.2f}s")

        if batch:
            input_queue.put(batch)

    print("[Main] Finished parsing PGN. Sending shutdown signals...")
    for _ in range(NUM_WORKERS):
        input_queue.put(None)

    for p in workers:
        p.join()
    writer.join()
    print(f"Done! All jobs complete. Games processed: {games_done}")


if __name__ == "__main__":
    main()
