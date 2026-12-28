# Parallax

Parallax is an independently developed, UCI-compatible chess engine written in C++ by me, a US-based high schooler. It combines a bitboard-based board representation and alpha-beta search with a custom efficiently updatable neural network (NNUE) for evaluation. The current public release is a complete, playable engine; a substantial overhaul of its evaluation system is in development and is not part of that release yet.

## Links

- **Source code:** [Parallax on GitHub](https://github.com/mynameisname3033/Parallax)
- **Technical documentation:** [Parallax Details](docs/Parallax%20Details.md), a walkthrough of the existing implementation
- **Latest public release:** [Download Parallax](https://github.com/mynameisname3033/Parallax/releases/latest) (Windows x64, AVX2)
- **Independent rating reference:** [CCRL 2m+1 rating list](https://computerchess.org.uk/ccrl/404/)
- **Live bot:** [ParallaxEngine on Lichess](https://lichess.org/@/ParallaxEngine) (online only some of the time)

## Overview

Given a chess position, Parallax works out which move to play:

```text
Position → Move Generation → Search → Evaluation → Best Move
```

It generates the legal moves, then searches the positions they lead to, several moves deep. At the end of each line it explores, the NNUE network scores the resulting position. The search compares those scores, assuming both sides play their best replies, and returns the strongest move it found.

Parallax has no graphical board of its own. It communicates through the Universal Chess Interface (UCI), a text protocol that lets chess GUIs run an engine for games and analysis.

## Technical highlights

### Board representation and move generation

Positions are stored as bitboards, 64-bit integers with one bit per square, alongside an array for looking up the piece on a given square. Moves are packed into 16 bits, and sliding-piece attacks come from precomputed magic bitboard tables. Each position also carries a Zobrist hash that is updated incrementally with every move and used to recognize positions seen before.

### Search architecture

The search is a negamax implementation of alpha-beta pruning, run with iterative deepening. A transposition table reuses earlier results, and staged move ordering tries the most promising moves first so that more of the tree can be cut off. Null move pruning, futility pruning and late move reductions cut down the work spent on unpromising lines.

### Neural network evaluation

The public release evaluates positions with a custom NNUE network that is embedded in the executable. Because a move changes only a few of the network's inputs, its first-layer output (the accumulator) is updated incrementally instead of being recomputed for each position. The [technical walkthrough](docs/Parallax%20Details.md) covers the network in detail.

### Performance optimization

The network's largest layers are quantized to small integers, so evaluation can process many values per instruction. Accumulator updates and network inference are vectorized with AVX2 SIMD instructions. Faster evaluation lets the engine search more positions in the same amount of time.

## Playing strength and benchmarks

These results represent earlier public versions of Parallax and serve as a baseline for ongoing development. The NNUE overhaul currently in progress is not represented in these benchmarks.

| Result | Version | Source |
|---|---|---|
| 3223 Elo, CCRL 2m+1 | 1.0.1 | Listed by CCRL; historical rating at the time it was recorded |
| Roughly 3170–3245 Elo | 1.0.0 | My own approximate estimate, not a CCRL rating |

### CCRL rating

Parallax 1.0.1 was listed on the CCRL 2m+1 list at 3223. CCRL updates its ratings as testing continues, so the current figure may differ; see the [live list](https://computerchess.org.uk/ccrl/404/).

### My own testing (version 1.0.0)

I ran 1,328 games between Parallax 1.0.0 and six engines that have CCRL 40/15 ratings.

- **Time control:** 10+0.1 (10 seconds per side plus 0.1 seconds per move)
- **Hardware and settings:** Ryzen 7 7700X, 1 thread, 512 MB hash
- **Openings:** taken from the [Stockfish opening books](https://github.com/official-stockfish/books), each played twice with colors reversed

Scores are from Parallax's perspective, with a draw counting as half a point.

| Opponent | CCRL 40/15 | Games | Wins–draws–losses | Score | Elo difference (approx. 95% interval) |
|---|---:|---:|---:|---:|---:|
| Lozza 11.0 | 3250 | 272 | 51–129–92 | 42.5% | −53 ± 30 |
| KnightX 5.0 | 3206 | 64 | 46–13–5 | 82.0% | +264 ± 111 |
| Pingu 5.0.0 | 3187 | 256 | 89–119–48 | 58.0% | +56 ± 29 |
| Strelka 5.5 | 3140 | 608 | 248–164–196 | 54.3% | +30 ± 23 |
| Admete 1.9.0 | 3103 | 64 | 38–19–7 | 74.2% | +184 ± 74 |
| Amoeba 3.4 | 3042 | 64 | 43–16–5 | 79.7% | +237 ± 78 |

Match lengths varied because testing stopped early when the evidence favored either engine strongly enough.

The matches with the larger samples suggest a rating of roughly 3170–3245. Treat this as a rough estimate: it comes from my own testing at 10+0.1, not from CCRL's 2m+1 or 40/15 time controls.

## Current development

Parallax is under active development, with a substantial overhaul of its NNUE evaluation system underway.

This is the next major stage of the project. The existing public implementation provides a baseline, while the ongoing work focuses on further developing the engine's evaluation capabilities.

More technical details and updated performance results will be documented as the new implementation takes shape.

## Playing against Parallax

> **Requirement:** the release runs on 64-bit Windows and needs a CPU that supports AVX2.

1. **Download** the `.exe` from the [latest release](https://github.com/mynameisname3033/Parallax/releases/latest). The neural network is built in, so no other files are needed.
2. **Open a UCI-compatible chess GUI**, such as Cute Chess.
3. **Add Parallax as an engine:** in the GUI's engine settings, add a new engine, choose UCI as the protocol, and select the downloaded file.
4. **Start a game** with Parallax as your opponent, or use it to analyze a position.

## Running it from the terminal

Open PowerShell in the folder containing the engine and run the file you downloaded, replacing `<version>` with its version number:

```text
.\Parallax-<version>.exe
```

Then enter these commands one line at a time:

```text
uci
isready
```

The engine answers `uci` with its details followed by `uciok`, and `isready` with `readyok`. Next, set up the starting position and search it for 2,000 milliseconds:

```text
position startpos
go movetime 2000
```

When the search finishes, the line beginning with `bestmove` contains the engine's chosen move, in this case for White. Enter `quit` to exit.

## Building from source

Requirements:

- A Windows x64 development environment
- Visual Studio with the **Desktop development with C++** workload
- The MSVC **v145** toolset, which the project is configured to use
- A Windows 10 or 11 SDK

To build:

1. Open `Chess.sln` in Visual Studio.
2. Select the **Release** configuration and the **x64** platform.
3. Build the solution. The executable is written to `build\x64\Release\`.

## Documentation, attribution and license

- **Documentation:** [Parallax Details](docs/Parallax%20Details.md) explains how the existing engine works and the decisions behind it.
- **Attribution:** I originally wrote Parallax by hand, with moderate feedback and review from an LLM (Claude). More recently, I have also been using Claude to review certain parts of the code further like NNUE structure and dataset generation process and brainstorm along with me more. 1.1.0 was the first public release to include some of the results; 1.0.2 and earlier predate it.
- **License:** Parallax is available under the [MIT License](LICENSE).
