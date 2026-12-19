# Parallax

I’m Akhil, a high schooler, and I started building Parallax because I wanted to understand how a chess engine chooses a move. I wrote up the decisions I made along the way, from fitting a move into 16 bits to teaching the engine to evaluate a position. It searches ahead with alpha-beta pruning and evaluates positions with an efficiently updatable neural network (NNUE). You can play against it or use it to analyze a position in a chess GUI.

LLM assisted through partial feedback from Claude, but the code is handwritten.

[Download for Windows x64 (AVX2)](https://github.com/mynameisname3033/Parallax/releases/download/v1.0.2/Parallax-v1.0.2.exe)

Read [Parallax Details](Parallax%20Details.md) for a walkthrough of the engine.

## Play against it

1. **Download** `Parallax-v1.0.2.exe` on a 64-bit Windows PC with an AVX2-capable CPU. The neural network is built into the exe, so no other files are needed.
2. In a UCI-compatible **chess GUI** such as Cute Chess, open the engine settings, add a new engine, choose UCI, and select `Parallax-v1.0.2.exe`.
3. **Start a game** and select the engine as your opponent.

Additionally, I sometimes host an open running bot, [ParallaxEngine](https://lichess.org/@/ParallaxEngine), on Lichess.

## Playing strength

Parallax 1.0.0 vs CCRL 40/15 engines (own testing: 1,328 games at 10+0.1, Ryzen 7 7700X, 1 thread, 512 MB hash; each opening from the [opening book](https://github.com/official-stockfish/books) played twice with colors reversed. Opponent ratings are CCRL 40/15; scores are from Parallax's perspective, draws = ½ point.)

| Opponent | CCRL 40/15 | Games | Wins–draws–losses | Score | Elo difference (approx. 95% interval) |
|---|---:|---:|---:|---:|---:|
| Lozza 11.0 | 3250 | 272 | 51–129–92 | 42.5% | −53 ± 30 |
| KnightX 5.0 | 3206 | 64 | 46–13–5 | 82.0% | +264 ± 111 |
| Pingu 5.0.0 | 3187 | 256 | 89–119–48 | 58.0% | +56 ± 29 |
| Strelka 5.5 | 3140 | 608 | 248–164–196 | 54.3% | +30 ± 23 |
| Admete 1.9.0 | 3103 | 64 | 38–19–7 | 74.2% | +184 ± 74 |
| Amoeba 3.4 | 3042 | 64 | 43–16–5 | 79.7% | +237 ± 78 |

Match lengths varied because testing stopped early when the evidence favored either engine strongly enough. Results against the larger samples suggest roughly 3170-3245, but my games were 10+0.1 rather than CCRL's 40/15, so treat this as a rough estimate.

Since then, Parallax 1.0.1 has been listed on the official CCRL 2m+1 list with a rating of 3223.

## Try a search from the terminal

Open **PowerShell** in the folder where you saved the engine and run `.\Parallax-v1.0.2.exe`. Enter these commands one line at a time:

```text
uci
isready
```

Look for `uciok`, then `readyok`. Then:

```text
position startpos
go movetime 2000
```

Note that 2000 is in milliseconds. After the search, the line beginning with `bestmove` gives the engine's chosen move for White. Enter `quit` to exit.

## Build from source

Open `Chess.sln` in Visual Studio with the Desktop development with C++ workload, the MSVC v145 toolset, and the Windows SDK installed. Select **Release** and **x64**, then build the solution.
