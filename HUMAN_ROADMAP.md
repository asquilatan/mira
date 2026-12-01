# MIRA Human Roadmap

**Last updated:** 2026-12-01  
**The Mission (in plain English):** Build a compact chess AI (**5,000,000 parameters or fewer**) that predicts what **real 2000–3000 Elo humans** play on Lichess (Blitz, Rapid, Classical) *and* how long they think before moving — then match or beat **Allie 2.1** (and compare against **Maia-3** and **MARVIN**) without blowing our **50 Colab Compute Unit (CU)** lifetime budget.

---

## 1. Where We Are Right Now

* **Colab Budget Spent:** **`0.00 CU` of `50.00 CU`** (everything so far ran locally for free on your CPU + GTX 1660 SUPER).
* **Data Vaults (`D:\mira_data\raw\`):**
  * **October 2026 (`test`):** Complete, verified (`30.98 GB`, `59.97M` games), and **sealed** until the very last exam.
  * **August 2026 (`train`):** Actively downloading (`~12.22 GB / 30.15 GB`, ~41% done).
  * **September 2026 (`validation`):** Queued right after August (`29.22 GB`).
* **Benchmark Rules (`TASK-104`):** **100% Frozen** in [benchmark/protocol.md](benchmark/protocol.md) — rating bands, `5,000` games/cell cap, `ply 0+` full-game headline (minus 1-move forced spots), `1/3` equal speed weighting across Blitz/Rapid/Classical, clean clock rules, and Allie 2.1's `95% CI` win/close bar.
* **Fast Data + GPU Stack:** Rust `mira_fast` (`~205x` faster tensor shard prep) and fixed `TorchCompactModel` (`8,522 pos/s` peak on GTX 1660 SUPER) are tested and passing (`29/29` tests).
* **Best Model Trained So Far:** Only our tiny **`343,941`-param (`4x96`) prototype**, which trained on `532,096` local July moves in **4.8 minutes** on your GTX 1660 SUPER ([reports/local-compact-gpu-run.json](reports/local-compact-gpu-run.json)):
  * **Random legal move:** `4.00%` Top-1 (`10.71%` Top-3)
  * **2k-move CPU smoke run:** `22.14%` Top-1 (`18.53%` at `2000–3000` Elo)
  * **532k-move GTX 1660 SUPER run:** **`33.43%` Top-1** (**`56.32%` Top-3**, **`32.93%` at `2000–3000` Elo**) — and still climbing cleanly at Epoch 4! *(Timing MAE is `4.91s` vs `4.62s` for the simple clock-median rule, so think-time still needs more data/tuning.)*

---

## 2. The Whole Journey at a Glance

```mermaid
flowchart TD
    S0["DONE - Oct 2026 Sealed Test Vault + Inventory"] --> S1["DONE - Rules Frozen in benchmark/protocol.md"]
    S1 --> S2["IN PROGRESS - Download Aug Train + Sep Val Archives"]
    S2 --> S3["NEXT CPU - Hold Out Pro Players + Freeze Sep Val Panel"]
    S3 --> P0["FREE LOCAL SANDBOX - 0 CU on GTX 1660 SUPER"]
    P0 --> C1["COLAB 2 CU - L4 Speed Check + Crash Resume Test"]
    C1 --> C2["COLAB 5 CU - Score Maia-3, Allie 2.1, MARVIN on Sep Val"]
    C2 --> C3["COLAB 6 CU - Elo Mix A/B: 100pct 2k+ vs 80/20 Mix"]
    C3 --> C4["COLAB 18 CU - Train Winning Architecture under 5M Params"]
    C4 --> C5["COLAB 4 CU - Reply Lookahead Test vs Intuition Only"]
    C5 --> C6["COLAB 2 CU - Pro Style Vectors + Below-2000 Check"]
    C6 --> C7["COLAB 3 CU - Unseal Oct 2026 ONCE for Final Scorecard"]
    C7 --> R1["RESERVE 10 CU - Emergency Recovery Only"]

    classDef done fill:#dcfce7,stroke:#15803d,color:#052e16
    classDef active fill:#fef3c7,stroke:#b45309,color:#451a03
    classDef free fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef vault fill:#f3e8ff,stroke:#7e22ce,color:#3b0764
    class S0,S1 done
    class S2 active
    class P0 free
    class C7,R1 vault
```

---

## 3. Your Immediate Choices Right Now (`0 CU` Local Paths)

While `2026-08` and `2026-09` finish downloading in the background, we have **four productive free paths** we can run locally right now:

```mermaid
flowchart LR
    NOW["Right Now: Downloads Running, 0 CU Used"] --> PA["Path A: Scale Brain Size Locally"]
    NOW --> PB["Path B: Opening Downsampling Test"]
    NOW --> PC["Path C: Wire Rivals Locally"]
    NOW --> PD["Path D: Streaming Manifest + Timing Polish"]

    PA --> PA1["Test 1M to 3M param model on 532k July moves (~10-15 min on 1660 SUPER)"]
    PB --> PB1["Cap repeated openings like 1. e4 vs uniform sampling to see if accuracy/sec jumps"]
    PC --> PC1["Download + unit-test Maia-3 5M, Allie 2.1, MARVIN adapters on tiny fixtures"]
    PD --> PD1["Streamline Python manifest RAM usage + fix think-time head lagging clock median"]
```

### Quick Comparison of the 4 Free Local Moves

| Path | What You Get Out of It | Rough Local Time | Why Do It Before Colab? |
|---|---|---:|---|
| **A. Scale Brain Size (`1M–3M`)** | See how much `33.4%` Top-1 jumps just by widening/deepening the net below `5M` | ~10–15 min GPU | Finds the best accuracy-per-FLOP size *before* paying L4 rates |
| **B. Opening Downsampling** | Empirical proof whether skipping redundant `1. e4` copies trains stronger middlegames faster | ~5–10 min GPU | Could multiply effective learning per Colab CU |
| **C. Competitor Adapters (`Phase 2`)** | Pin & test **Maia-3 5M**, **Allie 2.1**, **MARVIN** on tiny fixtures | ~30–60 min dev | Avoids burning the `5 CU` baseline budget on adapter/format bugs |
| **D. Streaming & Timing Prep** | Fix in-memory manifest bottlenecks (`manifest.py`) + refine think-time training | ~20–40 min dev | Ready to process full `2026-08` & `2026-09` (`~60M` games each) smoothly |

---

## 4. All Decision Forks Ahead (How the Model Evolves)

Before we declare our final champion and touch the sealed October 2026 vault, MIRA passes through **three real scientific forks** — if an idea loses its A/B test, we **drop it cleanly** instead of bloating the model:

```mermaid
flowchart TD
    F1{"Fork 1: Does 20pct below-2000 data help 2000+ or under-15s play?"}
    F1 -->|"80/20 Mix Wins or Owner Picks Tie Rule"| M1["Keep 80/20 Mix for 18 CU Run"]
    F1 -->|"100pct 2000+ Wins"| M2["Train Strictly on 2000-3000"]

    M1 --> F2{"Fork 2: Does Cheap Reply Lookahead beat Intuition Alone?"}
    M2 --> F2
    F2 -->|"Yes on Val NLL & Top-1"| S1["Ship Selective Reconsideration Trigger"]
    F2 -->|"No / Too Slow"| S2["Ship Fast Single-Pass Intuition Only"]

    S1 --> F3{"Fork 3: Can 32-num Pro Profile beat Neutral & Peer Controls after Ply 20?"}
    S2 --> F3
    F3 -->|"Yes"| P1["Ship Pro Style Roster <= 5M Total"]
    F3 -->|"Inconclusive"| P2["Publish Honest Null Result + Ship Population Model"]
```

### What Already Ran Locally & Got Cut (So We Don't Waste CU)
* **Habit Mixture & History Recency Weighting:** Tested locally at `0 CU` (`reports/local-architecture-screen.md`) — tied or lost NLL, **deferred**.
* **Explicit Local Surprise Score:** Extra surprise term missed selection criteria (`experiments/registry.md`) — **deferred** while keeping direct before/after region insights.
* **CUDA Attention Micro-Tweaks on 1660 SUPER:** `fp16` AMP and naive PyTorch SDPA actually ran *slower* at 64 tokens on Turing (`reports/local-gpu-bottleneck-audit.json`) — **disproven empirically**, while eliminating `IndexBackward0` atomics gave us the real speedup!

---

## 5. Two Small Choices Left for You (Later, Before Colab Training)

No rush on these today — just flagging the only two spec choices still waiting on you before we spend the `24 CU` main training budget (`TASK-501`):

1. **Pilot Tie-Breaker:** In the `6 CU` A/B test (`100% 2000–3000` vs `80% 2000–3000 + 20% <2000`), if both perform statistically identically on `2000–3000` validation, which one keeps running for the remaining `18 CU`?
   * *Option 1:* Continue `80/20` (gives decent `<2000` coverage too for free).
   * *Option 2:* Continue `100% 2000+` (strictest loyalty to the primary Elo goal).
2. **Deployed Size Under `5M`:** We can either pack right up near **`~3–5M` params** (maximum chess strength under the cap, like Maia-3 5M) or pick a sleeker **`~1–2M` params** if it trains faster per CU and clears Allie 2.1's bar. Local GPU tests on Path A will give us real numbers first!

---

## 6. Key Files Map (If You Ever Want to Peek)

* **Rules & Targets:** [AGENTS.md](AGENTS.md) · [benchmark/protocol.md](benchmark/protocol.md)
* **Technical Master Plan:** [ROADMAP.md](ROADMAP.md) · [HANDOFF.md](HANDOFF.md) · [ARCHITECTURE.md](ARCHITECTURE.md)
* **Latest Local Results:** [reports/local-compact-gpu-run.json](reports/local-compact-gpu-run.json) · [reports/local-gpu-bottleneck-audit.json](reports/local-gpu-bottleneck-audit.json) · [reports/data-inventory.md](reports/data-inventory.md)
