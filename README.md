# Learning Automata from Examples: RPNI vs Neural Networks

Research-grade full-stack web application and Google Colab GPU benchmark suite comparing classical grammatical inference (**RPNI**, **Blue-Fringe EDSM**, **Angluin's L\***) against neural sequence models (**Vanilla RNN**, **LSTM**, **Transformer Encoder**) and **K-Means hidden-state DFA extraction**.

## Project Structure

```
automata-rpni-vs-neural/
├── backend/
│   ├── core/
│   │   ├── dfa.py               # Minimal DFA, random & parity generators, Hopcroft minimization, BFS equivalence
│   │   ├── data_gen.py          # Abbadingo dataset generator with 2x & 5x length-generalization splits
│   │   ├── rpni.py              # PTA builder + canonical RPNI state merging + playback trace
│   │   ├── edsm.py              # Blue-Fringe Evidence-Driven State Merging + RPNI comparison
│   │   ├── lstar.py             # Angluin's L* active learning upper bound
│   │   ├── neural_models.py     # PyTorch Vanilla RNN, LSTM, Transformer classifiers
│   │   ├── extraction.py        # Hidden-state K-Means clustering DFA extraction
│   │   └── benchmark_runner.py  # --mode smoke (CPU) and --mode full (20 targets + parity)
│   ├── data/
│   │   └── benchmark_results.json
│   ├── tests/
│   │   └── test_automata.py
│   ├── main.py                  # FastAPI REST endpoints
│   └── requirements.txt
├── frontend/                    # React + Vite + Tailwind CSS + Recharts + SVG Graph Renderer
├── colab/
│   └── train_and_extract.ipynb  # Self-contained Google Colab T4 GPU notebook
└── start.bat                    # One-click Windows launcher
```

## Quick Start (Windows)

Double-click **`start.bat`** to launch both the FastAPI backend (`http://127.0.0.1:8000`) and React frontend (`http://localhost:5173`).

### Manual Commands

**Backend & Benchmarks:**

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/test_automata.py -v
.\.venv\Scripts\python.exe -m backend.core.benchmark_runner --mode smoke
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

**Frontend:**

```powershell
cd frontend
npm run dev
```

## Google Colab Full 20-Target GPU Run

1. Open `colab/train_and_extract.ipynb` in Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
2. Run all cells — it executes the full 20-target (5–50 states) + parity benchmark and downloads `benchmark_results.json`.
3. Open **Module 5: Extraction & Analysis** in the web app and drag-and-drop `benchmark_results.json` into **Upload Colab GPU Results (.json)** to update all dashboard charts immediately.

## 5 Presentation Modules

1. **Module 1: Dataset Studio** — Target DFA generator (5–50 states or counting/parity) and Abbadingo 2×/5× split visualizer.
2. **Module 2: RPNI Lab** — Interactive PTA construction, step-by-step Red/Blue merge playback slider, consistency log, and live binary string tester.
3. **Module 3: EDSM (Blue-Fringe)** — Evidence score log, side-by-side RPNI vs EDSM comparison, and Angluin L\* active oracle upper bound.
4. **Module 4: Neural Benchmarks** — Accuracy scaling curves, 2× & 5× length generalization breakdown, and parity failure comparison across all 5 models.
5. **Module 5: Extraction & Analysis** — RNN hidden-state clustering scatter plot, extracted vs target DFA comparison, exact equivalence verdict + counterexample, and Colab JSON upload / plot export.
