# Learning Automata from Examples: RPNI vs Neural Networks
## Zero se 100% Complete Aasaan Guide (Roman Urdu / Roman English)

> **Ye guide kis ke liye hai?**
> Agar aapko **Theory of Automata** mushkil lagta hai aur abhi tak is project ki **0% bhi samajh nahi aayi**, to tension bilkul na lein! Ye file aapko ek **digital lock aur school exam** ki aasaan misaalon se shuru karke **code, algorithms, web app, diagrams, real results aur viva questions** tak poora project 100% crystal-clear kar degi.

---

## Table of Contents

1. [Chapter 1: Ye Project Hai Kya Aur Kyun Banaya Gaya Hai?](#chapter-1-ye-project-hai-kya-aur-kyun-banaya-gaya-hai)
2. [Chapter 2: Theory of Automata ki Basic ABC (5 Minute Crash Course)](#chapter-2-theory-of-automata-ki-basic-abc-5-minute-crash-course)
3. [Chapter 3: Abbadingo Dataset aur 2x / 5x Length Generalization](#chapter-3-abbadingo-dataset-aur-2x--5x-length-generalization)
4. [Chapter 4: Classical Algorithms — PTA, RPNI, EDSM (Blue-Fringe) aur Angluin L*](#chapter-4-classical-algorithms--pta-rpni-edsm-blue-fringe-aur-angluin-l)
5. [Chapter 5: Neural Sequence Models — Vanilla RNN, LSTM aur Transformer](#chapter-5-neural-sequence-models--vanilla-rnn-lstm-aur-transformer)
6. [Chapter 6: RNN-to-DFA Extraction, Hopcroft Minimization & Exact Equivalence Test](#chapter-6-rnn-to-dfa-extraction-hopcroft-minimization--exact-equivalence-test)
7. [Chapter 7: Tech Stack & Codebase Map (Kaunsi File Kis Liye Hai?)](#chapter-7-tech-stack--codebase-map-kaunsi-file-kis-liye-hai)
8. [Chapter 8: Web App ke 5 Modules — 5 Members ki Presentation & Demo Guide](#chapter-8-web-app-ke-5-modules--5-members-ki-presentation--demo-guide)
9. [Chapter 9: Hamare Real 20-Target Benchmark Results ka Khulasa](#chapter-9-hamare-real-20-target-benchmark-results-ka-khulasa)
10. [Chapter 10: Top 12 Viva Questions & Ready-Made Answers](#chapter-10-top-12-viva-questions--ready-made-answers)

---

## Chapter 1: Ye Project Hai Kya Aur Kyun Banaya Gaya Hai?

### Ek Aasaan Kahani: "Chhupa Hua Digital Lock"

Soch lo aapke samne ek **secret digital lock** hai jis par sirf **2 buttons** hain: **`0`** aur **`1`**.
Aapko lock ka andar wala circuit (qanoon/rule) **nazar nahi aata**. Lekin aapko kuch examples diye jate hain:

| Button Sequence (String) | Lock ka Jawab |
|---|---|
| `""` (kuch nahi dabaya) | ✅ **ACCEPT (`+1`)** — Khul gaya! |
| `"11"` | ✅ **ACCEPT (`+1`)** — Khul gaya! |
| `"101"` | ✅ **ACCEPT (`+1`)** — Khul gaya! |
| `"1"` | ❌ **REJECT (`0`)** — Band raha! |
| `"100"` | ❌ **REJECT (`0`)** — Band raha! |

Ab aapka kaam ye hai: **sirf in examples ko dekh kar andar chhupa hua qanoon (Machine / DFA) pehchanna**! (Is example mein qanoon hai: *"agar `1` even dafa dabaya jaye to lock khulta hai."*)

Is cheez ko Computer Science mein **"Learning Automata from Examples"** ya **"Grammatical Inference"** kehte hain.

### Is Project ka Asal Muqabla (Goal)

Hamare project mein **2 bilkul alag dunyaon** ka muqabla kiya gaya hai, ek hi dataset par:

1. **Purani / Classical Automata Dunya (Rule-based State Merging):**
   - **PTA** (Prefix Tree Acceptor — examples ka tree)
   - **RPNI** (Regular Positive and Negative Inference)
   - **EDSM** (Blue-Fringe Evidence-Driven State Merging)
   - **L\*** (Angluin's Active Learning — Teacher/Oracle ke saath **100% Upper Bound**)
2. **Nayi / Modern AI Dunya (Neural Networks / Deep Learning):**
   - **Vanilla RNN** (Recurrent Neural Network)
   - **LSTM** (Long Short-Term Memory)
   - **Transformer Encoder** (Self-Attention model — ChatGPT jaisi family ka chota version)
3. **Pul (Bridge) — AI ke Dimagh se Wapas DFA Nikalna:**
   - **RNN-to-DFA Extraction (K-Means Clustering):** Trained RNN ke andar jo hidden numbers (`h_t`) ghoom rahe hote hain, unhein cluster karke wapas ek saaf-suthra **DFA diagram** nikalna, aur check karna ke kya wo asal chhupay hue DFA ke **exact barabar** hai ya nahi!

### Poora Project Ek Nazar Mein (End-to-End Flowchart)

```mermaid
flowchart TD
    A["1. Target DFA Banayein (5 to 50 States ya Parity/Mod)"] --> B["2. Abbadingo Dataset Generator (4 Disjoint Splits)"]
    B --> B1["Train Set (len <= L)"]
    B --> B2["Standard Test (unseen, len <= L)"]
    B --> B3["2x Length Test (len ~ 2L)"]
    B --> B4["5x Length Test (len ~ 5L)"]

    B1 --> C["Classical Automata Branch"]
    B1 --> D["Neural Networks Branch (PyTorch)"]

    C --> C1["PTA Tree Builder"]
    C1 --> C2["RPNI Algorithm"]
    C1 --> C3["Blue-Fringe EDSM"]
    A -. "Active Teacher/Oracle" .-> C4["Angluin L* (100% Upper Bound)"]

    D --> D1["Vanilla RNN"]
    D --> D2["LSTM"]
    D --> D3["Transformer Encoder"]

    D1 --> E["K-Means Hidden-State Clustering"]
    E --> F["Extracted DFA (Hopcroft Minimized)"]

    C2 --> G["Exact Equivalence Test (Product Automaton BFS)"]
    C3 --> G
    F --> G
    C4 --> G

    B2 --> H["Evaluation Dashboard & 5-Module Web App"]
    B3 --> H
    B4 --> H
    G --> H
```

---

## Chapter 2: Theory of Automata ki Basic ABC (5 Minute Crash Course)

Ye 7 terms samajh lein — poora subject 10x aasaan ho jayega:

| Term | Aasaan Roman Urdu Matlab | Is Project Mein Misaal |
|---|---|---|
| **Alphabet ($\Sigma$)** | Wo allowed buttons/characters jo machine parh sakti hai | Sirf `{"0", "1"}` (binary) |
| **String** | Buttons ki ek line/sequence | `"0101"`, `"11100"` |
| **Empty String (`ε` / Epsilon)** | Bilkul koi button nahi dabaya (length = 0) | `""` (frontend par `ε` dikhta hai) |
| **State (`q0, q1, ...`)** | Machine ki current "yaad" (memory ya mode) | `q0` = "abhi tak even `1`s aaye", `q1` = "abhi tak odd `1`s aaye" |
| **Start State (`→`)** | Shuru karne ki jagah (jab string start hoti hai) | `q0` (green incoming arrow) |
| **Accept State (Double Circle)** | Agar string khatam hone par yahan ruke to **ACCEPT (PASS / `+1`)** | `q0` double ring mein |
| **Reject State (Single Circle)** | Agar string khatam hone par yahan ruke to **REJECT (FAIL / `0`)** | `q1` single ring mein |
| **Deterministic Transition** | Har state se `0` ka **sirf 1** pakka teer aur `1` ka **sirf 1** pakka teer | `q0` par `1` aaye → `q1`, `0` aaye → `q0` |

> **DFA ka Full Form:** **D**eterministic **F**inite **A**utomaton.
> Matlab: **"Limited (Finite) states wali aisi machine jis ka har agla qadam 100% pakka (Deterministic) hota hai — koi confusion nahi!"**

### Example Diagram: Parity-2 DFA ("Even Number of `1`s")

```mermaid
stateDiagram-v2
    [*] --> q0
    q0 --> q0 : 0
    q0 --> q1 : 1
    q1 --> q1 : 0
    q1 --> q0 : 1
    q0 : q0 (ACCEPT - Even 1s)
    q1 : q1 (REJECT - Odd 1s)
```

### Haath se Trace Karein (Step-by-Step)

**String 1: `"101"`** (`1` do dafa hai = Even → **ACCEPT** hona chahiye)
1. Start: **`q0`**
2. Read **`1`**: `q0 --1--> q1`
3. Read **`0`**: `q1 --0--> q1`
4. Read **`1`**: `q1 --1--> q0`
5. String khatam! Final state = **`q0`** (Double Circle) → ✅ **ACCEPT!**

**String 2: `"100"`** (`1` sirf ek dafa hai = Odd → **REJECT** hona chahiye)
1. Start: **`q0`**
2. Read **`1`**: `q0 --1--> q1`
3. Read **`0`**: `q1 --0--> q1`
4. Read **`0`**: `q1 --0--> q1`
5. String khatam! Final state = **`q1`** (Single Circle) → ❌ **REJECT!**

### Hamare Project ke 4 Special Counting / Parity DFAs

| Name | States | Qanoon (Language) |
|---|---|---|
| `parity-2` | 2 states | `1` ki ginti **even** ho (`count('1') % 2 == 0`) |
| `mod-3` | 3 states | `1` ki ginti **3 par poora divide** ho (`count('1') % 3 == 0`) |
| `mod-5` | 5 states | `1` ki ginti **5 par poora divide** ho (`count('1') % 5 == 0`) |
| `even-0-odd-1` | 4 states | `0` ki ginti **even** HO **aur** `1` ki ginti **odd** HO |

---

## Chapter 3: Abbadingo Dataset aur 2x / 5x Length Generalization

### Abbadingo Competition Style Kya Hai?

1997 mein **Abbadingo One** ek mashhoor challenge tha jismein random secret DFAs bana kar un se labelled strings (`+` / `-`) generate ki jati thi taake dekha ja sake ke kaunsa algorithm **kam examples se asal DFA** pakar pata hai.

Hamara project (`backend/core/data_gen.py`) bhi bilkul wahi karta hai:
- **20 Random Minimal Target DFAs** (size: `5, 6, 8, 10, 12, ..., 47, 50` states).
- Har DFA ko **balanced** banaya jata hai (`~25%–75%` positive rate short **aur** long strings par) taake koi model sirf *"hamesha NO bolo"* keh kar fake 95% accuracy na le sake!
- **Training sizes** barhaye jate hain: `50 → 100 → 250 → 500 → 1000` strings.

### 4 Disjoint Splits (Ek bhi string duplicate nahi hoti!)

```mermaid
flowchart LR
    DFA["Secret Target DFA"] --> T["Train Split (len 0..L)"]
    DFA --> S["Standard Test (unseen, len 0..L)"]
    DFA --> X2["2x Length Test (len ~ 2L to 2L+2)"]
    DFA --> X5["5x Length Test (len ~ 5L to 5L+2)"]
```

### School Exam Analogy: Ratta vs Asal Samajh

Soch lo ek bachay ko **1-digit addition** (`2 + 3 = 5`, `4 + 1 = 5`) sikhai gayi (**Train, length ≤ L**):
- **Standard Test (unseen len ≤ L):** Usko naye 1-digit sawal diye (`3 + 4 = ?`). Ratta lagane wala bhi paas ho sakta hai!
- **2× Length Test (len ≈ 2L):** Usko **2-digit sawal** diye (`23 + 41 = ?`).
- **5× Length Test (len ≈ 5L):** Usko **5-digit sawal** diye (`45123 + 12345 = ?`).

> **Asal Test Yehi Hai!**
> - Agar model ne **sirf pattern ka ratta** lagaya hai → `Standard` par shayad 90–100% laayega, magar **`5× Length` par gir kar ~50% (sikka uchhalne / tukka)** par aa jayega!
> - Agar model ne **asal DFA qanoon (state machine)** seekh liya hai → chahe string 1000 buttons lambi kyun na ho, **`5× Length` par bhi 100%** laayega!

### Ek Important Detail (Root Prefix Preservation + Auto Expansion)
- Chote DFAs (jaise `Parity-2`) par agar `max_train_len = 8` ho to total unique strings kam par jati hain. Hamara `data_gen.py` automatically `max_train_len` barha deta hai taake `train=1000` aur `test=400` kabhi khaali na hon.
- Short strings (`""`, `"0"`, `"1"`, `"00"`, `"01"`, `"10"`, `"11"`) hamesha shuru mein rakhe jate hain taake `N = 50` slice mein bhi tree ki jar (root neighborhood) poori cover ho.

---

## Chapter 4: Classical Algorithms — PTA, RPNI, EDSM (Blue-Fringe) aur Angluin L*

### Step 4.1: PTA (Prefix Tree Acceptor) Kya Hai?

Sab se pehle hum apni saari training strings (`S+` accept aur `S-` reject) ko ek **Tree (darakht)** mein daal dete hain.
- Har common prefix (shuruati hissa) share hota hai.
- Har string ke aakhir wale node par uska label lagta hai:
  - **`+1` (Green double ring):** Accept string khatam hui
  - **`-` (Red dashed ring):** Reject string khatam hui
  - **`UNLABELLED` (White/normal):** Sirf rasta (prefix) hai; humein abhi nahi pata accept hai ya reject!

```mermaid
flowchart TD
    q0["q0 (start, +)"] -->|0| q1["q1 (unlabelled)"]
    q0 -->|1| q2["q2 (-)"]
    q1 -->|1| q3["q3 (-)"]
    q2 -->|0| q4["q4 (-)"]
    q2 -->|1| q5["q5 (+)"]
```

**Masla:** PTA `train_size` par 100% sahi chalta hai, magar wo sirf **ratta tree** hai (hundreds/thousands states). Humein isay **fold/merge karke** chota asal DFA banana hai!

---

### Step 4.2: RPNI (Regular Positive and Negative Inference)

RPNI **states ko aapas mein jorna (merge karna)** shuru karta hai **3 rangon** ke rule se:

- **🔴 RED States:** Pakkay (confirmed) DFA states — ye final machine ka hissa ban chuke hain. Start mein sirf `q0` RED hota hai.
- **🔵 BLUE States:** RED states ke direct bacchay (frontier) — abhi check hone ke liye line mein lage hain.
- **⚪ WHITE States:** Baqi neechay wala unvisited tree.

#### RPNI ka Loop (Har qadam aasaan lafzon mein):

```mermaid
flowchart TD
    Start["PTA banayein: RED = {q0}, BLUE = q0 ke children"] --> Check{"Kya koi BLUE state baqi hai?"}
    Check -- "Nahi" --> Done["Self-loop completion + Hopcroft Minimize = FINAL DFA"]
    Check -- "Haan" --> Pick["Sab se chhota BLUE state 'b' uthayein (BFS order)"]
    Pick --> Try["Har RED state 'r' ke saath try_merge(r, b) karein"]
    Try --> Fold["Determinization Folding (agar dono ke '0' ya '1' child hon to unhein bhi merge karo)"]
    Fold --> Ok{"Koi Conflict (+ aur - takrayein) ya 2 RED takrayein?"}
    Ok -- "Nahi (Consistent!)" --> Commit["Merge ACCEPT! Naya graph update, RED/BLUE refresh"]
    Ok -- "Haan (Conflict!)" --> Reject["Merge REJECT! Agla RED 'r' try karo"]
    Reject --> MoreRed{"Koi aur RED baqi hai?"}
    MoreRed -- "Haan" --> Try
    MoreRed -- "Nahi" --> Promote["BLUE 'b' ko PROMOTE kar ke RED bana do"]
    Commit --> Check
    Promote --> Check
```

> **Determinization Folding kya hai?**
> Agar aap `q0` aur `q2` ko merge kar rahe ho, aur dono ke paas **`0`** wala arrow hai (`q0--0-->q1` aur `q2--0-->q4`), to DFA mein ek state se do **`0`** arrows nahi nikal sakte! Is liye system majbooran `q1` aur `q4` ko bhi aapas mein merge karta hai. Is chain reaction ko **folding** kehte hain. Agar is chain mein kahin bhi **`+` aur `-`** takra jayein, to poora merge cancel (**REJECT**) ho jata hai!

---

### Step 4.3: EDSM (Blue-Fringe Evidence-Driven State Merging)

#### RPNI kahan kamzor parta hai?
RPNI **"ankhein band karke" (blindly)** sab se pehla consistent merge utha leta hai (canonical BFS order mein). Baray DFAs (25–50 states) par shuru ki **1 ghalat merge** aage ja kar poora DFA bigaar deti hai aur extra states ban jati hain!

#### EDSM kya smarter kaam karta hai?
EDSM (Blue-Fringe strategy) **jaldi nahi karta**:
1. Saare possible **`(RED, BLUE)` pairs** ko test karta hai!
2. Agar koi `BLUE` state kisi bhi `RED` ke saath merge nahi ho sakta → usko foran **RED promote** kar deta hai!
3. Warna har valid merge ka **Evidence Score** ginta hai:
   - *Evidence Score = folding ke dauran kitne `+` aur `+` ya `-` aur `-` labelled states aapas mein match hue!*
   - Jitna zyada match = **utna mazboot saboot** ke ye dono states waqai ek hi hain!
4. Sab se zyada Evidence Score wala merge hi select karta hai!

> **Misaal:** Doctor ek symptom dekh kar dawai de (**RPNI**) vs 5 tests kar ke sab se zyada proof wali dawai de (**EDSM**). Isi liye hamare 20-target benchmark par **EDSM (`75%` exact, `99.92%` acc)** ne **RPNI (`65%` exact, `99.01%` acc)** ko clearly hara diya!

---

### Step 4.4: Angluin's L* (Active Learning — Upper Bound Reference)

RPNI aur EDSM **Passive Learners** hain (unhein jo fixed dataset mil gaya, bas usi se seekhna hai).
**L\*** ek **Active Learner** hai — iske paas ek **Teacher (Oracle)** hota hai jis se wo 2 sawaal pooch sakta hai:
1. **Membership Query (MQ):** *"Teacher, kya string `"1011"` Accept hai ya Reject?"*
2. **Equivalence Query (EQ):** *"Teacher, maine ye DFA banaya hai (`Observation Table` se). Kya ye bilkul aapke secret DFA jaisa hai? Agar nahi to ek ghalat string (**Counterexample**) do!"*

Counterexample milte hi L\* usay apni table mein add karta hai aur dobara poochta hai — is liye **L\* hamesha 100% Exact Target DFA recover karta hai!** Ye hamare project mein **Ceiling / Upper Bound** dikhata hai.

---

## Chapter 5: Neural Sequence Models — Vanilla RNN, LSTM aur Transformer

Neural Networks ko string `""` ya `"0101"` samajh nahi aati — unhein **numbers** chahiyein:
- Token IDs: `PAD = 0`, `'0' = 1`, `'1' = 2`, `BOS = 3` (Start token, taake empty string `""` ki bhi length 1 ho!)
- Embedding layer har token ko ek vector (numbers ki list) mein badal deti hai.
- Aakhir mein ek linear readout layer probability `p` nikalta hai (`p >= 0.5` → **ACCEPT**, `p < 0.5` → **REJECT**).

### Teeno Architectures ka Visual Muqabla

```mermaid
flowchart LR
    subgraph RNN["Vanilla RNN (Step-by-Step Memory)"]
        direction LR
        R0["BOS"] --> R1["'0' (h1)"] --> R2["'1' (h2)"] --> R3["'0' (h3)"] --> RP["Readout -> p"]
    end

    subgraph LSTM["LSTM (Gates + Long-Term Cell Diary)"]
        direction LR
        L0["BOS"] --> L1["'0' (h1, c1)"] --> L2["'1' (h2, c2)"] --> L3["'0' (h3, c3)"] --> LP["Readout -> p"]
    end

    subgraph TRF["Transformer (Parallel Self-Attention)"]
        direction TB
        TIn["[BOS, '0', '1', '0'] + Positional Encoding Waves"] --> TAtt["2x Pre-LN Self-Attention Layers (sab ek saath dekhta hai)"]
        TAtt --> TPool["BOS + Mean Pooling -> p"]
    end
```

| Model | Kaise Kaam Karta Hai? | Mazbooti | Kamzori (Automata Par) |
|---|---|---|---|
| **Vanilla RNN** | Har character par `h_t = tanh(W x_t + U h_{t-1})` update karta hai — **bilkul DFA jaisi step-by-step memory!** | Chhote DFAs (`5–12` states) aur un se extraction mein best | Lambi strings par **vanishing gradient / continuous drift**; `Parity-2` mein saddle point par atak jata hai (`47.25%`) |
| **LSTM** | RNN jaisa, magar andar 3 gates (**Forget, Input, Output**) aur ek alag **Cell State diary** hoti hai | Counting (`Mod-5` std `98.5%`) aur medium memory mein RNN se stable | Continuous floating-point values hain, discrete states nahi — `5×` par drift aati hai (`80.0%`) |
| **Transformer** | **Loop nahi hota!** Poori string ek saath **Self-Attention** se dekhta hai aur **Positional Encoding sine/cosine waves** se position pehchanta hai | Fixed length par `Mod-5` mein **`100%`** ratta/fit kar leta hai! | **`5×` unseen positions** ki waves kabhi train mein dekhi hi nahi hotin → `Mod-5` mein **`100% → 50.5%`** (seedha tukka!) |

> **Humne Code Audit mein Transformer ka kaunsa bada bug fix kiya?**
> Pehle `nn.Embedding * sqrt(d_model)` ki scale `6–8x` zyada thi aur `[-1, 1]` Positional Encoding dab jati thi (`~60%` flatline). Humne embedding init `std = d_model^-0.5`, Pre-LN (`norm_first=True`), base `256.0` waves, aur `BOS + Mean Pooling` laga kar `Mod-5` standard accuracy `100%` aur `Mod-3` standard `85%` tak pahuncha di!

---

## Chapter 6: RNN-to-DFA Extraction, Hopcroft Minimization & Exact Equivalence Test

### 6.1 RNN Hidden-State Clustering (Black-Box AI ke Dimagh se DFA Nikalna)

RNN ke andar continuous vectors `h_t` (e.g., 48 numbers) hote hain. Hum is black-box ko **saaf DFA diagram** mein 5 steps mein badalte hain (`backend/core/extraction.py`):

```mermaid
flowchart LR
    A["1. Strings + Length-4 Probes RNN se guzarein"] --> B["2. Saare hidden vectors h_t aur probs p_t jama karein"]
    B --> C["3. Partition Karein: ACCEPT (p >= 0.5) vs REJECT (p < 0.5)"]
    C --> D["4. Har partition mein alag K-Means Clusters = DFA States"]
    D --> E["5. Transitions (majority vote + RNN centroid fallback) + Hopcroft Minimization"]
```

- **Decision-Boundary Partitioning kyun zaroori hai?**
  Agar ACCEPT aur REJECT points ko ek saath cluster karein, to kabhi-kabhi saare points 1 hi cluster mein gir kar **1-state constant DFA** bana dete hain ya `h("")` galat cluster mein chala jata hai! Alag-alag clustering karne se `k_pos + k_neg = k` states hamesha saaf label ke saath bante hain (`0` 1-state collapses!).
- **2D PCA Scatter Plot (Module 5):** 48-dimensional hidden vectors ko insani aankh ke liye **2D graph** par project kar ke rang-birange cluster bubbles dikhata hai.
- **Silhouette Score & RNN Fidelity Sweep:**
  - **Silhouette Score (`0` to `1`):** Clusters aapas mein kitne saaf aur alag-alag hain.
  - **RNN Fidelity:** Extracted DFA kitni dafa **RNN ke apne faisle** se agree karta hai!

### 6.2 Hopcroft Minimization

Agar DFA mein 2 states ek jaisa hi kaam kar rahi hon (har future string par same Accept/Reject deti hon), to **Hopcroft algorithm** unhein merge kar ke sab se **chota minimal DFA** bana deta hai (`backend/core/dfa.py`).

### 6.3 Exact Equivalence Test & Shortest Counterexample (Product Automaton BFS)

Sirf 400 test strings par check karna **100% proof nahi hota** (kya pata 401st string ghalat ho!). Is liye hum **Product Automaton BFS** lagate hain:
- Dono DFAs ko ek saath start state `(q0_target, q0_learned)` par chalate hain.
- BFS mein har step par `'0'` aur `'1'` dono push karte hain jab tak saare reachable pairs check na ho jayein.
- **Agar koi bhi pair `(q1, q2)` mile jahan ek ACCEPT ho aur doosra REJECT:**
  - Foran `is_equivalent = False` return hota hai + wo rasta jo sab se pehle mila = **Shortest Counterexample** (e.g., `"01101"`).
- **Agar queue khatam ho jaye aur koi farq na mile:**
  - **100% Mathematical Guarantee** ke **infinite strings** ke liye dono machines bilkul ek hi language accept karti hain (`is_equivalent = True`)!

---

## Chapter 7: Tech Stack & Codebase Map (Kaunsi File Kis Liye Hai?)

### Full-Stack Architecture Diagram

```mermaid
sequenceDiagram
    participant U as User (Browser)
    participant F as React + Vite Frontend (:5173)
    participant B as FastAPI Backend (:8000)
    participant C as Python Core Engine + PyTorch
    participant J as benchmark_results.json (Colab / Local)

    U->>F: Module 1: Generate DFA & Split click
    F->>B: POST /api/generate-dataset
    B->>C: dfa.py + data_gen.py
    C-->>B: Target DFA JSON + Split Stats
    B-->>F: Interactive SVG Graph + Histogram

    U->>F: Module 2/3: Run RPNI / EDSM
    F->>B: POST /api/run-rpni or /api/run-edsm
    B->>C: rpni.py + edsm.py + lstar.py
    C-->>B: Learned DFA + Red/Blue Trace + Exact Equivalence
    B-->>F: Playback Slider + Evidence Log

    U->>F: Module 4/5: View Benchmarks / Upload Colab JSON
    F->>B: GET /api/benchmarks (or POST /api/upload-benchmarks)
    B->>J: Read / Validate / Save JSON
    J-->>B: 20-Target + Parity Data
    B-->>F: Recharts Scaling Curves + Extraction Plots
```

### Technology Table (Kya Cheez Kis Liye Use Ho Rahi Hai?)

| Technology | Asaan Kaam |
|---|---|
| **Python 3.11** | Backend algorithms aur AI training ki language |
| **FastAPI + Uvicorn** | Python engine ko fast REST API (`/api/...`) bana kar frontend se connect karta hai |
| **PyTorch** | Vanilla RNN, LSTM, aur Transformer neural networks train karne ke liye |
| **Scikit-Learn** | K-Means clustering, Silhouette score, aur 2D PCA projection ke liye |
| **NumPy** | Fast vectorized array/matrix calculations ke liye |
| **Pytest** | Automated unit tests chalane ke liye (verify karta hai koi bug nahi) |
| **React 18 + TypeScript + Vite** | Fast, interactive 5-module web dashboard UI |
| **Tailwind CSS** | Dark/Light theme, modern cards, responsive styling |
| **Recharts** | Line charts, bar charts, aur PCA scatter plots draw karne ke liye |
| **Custom SVG Renderer (`DfaGraph.tsx`)** | Interactive zoom/pan DFA aur PTA diagrams draw karne + PNG/SVG export ke liye |
| **Google Colab (T4 GPU)** | Free cloud GPU par heavy 20-target 40-epoch benchmark chalane ke liye |

### File-by-File Map

| File | Is File Mein Kya Hai? |
|---|---|
| `backend/core/dfa.py` | `DFA` class, `validate()`, random balanced DFA generator (5–50 states), parity/mod generators, Hopcroft minimization, exact BFS equivalence test |
| `backend/core/data_gen.py` | Abbadingo-style unique binary dataset generator (`train`, `test_standard`, `test_2x`, `test_5x`) + length histogram |
| `backend/core/rpni.py` | `PTA` class (prefix tree), `try_merge` with determinization folding & fast-fail, canonical `run_rpni()` + playback trace |
| `backend/core/edsm.py` | Blue-Fringe `run_edsm()` (evidence scoring) + `compare_rpni_edsm()` |
| `backend/core/lstar.py` | Angluin's `run_lstar()` active learning upper bound (observation table + oracle) |
| `backend/core/neural_models.py` | PyTorch `VanillaRNNClassifier`, `LSTMClassifier`, `TransformerClassifier`, vectorized tensor batching, cosine LR scheduler |
| `backend/core/extraction.py` | Partitioned K-Means RNN-to-DFA extractor, silhouette+fidelity sweep, 2D PCA coords |
| `backend/core/benchmark_runner.py` | `--mode smoke` (fast check) aur `--mode full` (20 targets + 3 parity) runner jo `benchmark_results.json` banata hai |
| `backend/data/benchmark_results.json` | Asal (no fake/mock!) verified 20-target + 3-parity results jo Module 4 & 5 mein show hote hain |
| `backend/main.py` | FastAPI server (`/api/health`, `/api/generate-dataset`, `/api/run-rpni`, `/api/run-edsm`, `/api/run-live-extraction`, `/api/benchmarks`, `/api/upload-benchmarks`, `/api/test-string`) |
| `backend/tests/test_automata.py` | 7 automated pytest unit tests covering every module & endpoint |
| `colab/train_and_extract.ipynb` | Self-contained Google Colab GPU notebook (zero external imports) jo full run karke JSON download karta hai |
| `frontend/src/App.tsx` | Persistent sidebar with exact 5 modules, Dark/Light toggle, auto-reconnecting API status |
| `frontend/src/components/DfaGraph.tsx` | Interactive zoom/pan SVG graph with unique marker IDs, layout toggle, RED/BLUE/S− visuals, PNG/SVG export |
| `frontend/src/components/LiveStringTester.tsx` | Shared live binary string trace tester (`ε`, presets, 1-click `Test CE`) across Target/RPNI/EDSM/Extracted DFAs |
| `frontend/src/utils/exportPlot.ts` | High-DPI PNG & SVG exporter (exports actual chart/diagram SVG, never toolbar icons) |
| `start.bat` | One-click Windows launcher jo backend (`:8000`) aur frontend (`:5173`) dono start karke browser open karta hai |

---

## Chapter 8: Web App ke 5 Modules — 5 Members ki Presentation & Demo Guide

### Module 1: Dataset Studio (Member 1)
- **Kya dikhata hai:** Target DFA graph, positive/negative sample strings (`S+`, `S-`), aur 4 splits ka length distribution chart.
- **Live Demo Steps:** `Random Minimal DFA` (8 states, 150 train) dikhayein → phir dropdown se `Parity-2` ya `Mod-3` select karke **Generate Target & Split** dabayein → explain karein `2x` aur `5x` bars kaise training length se bohat lambi hain.
- **2-Line Viva Script:** *"Mera module random minimal balanced DFAs (5–50 states) aur Abbadingo-style 4 disjoint splits banata hai. `2×` aur `5×` test splits is liye hain taake check ho sake ke models ne asal rule seekha hai ya sirf ratta lagaya hai."*

### Module 2: RPNI Lab (Member 2)
- **Kya dikhata hai:** PTA se step-by-step Red/Blue state merging animation slider, consistency log, aur Live Binary String Tester.
- **Live Demo Steps:** **Run RPNI on Active Dataset** click karein → **Play** ya slider se `merge_accepted` (green), `merge_rejected` (red conflict), aur `promote` (sky blue) dikhayein → **Final DFA** dabaa kar Live Tester mein `0101` ya `Test CE` trace karein.
- **2-Line Viva Script:** *"RPNI pehle examples ka Prefix Tree (PTA) banata hai, phir RED aur BLUE states ko canonical order mein merge karta hai. Jahan `+` aur `-` example takraye wahan conflict reject ho jata hai aur agar koi merge valid na ho to BLUE state RED promote ho jata hai."*

### Module 3: EDSM Blue-Fringe (Member 3)
- **Kya dikhata hai:** RPNI vs Blue-Fringe EDSM vs Angluin L\* comparison cards, accuracy bar chart, clickable Evidence Score Log, aur graph tabs (`EDSM`, `RPNI`, `Target`, `EDSM Merge Step`).
- **Live Demo Steps:** `Include Angluin L* Upper Bound` checked rakhein → **Run EDSM vs RPNI** click karein → kisi bhi Evidence Score Log step par click karke us waqt ka Blue-Fringe snapshot aur top candidate pairs dikhayein → L\* ka exact membership query count batayein.
- **2-Line Viva Script:** *"Basic RPNI pehla valid merge blindly choose karta hai jo baray DFAs par mistake kar deta hai. EDSM Blue-Fringe saare RED-BLUE pairs ka evidence score (matched labelled pairs) gin kar sab se mazboot merge select karta hai, aur L\* humein active-learning 100% upper bound dikhata hai."*

### Module 4: Neural Benchmarks (Member 4)
- **Kya dikhata hai:** Real 20-target scaling curve (`50 → 1000` train size) 5 models + L\* ke liye, `2x / 5x Length Generalization` bar chart, aur `Parity / Counting` table. Har chart ke upar PNG/SVG download buttons hain.
- **Live Demo Steps:** Scaling curve ke tabs switch karein (`Standard Test` → `2× Length` → `5× Length`) → neechay Parity table mein **`Mod-5` par Transformer (`100%` std → `50.5%` 5×)** highlight karein!
- **2-Line Viva Script:** *"Humne exact same splits par PyTorch se Vanilla RNN, LSTM, aur Pre-LN Transformer train kiya. Transformer short strings par Mod-5 mein 100% memorize kar leta hai, magar 5× length par unseen positional waves ki wajah se 50.5% (random guess) par gir jata hai."*

### Module 5: Extraction & Analysis (Member 5)
- **Kya dikhata hai:** Target vs Extracted DFA side-by-side graphs, Exact Equivalence Verdict + Shortest Counterexample, 2D PCA Hidden-State Cluster Scatter Plot, Silhouette & RNN Fidelity Sweep, Per-Target 20-row table, aur **Upload Colab GPU Results (.json)** dropzone.
- **Live Demo Steps:** Equivalence banner dikhayein → PCA cluster bubbles aur Silhouette/Fidelity curve explain karein → **Test CE** button click karke counterexample trace karein → (optional) **Run Live RNN Extraction** button chala kar live extraction dikhayein.
- **2-Line Viva Script:** *"Hum trained RNN ke hidden states ko decision boundary (`p >= 0.5`) par partition karke K-Means clusters banate hain, transitions nikalte hain, Hopcroft minimize karte hain, aur Product Automaton BFS se infinite strings par exact equivalence test karte hain."*

---

## Chapter 9: Hamare Real 20-Target Benchmark Results ka Khulasa

*(Ye saare numbers hamare real verified run `backend/data/benchmark_results.json` se liye gaye hain — 20 random minimal DFAs from `5` to `50` states + 3 parity/counting DFAs, `train_sizes = [50, 100, 250, 500, 1000]`, zero fake/mock numbers.)*

### 9.1 Scaling Curve: Standard Test Accuracy (%)

| Train Size | RPNI | EDSM | RNN | LSTM | Transformer | Extracted DFA | Ext Fidelity | L\* (Oracle) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **50** | 56.03% | 54.89% | 59.14% | 58.76% | 54.34% | 58.51% | 78.55% | 100.0% |
| **100** | 57.94% | 59.65% | 61.25% | 60.51% | 55.41% | 61.94% | 81.24% | 100.0% |
| **250** | 66.07% | 68.74% | 64.74% | 62.64% | 56.99% | 65.06% | 82.77% | 100.0% |
| **500** | 78.20% | 86.21% | 67.54% | 66.09% | 59.79% | 64.98% | 78.09% | 100.0% |
| **1000** | **99.01%** | **99.92%** | 72.36% | 68.29% | 60.18% | 66.15% | 77.21% | 100.0% |

### 9.2 Length Generalization & Exact Recovery @ `N = 1000` (20 Targets Avg)

| Model | Standard | 2× Length | 5× Length | Exact Target Recovery |
|---|---:|---:|---:|---:|
| **L\* (Active Oracle)** | 100.00% | 100.00% | 100.00% | **100%** (20/20) |
| **EDSM (Blue-Fringe)** | **99.92%** | **99.56%** | **99.39%** | **75%** (15/20) |
| **RPNI** | 99.01% | 96.66% | 95.66% | **65%** (13/20) |
| **Vanilla RNN** | 72.36% | 71.99% | 71.89% | N/A (continuous) |
| **LSTM** | 68.29% | 68.87% | 69.59% | N/A (continuous) |
| **Extracted DFA (from RNN)** | 66.15% | 67.71% | 68.26% | **5%** (Target-1: **100% exact**, 1.0 fidelity!) |
| **Transformer Encoder** | 60.18% | 56.61% | 56.65% | N/A (continuous) |

### 9.3 Counting & Parity Targets (Standard vs 5× Length)

| Target | RPNI (Std / 5×) | EDSM (Std / 5×) | RNN (Std / 5×) | LSTM (Std / 5×) | Transformer (Std / 5×) | Extracted (Std / Fidelity) |
|---|---:|---:|---:|---:|---:|---:|
| **Parity-2 (2s)** | **100% / 100%** | **100% / 100%** | 47.25% / 52.25% | 49.25% / 50.50% | 50.50% / 50.50% | 49.75% / 59.50% |
| **Mod-3 (3s)** | **100% / 100%** | **100% / 100%** | 68.00% / 61.00% | 66.75% / 65.00% | 85.00% / 65.00% | 66.75% / 94.25% |
| **Mod-5 (5s)** | **100% / 100%** | **100% / 100%** | 89.75% / 79.50% | 98.50% / 80.00% | **100.00% / 50.50%** | 75.25% / 84.00% |

### 3 Sab Se Bare Takeaways (Conclusion)

1. **Data Kam ho (`N = 50–100`) to Neural Networks behtar handle kar lete hain**, magar jaise hi data barhta hai (`N = 250–1000`), **classical state merging (RPNI & EDSM) dominate** kar jati hain (`99%+` accuracy aur `65–75%` exact recovery)!
2. **Exact Rules vs Approximation:** **EDSM** `99.39%` accuracy deta hai **5× length** par bhi; **Transformer** `Mod-5` par standard length mein `100%` laane ke bawajood **5× length par `50.5%`** par gir jata hai!
3. **Explainability:** Extracted DFA ne `Target-1 (5 states)` par **100% exact DFA** wapas recover kar diya (`1.0` fidelity, `0.793` silhouette), prove karte hue ke jab RNN waqai rule seekh le to uske hidden space mein finite-state structure chhupa hota hai!

---

## Chapter 10: Top 12 Viva Questions & Ready-Made Answers

**Q1. Is project ka main goal kya hai?**
> Labelled binary strings (`+` Accept / `-` Reject) dekh kar chhupa hua DFA seekhna, classical state-merging algorithms (RPNI, EDSM) ka muqabla modern neural networks (RNN, LSTM, Transformer) se karna, aur trained RNN ke hidden states se wapas DFA extract karna.

**Q2. DFA kya hota hai? "Deterministic" aur "Finite" ka matlab?**
> Finite matlab states ki tadaad limited hoti hai. Deterministic matlab har state se har symbol (`0` ya `1`) par **sirf ek hi** pakka transition arrow nikalta hai — koi ambiguity nahi hoti.

**Q3. PTA (Prefix Tree Acceptor) kya hota hai aur is se seedha kaam kyun nahi chalta?**
> PTA saari training strings ka shared prefix tree hai. Wo sirf training examples ko yaad rakhta hai (overfitting/ratta), nayi ya lambi strings par fail hota hai. Is liye states ko merge (fold) karke compact DFA banaya jata hai.

**Q4. RPNI aur EDSM (Blue-Fringe) mein kya farq hai?**
> RPNI canonical order mein **pehla consistent merge** accept kar leta hai. EDSM Blue-Fringe **saare RED × BLUE pairs** test karta hai aur **highest evidence score** (matched labelled states overlap) wala merge choose karta hai — is liye baray DFAs par zyada accurate hai (`75%` vs `65%` exact recovery).

**Q5. Determinization folding aur negative-example consistency check kya hai?**
> Do states merge karte waqt agar dono ke same symbol (`0` ya `1`) par children hon to determinism bachane ke liye un children ko bhi recursively merge karna parta hai (folding). Agar merge ke dauran `+` (accept) aur `-` (reject) state ek hi ban jayein, to conflict hota hai aur merge reject kar diya jata hai.

**Q6. 2× aur 5× Length Generalization test kyun zaroori hai?**
> Short unseen test par model pattern memorize kar ke bhi acha score la sakta hai. Jab string 2× ya 5× lambi hoti hai to sirf wahi model jeetta hai jis ne asal finite-state rule seekha ho (jaise RPNI/EDSM/L\*).

**Q7. Angluin's L* active learning kyun add kiya hai?**
> L\* ek teacher/oracle se Membership aur Equivalence queries pooch kar hamesha **100% Exact Target DFA** dhoond leta hai. Ye hamare passive learning algorithms ke liye ek **theoretical upper bound** (ceiling) dikhata hai.

**Q8. Transformer Mod-5 par Standard mein 100% aur 5× par 50.5% kyun laata hai?**
> Kyun ke Transformer loop ke bajaye **Positional Encoding sine/cosine waves** se positions dekhta hai. Train mein usne sirf length `≤ 10` ki waves dekhi hotin; jab `5×` length (`50+`) aati hai to unknown positional vectors ki wajah se attention pattern toot jata hai aur accuracy tukke (`~50%`) par gir jati hai.

**Q9. RNN se DFA kaise extract kiya jata hai?**
> Hum sample strings (+ length-4 prefixes) RNN se guzar kar hidden states `h_t` jama karte hain, unhein RNN decision (`p >= 0.5`) par ACCEPT/REJECT partitions mein baantte hain, K-Means se `k` clusters (states) banate hain, transitions majority vote se fill karte hain, aur Hopcroft minimization lagate hain.

**Q10. Extraction mein "Fidelity" aur "Exact Equivalence" mein kya farq hai?**
> **Fidelity** check karti hai ke extracted DFA **trained RNN ke apne faislon** se kitna match karta hai. **Exact Equivalence** check karti hai ke extracted DFA **asal secret Target DFA** ke har infinite string par barabar hai ya nahi.

**Q11. Exact Equivalence Check kaise 100% mathematical guarantee deta hai?**
> Hum **Product Automaton BFS** chalate hain: start pair `(q0_target, q0_learned)` se saare reachable `(q1, q2)` state pairs explore karte hain. Agar kisi bhi pair par acceptance mismatch mile to shortest **counterexample** mil jata hai; warna infinite strings par dono machines prove ho kar **equivalent** hain.

**Q12. Backend aur Frontend alag kyun banaye hain? Google Colab notebook ka kya faida?**
> Backend (FastAPI + Python + PyTorch) heavy math, automata algorithms aur ML training handle karta hai. Frontend (React + Vite + Recharts + SVG) sirf visual dashboard hai jo API calls se live graphs dikhata hai. Google Colab notebook (`colab/train_and_extract.ipynb`) heavy 20-target GPU benchmark tezi se chala kar `benchmark_results.json` banata hai jo seedha Module 5 mein upload ho jata hai.
