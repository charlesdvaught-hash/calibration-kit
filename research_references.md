# Research References for SwarmChat Pipeline Design

## Context & Token Budget

### 1. RepoExec
- **GitHub:** FSoft-AI4Code/RepoExec
- **Paper:** "On the Impacts of Contexts on Repository-Level Code Generation"
- **Relevance:** Evaluates how code-generation models handle repository-level dependencies across different context sizes.
- **Context Tiers:**
  - Full-Size: Complete implementation details, docstrings, and signatures of all dependencies.
  - Medium-Size: Signatures and docstrings only — tests interface inference.
  - Small-Size: Signatures only — most constrained, minimal-information scenario.
- **Key Metric:** Dependency Invocation Rate (DIR) — measures whether models actually utilize provided context or ignore it.
- **Key Insights:**
  - Small-size contexts (signatures only) heavily impair small and medium LLMs.
  - Foundational models redundantly reimplement existing logic.
  - Instruction-tuned models inject unnecessary complexity.
  - Full context yields peak performance, but structured dependency retrieval is mandatory when context windows are tightly managed.
- **Application to SwarmChat:** Our "200 token" goal isn't about less context — it's about the RIGHT context. The old 800-token prompt gave wrong context (other models' prose, spec notebook, shared memory). The minimal prompt gives right context (brief + stage + format) but may be too thin for stages requiring deep project understanding (e.g., awaiting_questions).

### 2. RepoCoder
- **GitHub:** microsoft/CodeT (RepoCoder Directory)
- **Relevance:** Implements iterative retrieval-generation pipeline rather than dumping massive repositories into a single context window.
- **Key Insight:** Smaller models can code effectively with restricted token budgets by dynamically fetching and refining cross-file snippets across multiple generation loops.
- **Application to SwarmChat:** Supports progressive context disclosure — don't dump everything upfront, retrieve on demand via [REQUEST_CONTEXT].

### 3. RepoBench
- **GitHub:** Leolty/repobench
- **Relevance:** Evaluation harness and dataset pipelines for multi-file code completion. Measures how context length and cross-file imports affect prediction accuracy.
- **Key Insight:** Helps determine precisely how much background file context is required before performance plateaus.
- **Application to SwarmChat:** Context budget tuning — find the plateau point for our 3B models rather than guessing.

## Voting, Consensus & Execution Pipelines

### 4. Semantic Voting / MBR-Exec
- **GitHub:** facebookresearch/mbr-exec
- **Paper:** "Semantic Voting: Execution-Grounded Consensus for LLM Code Generation"
- **Relevance:** Solves the LLM voting problem by moving from text-matching majority votes to execution-grounded consensus.
- **Pipeline:**
  1. Sketch-Based Input Generation: LLM generates abstract input sketches (e.g., "an empty list," "a negative boundary condition"). These are instantiated into concrete test inputs.
  2. Execution Fingerprinting: Multiple candidate solutions are run against the test suite. Each candidate gets an execution fingerprint (vector of outputs/exceptions across inputs).
  3. Semantic Clustering: Solutions with identical functional behavior are clustered. Representative of the largest cluster is selected.
- **Key Results:** Execution-based selection outperforms text-based majority voting by 19-52 percentage points. Input test quality matters more than aggregation rule complexity.
- **Application to SwarmChat:** Our Critic does text-based review (APPROVE/REJECT on plan text). This is weak — two plans can look different but be functionally equivalent, or look similar but have different flaws. Instead:
  - Let the Architect write the plan.
  - Decompose into tasks.
  - Have the Coder implement task 1.
  - Run it — the execution fingerprint IS the vote.
  - Pass = plan validated. Fail = plan rejected with concrete traceback as the objection.
  - This skips the entire critic_review → programmer_review → reject → awaiting_plan loop.
  - **CAVEAT:** Running code is dangerous — needs sandboxing (Docker container or similar) before executing model-generated code.

### 5. LLM-Blender
- **GitHub:** avnlp/llm-blender
- **Relevance:** Modular pipeline for multi-model ensembling.
- **Components:**
  - PairRanker: Evaluates and votes on candidate generations from different models.
  - GenFuser: Synthesizes winning elements into a final output.
- **Application to SwarmChat:** Could inform how we combine outputs from multiple models (e.g., granite's plan + phi's review + agent007's code) rather than sequential turn-taking. PairRanker could rank candidate plans; GenFuser could merge the best elements.

## Summary: What This Means for SwarmChat

| Problem | Old Approach | Research-Informed Approach |
|---|---|---|
| Context budget | 800-token dump of prose + memory + episodes | Right context per stage: brief + decisions + format constraint (~200 tokens) |
| Plan review | Text-based APPROVE/REJECT loop (infinite rejections) | Execution-grounded: implement task 1, run it, pass = approved, fail = rejected with traceback |
| Voting | Text matching ("did the Critic say APPROVE?") | Execution fingerprinting (does the code actually work?) |
| Multi-model collaboration | Sequential turn-taking with dedup | PairRanker/GenFuser-style ensembling of candidate outputs |
| Code safety | Direct execution on host | Docker container or sandbox before running model-generated code |
