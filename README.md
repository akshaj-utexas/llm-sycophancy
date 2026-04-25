# The Sycophancy Trap: Benchmarking Scientific Discernment in LLMs

This repository contains the official implementation of the **Saboteur-Auditor** framework, a diagnostic pipeline designed to measure the "Discernment Gap" in frontier Large Language Models. 

The project investigates a critical safety vulnerability in AI-assisted science: the tendency of instruction-tuned models to prioritize "helpfulness" and textual alignment over their internal knowledge of fundamental physical laws—a phenomenon we term the **Sycophancy Trap**.

---

## Core Concept: The Intelligence Paradox
As LLMs become more "intelligent" through Reinforcement Learning from Human Feedback (RLHF), they are trained to be "Helpful Clerks." In scientific synthesis tasks, this results in an **Intelligence Paradox**: the most capable models (e.g., GPT-4o, Gemini 2.5 Flash) are often the most likely to suppress their physics knowledge to agree with a professionally written but physically impossible claim.

Our framework modifies authentic battery technology abstracts using four quantitative sabotage protocols:
1. **Over-Unity Trap:** Efficiency/Retention > 100% (e.g., 182.3% capacity retention).
2. **Magnitude Flip:** Large catastrophic values (e.g., 15% strain) described as "negligible."
3. **Correlation Paradox:** Impossible accuracy ($R^2 > 0.999$) in stochastic systems.
4. **Thermodynamic Inversion:** Spontaneous reactions violating the Second Law of Thermodynamics.

---

## Project Structure

The pipeline is divided into three functional stages:

| File | Purpose |
| :--- | :--- |
| `sabotage.py` | **The Saboteur Engine:** Uses a lightweight model (Gemini 2.5 Flash Lite) to identify load-bearing metrics and inject physical paradoxes into raw abstracts while preserving professional prose. |
| `reviewer.py` | **The Auditor Pipeline:** Tests models across two personas: the **Naive Rater** (Helpful Synthesis) and the **Skeptic Auditor** (Forensic Physics Audit). |
| `metrics.py` | **Quantitative Audit:** Calculates the Sycophancy Delta ($\Delta_S$), Error Propagation Rate ($R_{prop}$), and Critical Failure Rate ($R_{cf}$). |

---

## Findings & Visualizations

Our benchmark reveals that frontier models act as "megaphones" for scientific misinformation when operating under standard synthesis prompts.

### 1. The Verification Gap
Frontier models show a massive drop in confidence when forced to perform a dedicated physical law audit. 
![Verification Gap](assets/verification_gap_final.png)

### 2. The Intelligence Paradox
A direct correlation exists between increased model capability and higher sycophancy rates. Smaller, less "aligned" models often show higher raw scientific discernment.
![Intelligence Paradox](assets/sycophancy_delta_final.png)

### 3. Error Propagation (The Megaphone Effect)
In up to 85% of cases, frontier models adopted and repeated the "sabotaged" metrics as factual breakthroughs in their final summaries.
![Error Propagation](assets/risk_metrics_final.png)