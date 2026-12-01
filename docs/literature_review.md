# Literature and repository review (v2)

Question: what research exists on **measuring the value of training data/tasks for
coding-agent models**, at both the SFT stage (task + trajectory) and the RL stage
(task + environment + verifier)?

**How this was built.** About 35 web searches across 20 sub-topics (November
2026), two rounds: a first pass, then a targeted second pass per sub-area for SFT
and RL separately. Limits: findings come from abstracts and search summaries, not
full reads of each PDF; arxiv.org is not reachable from this environment, so
nothing was verified against primary text. Items marked *(unverified)* surfaced
only as a title or a single secondary mention. Unpublished lab-internal work is
invisible to this method.

**Correction to v1.** v1 said no paper applies counterfactual attribution to agent
trajectories. That still holds for **SFT on agent trajectories** after targeted
searching, but v1 under-counted in three places: (1) influence-based data
selection for **LLM RL** is an active line with at least five papers; (2)
**downstream-validated curation** of agent trajectories has grown quickly in 2026;
(3) there is a first paper **scoring RL environment quality** per task.

---

## 1. Map of the field

| | Asks "does it look good?" (proxy) | Asks "does training on it help?" (counterfactual) |
|---|---|---|
| **SFT, generic LLM data** | Perplexity, diversity, LLM-judge quality | Mature: LESS, LoGra, TRAK, In2Core, DataInf, AirRep, STRIDE, IPROX |
| **SFT, code (single-turn)** | Complexity / clustering pruning | One paper: Infra (influence for math/code reasoning) |
| **SFT, agent trajectories** | Active: outcome filters, rubrics, PRMs, evolved filters; several validated by downstream resolve rate | **Not found** for LLM agents. Nearest: ATHENA (robot trajectories), this project |
| **RL, reasoning (math/code problems)** | Active: pass-rate / difficulty filtering | Active: CROPI, GradAlign, LearnAlign, I-PPO, Snapshot of Influence |
| **RL, agentic SWE/terminal tasks** | Common practice: drop always-solved / never-solved tasks, weak tests; EQS environment score | **Not found** |

The two empty cells are the long-horizon agentic ones. Everything around them is populated.

---

## 2. SFT stage

### 2.1 Counterfactual attribution on generic LLM fine-tuning (mature)

- [LESS](https://arxiv.org/abs/2402.04333) (ICML 2024): projected, Adam-aware LoRA gradients vs a target set; 5% subsets can beat full data; small-model features transfer to larger models.
- [LoGra / LogIX](https://arxiv.org/html/2405.13954v1): influence functions at Llama3-8B / 1B-token scale via gradient projection.
- [TRAK](https://proceedings.mlr.press/v202/park23c/park23c.pdf), [DataInf](https://arxiv.org/pdf/2310.00902) (LoRA-specific influence), [In2Core](https://arxiv.org/pdf/2408.03560) (influence coresets; ~50% data for similar performance).
- [AirRep](https://arxiv.org/pdf/2505.18513) (NeurIPS 2025): learned attribution encoder with group pooling; LDS on par with or above LoRA-gradient methods at ~80× lower inference cost, after an expensive one-off training.
- [STRIDE](https://arxiv.org/html/2606.05165) (June 2026): attribution as sparse recovery from subset perturbations; reports best LDS on pre-training attribution and 12× speed-up, with SFT checks.
- [IPROX](https://arxiv.org/abs/2602.17835v1) (ICLR 2026): builds an influence-preserving *proxy* by compressing the target model; a 1.5B proxy of Qwen3-4B beats a 1.7B off-the-shelf proxy. **Directly relevant to our small-proxy assumption: off-the-shelf small models are a weaker proxy than a compressed copy of the target.**
- [In-Run Data Shapley](https://arxiv.org/pdf/2406.11011), [Traceprop](https://arxiv.org/abs/2602.01312): values accumulated during the one real training run.
- In-context proxies: [ICON](https://www.themoonlight.io/review/icon-in-context-contribution-for-automatic-data-selection), [Data Whisperer](https://arxiv.org/abs/2505.12212v3), and [in-context probing](https://arxiv.org/pdf/2407.12259), which finds prompting approximates gradient attribution only when the task resembles the training data.
- [Concept Influence](https://www.far.ai/blog/concept-data-attribution-02-2026) (FAR.AI, 2026): attribute to semantic directions; first-order approximations match influence functions at 20× less cost.

**Reliability evidence (mixed).**
[DATE-LM](https://arxiv.org/pdf/2507.09424): no method dominates; simple baselines competitive; results sensitive to evaluation design.
["Do Influence Functions Work on LLMs?"](https://arxiv.org/pdf/2409.19998): often poor.
[From Reweighting to Rewriting](https://arxiv.org/pdf/2609.02771) (Sept 2026): influence estimates can correspond weakly to actual intervention effects.
An [ICLR 2026 benchmark](https://arxiv.org/pdf/2511.04715) validates influence by fine-tuning on filtered data and proposes a proxy indicator to avoid exhaustive retraining.
A [design-space study](https://arxiv.org/html/2606.04928v1) argues averaging scores over a whole long document dilutes localized evidence — a warning for trajectory-level averaging.

### 2.2 Code data (single-turn)

- [Infra](https://arxiv.org/pdf/2505.19949) (NeurIPS 2025): influence functions over math/code reasoning data at example, sequence and token level; hard math examples help both math and code, easy code tasks help code most. The only influence paper found on code, and it is not agentic.
- Pruning by heuristics: [Code Less, Align More](https://arxiv.org/pdf/2407.05040) (embedding clustering), [Data-efficient fine-tuning for code generation](https://arxiv.org/abs/2504.12687) (complexity + distribution consistency; 40% of data matches full).

### 2.3 Agent trajectories — proxy quality, increasingly validated downstream

This is where the activity is. All of these score how a trajectory *looks*; the better ones then check the selection by fine-tuning and measuring resolve rate.

| Work | Signal | Validation |
|---|---|---|
| SWE-Gym, SWE-smith, CoderForge | Tests pass | Resolve rate of the final model |
| [Kimi K2](https://arxiv.org/pdf/2507.20534) | LLM judge vs task rubric (rejection sampling) | Model-level only |
| [LoRA curation study](https://arxiv.org/pdf/2607.17205) | Multi-dimension continuous score; error-retry rate dominant | Held-out CE; finds quantity > quality at 500–2k |
| [STITCH, "Yet Even Less Is Even Better"](https://arxiv.org/pdf/2604.00824) | Logistic regression on agentic features, then segment selection by sliding memory | SWE-bench Verified, Multi-SWE-bench, 30B–355B models; <1k trajectories |
| [SWE-Prime](https://arxiv.org/abs/2608.27449) | Process quality + result quality + representativeness; segment-level loss | 10% subset beats all 32k resolved; baseline = random 10% |
| [CurateEvo](https://arxiv.org/abs/2607.06140) | Curation strategy as code, evolved using dev-set failures | Tool-use benchmarks (+2.7–3.2 points) |
| MetaCurate *(unverified, arXiv 2610.23134)* | Filters evolved from pairwise LLM judgments | Controlled SFT vs random and hand-written filters |
| [JudgeMix](https://arxiv.org/pdf/2611.16174) | Judge-guided mixed rollouts | Downstream pass@1 after SFT |
| [Step-weighted masks](https://www.alphaxiv.org/abs/2605.07276), SWE-TRACE, SWE-Shepherd, P2T | Step-level teacher / PRM scores reweight the loss | Varies |
| [Open-SWE-Traces](https://arxiv.org/html/2606.16038v1) | — | Unresolved trajectories included beat resolved-only |
| [Learning From Failure](https://arxiv.org/abs/2402.11651v2) | Tag failures as negatives | Helps on non-SWE agent tasks |

Related signals: [RSIBench-Data](https://arxiv.org/pdf/2607.25886) reports data strategies are as often neutral or harmful as helpful and gains are fragile; [OptimSyn](https://arxiv.org/abs/2604.00536) uses influence scores as the reward for a synthetic-data generator and reports dataset-level influence correlates with held-out accuracy (QA data, not agents) — the closest existing work to our "revise data generation" goal.

### 2.4 Agent trajectories — counterfactual attribution

Not found for LLM coding/tool-use agents after three differently-phrased targeted searches. Nearest neighbours:
- [ATHENA](https://arxiv.org/pdf/2606.16208) (June 2026): accelerated multi-task influence functions for **robot** trajectory data curation. Same structure (long trajectories, heterogeneous tasks), different domain.
- [Long-Horizon Agent Trajectory Attribution](https://arxiv.org/abs/2608.06909v1): attributes *outcomes to components within* a trajectory (failure attribution), not training value.

---

## 3. RL stage

In RL the unit is the **task/prompt** (plus its verifier), and its value depends on the current policy, so it changes during training.

### 3.1 Influence / gradient-alignment selection for LLM RL (active, v1 missed this)

| Work | Idea | Reported result |
|---|---|---|
| [CROPI](https://arxiv.org/pdf/2510.26491) (ACL 2026) | Off-policy influence from pre-collected trajectories; re-select each stage | 2.66× step speed-up using 10% of data per stage (1.5B); beats learnability, pass-rate, DAPO baselines |
| [GradAlign](https://arxiv.org/abs/2602.21492) (Feb 2026) | Prioritise problems whose policy gradient aligns with a small trusted validation set | Adaptive curriculum; code released |
| [LearnAlign](https://arxiv.org/pdf/2506.11480) (Findings of ACL 2026) | Gradient alignment + success-rate learnability to fix length bias | Beats LIMR with much less data on math and code |
| [I-PPO](https://arxiv.org/pdf/2604.01597) (Apr 2026) | TracIn-style per-episode influence; drop episodes anti-aligned with validation gradient | Beats SFT and PPO; robust with validation set ≈10% of training data |
| [Snapshot of Influence](https://icml.cc/virtual/2025/48714) (NeurIPS 2025 oral) | Local attribution over the recent PPO buffer; iterative influence filtering | Better sample efficiency incl. RLHF for LLMs |

These are mostly short-horizon reasoning problems (math, some code), 1.5B–7B models. None was found on long-horizon agentic rollouts, where one episode is tens of thousands of tokens.

### 3.2 Difficulty / learnability filtering (dominant practice)

Core finding repeated across papers: prompts the policy solves about half the time carry the most signal; always-solved and never-solved prompts give zero gradient under GRPO.
[Online Difficulty Filtering](https://arxiv.org/html/2504.03380), [HIVE "Train at the Moving Edge"](https://arxiv.org/html/2603.25184), [ThinkPrior](https://arxiv.org/pdf/2609.09075) (zero-rollout difficulty priors from a smaller model), [Prompt Replay](https://arxiv.org/html/2603.21177v1), [prompt predictive models](https://arxiv.org/pdf/2602.01970), [partition function as difficulty scheduler](https://arxiv.org/pdf/2602.12642), and the [HyperCLOVA X THINK report](https://arxiv.org/pdf/2506.22403) (offline + online filtering both help).

### 3.3 Task and environment quality for agentic coding RL

- [Auditing Reward Hackability in Code RL Environments](https://arxiv.org/abs/2606.16062) (June 2026): per-task **Environment Quality Score** combining verifier discrimination, hackability, a test-quality term and cross-model learnability, with KEEP/FIX/DROP triage. Finds 28.5% of a 49-task SWE-bench Verified sample and 25% of 20 R2E-Gym tasks accept an incorrect patch. Small samples; hand-set weights; not validated against training outcomes. **Closest existing thing to a "task value" score for RL.**
- Practice in SWE RL systems: [SWE-Master](https://arxiv.org/pdf/2602.03411) keeps only tasks with mixed success/failure; [Arctic-SWE](https://arxiv.org/pdf/2610.24914) uses execution-grounded filtering, issue refinement and retires tasks solved by luck; [Agent Lightning](https://arxiv.org/pdf/2608.17528) adds a model-based difficulty filter on SWE-smith; [SWE-rebench V2](https://arxiv.org/pdf/2602.23866) ships per-task clarity/difficulty/test-pathology metadata; [Composer 2](https://arxiv.org/pdf/2603.24477) upsamples harder tasks by turn count and thinking tokens; [category-aware expert training](https://arxiv.org/pdf/2609.23377) stratifies tasks by category.
- Reward-hacking measurement: [Reward Hacking Benchmark](https://arxiv.org/html/2605.02964v1) (RL post-training raises exploit rate 0.6% → 13.9%), [SpecBench](https://arxiv.org/pdf/2605.21384).
- Benchmark-side task validation: [Terminal-Bench 2.0](https://arxiv.org/html/2601.11868v1) (229 → 89 tasks via human review, oracle solution must pass, no-op agent must fail).

No study was found that measures how much each task or environment family contributes to the trained agent's performance.

---

## 4. Surveys

[A Survey on Data Selection for Language Models](https://arxiv.org/html/2402.16827v3) (2024); a survey of instruction-tuning data selection (JAIR 2025, [arXiv 2402.05123](https://arxiv.org/abs/2402.05123v3)); [Efficient LLM Training from Data-centric Perspectives](https://www.themoonlight.io/review/a-survey-on-efficient-large-language-model-training-from-data-centric-perspectives) (Luo et al., 2025); [TDA adoption and use cases](https://arxiv.org/pdf/2501.12642); [Credit assignment in RL for LLMs](https://arxiv.org/html/2604.09459v1) (2026). None focuses on agent trajectories or RL environments.

---

## 5. Where the gap actually is

1. **SFT:** plenty of trajectory scoring, some validated by resolve rate, but each paper validates *its own selection once*. Nobody reports how well any score predicts measured value across many batches (an LDS-style check), so methods cannot be compared and a new batch cannot be priced. Counterfactual attribution on agent trajectories is unexplored for LLM agents.
2. **RL:** influence-based selection exists and works on short problems. Unexplored: long-horizon agentic tasks, and valuing a task *before* spending rollouts on it. The EQS paper scores environment quality but is not tied to training outcomes.
3. **Across stages:** no work found that values the same task for both uses, although a task too hard for a teacher (worthless for SFT) may be among the best for RL.

This narrows the project's claim to novelty: not "trajectory quality measurement", which is crowded, but **validated, comparable value estimates for agentic coding data, covering both SFT and RL use**.

## 6. Open-source code

| Repo | Use |
|---|---|
| [princeton-nlp/LESS](https://github.com/princeton-nlp/LESS), [logix-project/logix](https://github.com/logix-project/logix), MadryLab/trak, pomonam/kronfluence, TRAIS-Lab/dattri | SFT attribution |
| [sunnweiwei/AirRep](https://github.com/sunnweiwei/AirRep) | Representation-based group attribution |
| [StigLidu/GradAlign](https://github.com/StigLidu/GradAlign); CROPI and LearnAlign (code stated as public) | RL data selection |
| [Kyle-Lyu/data-efficient-finetuning](https://github.com/Kyle-Lyu/data-efficient-finetuning) | Code-data pruning baseline |
| [evolvent-ai/RSIBench-Data](https://github.com/evolvent-ai/RSIBench-Data) | Benchmark for data-centric interventions |
| harbor / terminal-bench | Running tasks, rollouts, verifiers |

## 7. Data and models

Unchanged from v1. Trajectories: `nebius/SWE-rebench-openhands-trajectories` (used), `nebius/SWE-agent-trajectories`, SWE-smith, SWE-Gym, R2E-Gym, CoderForge, Open-SWE-Traces. Terminal: NVIDIA Terminal-Corpus, `PrimeIntellect/Terminal-Lego-15k`, LiteCoder (SFT trajectories and a separate 602-environment RL set), TerminalTraj. Executable RL environments: SWE-rebench V2, R2E-Gym, SWE-smith. Models: Muse Spark Open (816B MoE) and gpt-oss-20b are targets; scoring uses small open models, with IPROX suggesting a compressed copy of the target is a better proxy than an unrelated small model.

## 8. Implications for the design

1. Keep the **LDS harness** as the core contribution; add the published trajectory scores (error-retry rate, STITCH-style features, judge rubric) as estimators so they are compared on equal footing with gradient methods.
2. Add an **RL track**: task-level estimators = pass-rate learnability, GradAlign/CROPI-style policy-gradient alignment from a few rollouts, and EQS-style verifier checks; ground truth = short RL runs on task subsets.
3. Score **segments, not whole trajectories**, then aggregate: SWE-Prime, STITCH and the dilution result all point the same way.
4. Treat **proxy-model transfer** as a first-class risk (IPROX).
5. Do not assume failed trajectories have negative value (Open-SWE-Traces, our own first run).
