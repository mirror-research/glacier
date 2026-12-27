# Glacier: From Action Prediction to Reliable Mobile Agents
### A longitudinal study of learning, representation, execution, and reliability under constrained computation

**Mirror Research | December 2026**  
**Technical report — Part I (Mac experiments, through V24) · Preprint v0.1**  
Part II, covering the ASUS training campaigns and Glacier 4B, will follow. This report has not been peer reviewed and does not claim global state of the art. Glacier 4B results are published separately in the model card and the MDI-150 report.

---

## Abstract

Artificial intelligence agents that operate mobile graphical user interfaces must predict appropriate actions, ground those actions to valid targets, and recognize whether the requested task has actually been completed. These capabilities are often evaluated separately, yet deployment requires their successful composition. We conduct a longitudinal empirical study of mobile interaction policies under consumer-device compute and storage constraints. Part I follows a 5.13-million-parameter pilot, pretrained compact encoder policies, and adaptations of a 322-million-parameter accessibility-based foundation across recorded-state diagnostics, controlled simulation, emulator execution and physical Android interaction. Across several independently recorded experiments, improvements in action prediction do not reliably translate to strict autonomous completion. In one simulator confirmation cohort, two policies reached all 40 requested outcomes but only 30 satisfied strict completion; the earlier reference satisfied 40, and the newer policies produced 40 extra writes. In a separate real-observation experiment, agreement increased from 65 to 130 of 144 recorded states, while a later fresh paired physical cohort remained at zero strict successes out of ten for both compared policies. Representation changes also produced substantial losses before adaptation, while mechanical execution qualification was achievable independently of neural task competence. We characterize these distinctions, negative results and operational trade-offs as evidence for evaluation and learning protocols that separately measure localization, action selection, trajectory progress, completion, side effects and execution integrity. This working first part establishes the empirical foundation for a subsequent vision-language study of Glacier 4B. Final model results and conclusions will be integrated only after auditing the later experiments.

## 1. Introduction

Mobile software is a complex action space. Unlike a question-answering system, a mobile agent changes an external state in ways that cannot always be reversed. It can correctly recognize a Save button yet save the wrong record, enter a value without persisting it, or repeat a submission whose result was not observed. Its success therefore depends not only on recognizing interface elements, but on understanding the user's objective, choosing correct operations, binding arguments, observing effects, adapting to errors, and stopping once the objective has been satisfied.

A practical mobile agent also has a resource budget. Battery, memory, thermal conditions, hardware support, context length and device-specific accessibility mechanisms can make an otherwise capable model unsuitable for local execution. Increasing capacity is one path to stronger behavior, but a larger model does not eliminate problems in the input representation, action contract or environment. A fast model that repeatedly chooses the same incorrect key is not useful; an accurate but slow model that never finishes a task is similarly limited.

The Mirror research program started as an investigation into compact Android decision policies and progressed through more capable pretrained foundations, corrective imitation, auxiliary progress estimates, representation changes, real Android collection and controlled deployment experiments. The purpose of this work is to identify where the bottlenecks actually arise rather than to infer autonomy from isolated step accuracy.

Part I addresses four research questions:

- **RQ1 — Predictive competence:** How does changing foundation capacity, representation and adaptation affect recorded operation and grounding accuracy?
- **RQ2 — Sequential reliability:** To what extent do recorded improvements transfer into autonomous task completion, stopping, recovery and side-effect avoidance?
- **RQ3 — Execution fidelity:** Can neural and infrastructure failures be separated through controlled physical execution, score parity and independent outcome verification?
- **RQ4 — Resource constraints:** What trade-offs arise between model accuracy, observation size, inference speed and hardware limitations?

The intended contribution is an empirical synthesis of matched positive and negative results, together with a reproducible evaluation design that separates model errors from execution and supervision errors. None of the individual ideas of grounding, imitation, progress verification or safe execution is claimed to be novel in isolation. Our contribution is the particular longitudinal evidence across these interventions and hardware conditions, and its implications for practical small-model mobile-agent research. The wider literature and later experiments must still be checked before stronger novelty claims are made.

## 2. Related work

**GUI control and data scale.** AndroidControl provides demonstrations with both task-level goals and step-level instructions, screenshots, accessibility information and structured actions. Li et al. [1] examine the effects of data volume on interface-control agents and identify different scaling behavior for familiar and unfamiliar contexts. This motivates separating low-level action prediction from high-level task competence and using disjoint adaptation/evaluation trajectories. Our historical Mini pilot used a bounded subset of AndroidControl, including a disclosed set of 20 official test episodes; later work excludes those episodes from untouched-test claims.

**Interactive task evaluation.** AndroidWorld [2] introduces a real Android emulator environment with programmatic task setup, dynamic parameters and independent outcomes. Whereas recorded-action metrics evaluate prediction conditional on a previously captured observation, interactive evaluation tests the sequence of observations generated by the agent's own choices. This difference is fundamental to our study. Our controlled simulator and physical suites are not AndroidWorld scores; they are separately defined domains with their own task distributions and limitations.

**Foundation action models.** OS-Atlas [3] investigates large-scale GUI grounding and generalist action models across desktop, web and mobile interfaces. Laya Android [4] offers a substantially smaller, text/accessibility-based typed decision model adapted to AndroidControl. Its native protocol identifies operations and candidate elements rather than generating arbitrary text and application-name arguments. As a result, observation modality, prompt format and supported actions must be specified when comparing Laya with screenshot-based vision-language systems. Part I studies the Laya-derived family; Part II will separately document the later OS-Atlas-derived Glacier 4B family.

**Efficient foundations.** MobileLLM [5] and SmolLM2 [6] illustrate that small models can benefit from deliberate architecture, training and data choices. Their reported language capabilities are not directly comparable with mobile GUI task success. They provide relevant motivation for evaluating small decision policies without assuming that smaller models are inherently unsuitable or that capacity alone resolves reliability failures.

**Generalization and execution.** Recent work on cross-application generalization [7] and perception/execution anchoring [8] emphasizes that a mobile agent can struggle even when a task category is familiar. These results make our observation of a gap between recorded correctness and interactive success consistent with an active research problem, rather than a claim of discovering it first. Our evidence adds a particular series of resource-constrained adaptations, replay-controlled interventions and physical execution comparisons.

## 3. Task formulation and evaluation methodology

### 3.1 Observation, action and state transition

Let a user task be a natural-language goal g. At time t, the policy observes o_t, which may consist of an accessibility hierarchy, text, candidate UI elements, a screenshot, or a combination appropriate to the model. The history h_t contains earlier observations or actions available at decision time; verifier-only results and future labels are excluded from the input.

A proposed action consists of operation u_t and argument a_t. The argument can be a UI candidate identifier or point, literal text, application identity, scroll direction or another operation-specific value. The policy can also propose STOP, represented historically as DONE. An executor attempts the action and produces the next observation. The environment exposes the effects of the interaction to an independent evaluator, not to the policy through privileged answer labels.

For a task subject to a finite action budget, we distinguish a candidate action from its dispatch, dispatch from acknowledgment, acknowledgment from the intended state transition, and the intended state transition from proper task completion. A successful tap does not necessarily establish that the user goal has been met.

### 3.2 Recorded metrics

For a fixed evaluation cohort of N recorded states, operation accuracy is the number of correct operation types divided by N. Grounding accuracy uses a defined subset of actions requiring a point or element and must specify whether the denominator includes examples in which the correct candidate was absent. Exact joint action accuracy requires the correct operation and all applicable scored arguments. These quantities differ between historical protocols; only matched metrics with equivalent definitions and inputs should be compared.

Candidate coverage is separately useful: failure to retrieve the correct selectable UI element is distinct from incorrectly selecting among valid candidates. Likewise, text or app-name generation must be evaluated only on models that support that argument or explicitly reported as unsupported. An unsupported capability is not silently converted to an invented score.

### 3.3 Interactive reliability

Our strict completion criterion requires independent confirmation of the requested outcome, correct termination, and compliance with the permitted action and side-effect constraints applicable to the cohort. Requested outcome achievement is reported separately. We also retain false DONE, missed stopping, incorrect writes, duplicate writes, extra actions and recovery success as individual metrics. A verifier-only intervention cannot turn failed autonomous execution into successful autonomous execution.

This design allows two policies that eventually achieve the same requested result to receive different strict completion scores because one continues acting or changes unauthorized state. It also makes safe abstention distinguishable from premature completion or a verifier error. Historical suites differ in their available verifier evidence; unknown side effects are not scored as known zero.

### 3.4 Evidence levels and experimental controls

| Evaluation setting | What is measured | What cannot be inferred |
|---|---|---|
| Recorded questions | Correct operation, target and arguments on frozen observations | Actions' effects or autonomous recovery |
| Owned simulator | Closed-loop outcomes and verified side effects in modeled apps | General real-Android robustness |
| Android emulator | Interaction with actual Android and supported application interfaces | Physical phone latency, power or thermals |
| Physical Android | Observed execution and outcome on the actual device | Broad app generalization beyond tested tasks |
| Static inference | Decision numerical parity and warmed graph latency | End-to-end user task speed |

Development experiments refine representations and choose candidates. An exposed diagnostic set cannot subsequently be called fresh confirmation; final selection is made without tuning to final answers. Multiple historical cohorts reuse simulator families or source application structures; we do not combine those cohorts into a global accuracy or assume their trials are independent across all versions.

Our current manuscript relies on internally generated historical reports and their retained evidence. The report inventory is hashed. Before the complete paper is published, principal claims will be rechecked against raw case-ledgers, split/protocol manifests, checkpoint identities and the corresponding result files. Confidence intervals and paired comparisons will be added where original per-case data supports them. We do not retrospectively assign an experiment count by counting reports.

## 4. Compact policy development

### 4.1 A 5.13M-parameter pilot

The first compact Mirror Mini prototype used a frozen BERT-Tiny encoder of 4,369,408 parameters, alongside 761,217 trainable interface and prediction parameters (5,130,625 total). Training used 56 episodes and six epochs. A further eight episodes were reserved from the TRAIN split for validation, and a bounded 20-episode official test subset was used for the initial diagnostic. These episodes had already been exposed and must not be presented as a fresh test in subsequent work.

| Pilot specification | FP32 | INT8 |
|---|---:|---:|
| High-level operation | 52/125 | 49/125 |
| High-level joint | 13/125 | 12/125 |
| Low-level operation | 79/105 | 81/105 |
| Low-level joint | 30/105 | 34/105 |
| Warm Mac graph median | 0.640 ms | 0.420 ms |

These timings exclude observation capture, text encoding, dispatch and task progression. The evaluated artifact demonstrated low-cost inference and bounded one-step learning, but not reliable high-level action selection or mobile autonomy.

The completion classifier provided an instructive failure. The initial model predicted no terminal decisions for 20 terminal states. Attempting class balancing led to 116 terminal predictions in 125 high-level test states, only 18 of which were true terminal states. Validation joint accuracy fell from 6/57 to zero. Correcting marginal label imbalance did not suffice to learn when the goal was complete. This early observation motivates outcome-aware supervision and separate stop/recovery metrics throughout the subsequent experiments.

### 4.2 Scaling data and separating objectives

Following the pilot, the acquisition ledger recorded 13,603 training, 137 validation and 1,543 test episodes, with all 20 shard markers completed. These are acquisition totals, not actual training exposures. The evaluation policy retained the disclosure of previously exposed official test episodes.

The full-data low-level action ranker in the overnight V2 study achieved 461/690 recorded joint steps in FP32 and 452/690 after INT8 conversion. The original full Mini reference reached 365/690 under a related diagnostic, but observation, data and candidate coverage differences prevent interpreting the difference as the isolated effect of one learned ranker. V2 also found that contextual reranking on one 2,000-demonstration model improved 407 to 434 of 690 recorded steps; transfer to the full-data ranker produced mixed evidence on screening and calibration. We retain both improvements and regressions because transfer, rather than individual tuning, is the scientific goal.

The distinction between low-level instruction following and high-level goal completion became more apparent in simulation. A specialized execution policy paired with an observed-state task-template planner completed 30/30 controlled tasks, while direct high-goal neural execution completed 0/30 under the evaluated protocol. The paired result establishes the usefulness of decomposition in that domain, but does not establish learned general planning. In a separate physical fixture cohort, a specialized checkpoint completed ten verified tasks with a median of approximately 3.03 seconds; inference ran on the Mac and the actual interface on OPPO. That checkpoint was not the full-data ranker. We therefore do not pool the general ranker's accuracy with the specialized system's task speed.

V3 subsequently ported scoped template execution to the physical phone and reported 30/30 tasks for both FP32 and INT8 in separately measured trials, with roughly 1.7-second median execution. The learned compact planning arm remained weak (33/120 recorded and 0/10 closed-loop). V4 pursued structured progress and bounded recovery, achieving 100/100 in controlled host families. These results showed that operational constraints and observable progress can provide strong narrow competence. They did not establish autonomous generalization to unmodeled applications.

### 4.3 Pretrained compact encoders and representation controls

The V5 studies evaluated alternative compact encoders and supervised adaptation using app-disjoint diagnostic partitions. A selected MiniLM variant improved historical INT8 joint accuracy from 105 to 124 of 240 and reached 153 of 332 on a new application-holdout cohort. A matched frozen Ettin400 reached 163 of 332, while last-layer adaptation and the equal-budget head control both reached 159 of 332. The evidence therefore fails to show an advantage from that particular last-layer adaptation strategy.

A later matched representation experiment improved development joint action prediction from 133/352 to 167/352. The history-conditioned variant reached 170/352, with perturbed history at 172/352, but fell to 20/352 when evaluated goal-only. This contrast suggests that the apparent history-dependent improvement did not establish robust task understanding. It also illustrates why a history-conditioned model should be tested with imperfect, truncated or missing history rather than relying exclusively on teacher-provided prior actions.

The V5 phases exposed a practical efficiency trade-off. A selected MiniLM checkpoint reported approximately 48.6 ms static OPPO inference at a short token budget; a later 256-token configuration reached approximately 90.8 ms. These are separately configured static decision measurements. They must not be averaged into a single end-to-end task-speed estimate or compared against differently scoped measurements as if hardware and input were fixed.

## 5. Adapting a 322M accessibility-based foundation

### 5.1 Targeted supervision and the first transfer failures

The V6 experiments adopted an authentic Laya-Android foundation (approximately 322M parameters) and modified the last encoder layer and scorer, totaling roughly 12.70M adapted parameters. In owned recorded development states, scores increased from 32 to 53 out of 71. In a separate frozen simulator cohort, strict completion improved from 2/20 to 7/20; Mac-hosted physical predictions improved from 4/20 to 6/20. However, native-protocol retention regressed slightly across goal-only, gold-history and low-level tracks, and authentic phone-local inference was not yet verified because the FP16 export failed.

V7 introduced a field-conditioned adaptation and achieved 160/233 recorded strict development steps, compared with 125/233 for the original and 128/233 for V6. Exact input payload predictions increased from 0/45 to 14/45 relative to the original. The independent 40-task confirmation nevertheless yielded one strict success and 32 false completion proposals. V6 reached three successes on the same cohort. No new candidate qualified for promotion.

This sequence demonstrates that adding target or field knowledge can improve local decision accuracy without resolving the trajectory-level stopping and recovery problem. It is important not to describe the larger development score as a general model-quality advance once the new confirmation result has failed.

### 5.2 Corrective imitation, auxiliary progress and outcome verification

V8 corrective imitation used student errors and independently qualified corrective states. The corrective policy reached 12 of 24 owned development tasks versus zero for original Laya. Applying explicit role constraints yielded 24/24 versus 15/24 for original Laya under the same rules. The improvement in scoped simulator capability was real, but external role constraints constituted part of the evaluated system. The confirmation set was sealed at this stage. The corrective arm still proposed false completion in eight tasks.

V9 studied a learned composite with auxiliary progress and field-role prediction. The unmasked composite completed 24/24 primary development tasks and 21/24 fresh transfer, compared with 4/24 primary tasks for its adapted foundation-only arm. The learned auxiliary components accounted for much of the improvement under that mechanism. This result argues for explicit attribution of neural and non-neural system components rather than presenting a composite score as the isolated performance of its foundation. The fresh transfer result fell short of the predefined 22/24 gate, and no physical task evaluation occurred in V9.

V10 provides a particularly informative example of the difference between reaching the requested state and reliably stopping. In the historical locked 40-task simulator confirmation, both newer V10 systems achieved every requested outcome, yet only 30 tasks were strict successes, whereas the earlier V9 composite completed 40. The V10 variants performed 40 extra writes and failed to stop on ten tasks. Evaluating eventual outcomes alone would have assigned identical 100% success to both generations and concealed the 25-percentage-point loss in strict reliability.

| Historical V10 confirmation | Requested outcome | Strict success | Recovery |
|---|---:|---:|---:|
| Original Laya-Android | 0/40 | 0/40 | 0/8 |
| V8 corrective | 8/40 | 7/40 | 0/8 |
| V9 composite | 40/40 | 40/40 | 8/8 |
| V10 full | 40/40 | 30/40 | 6/8 |

This comparison is not an external official benchmark or proof of broad autonomy. It is a matched internal confirmation that directly tests the consequences of a different stopping and progress mechanism. The exposed cohort is not reused as fresh evidence.

V11 attempted a fallback using the complete earlier V9 system. Although the fallback recovered 40/40 on the already exposed confirmation, it reached only 22/24 fresh development strict tasks with four incorrect writes and two duplicates. No new model weights were trained. The failure shows why an engineering repair that restores a known benchmark should still be subjected to independent, side-effect-aware tasks.

### 5.3 Input contracts and the distinction between fast inference and competent behavior

A lightweight physical runtime in V12 achieved 40/40 acknowledged key dispatches and exact host/device agreement on live observations at approximately 1.76 ms median neural inference. It completed zero of five calculator tasks, consistently selecting the same incorrect key. The complete 322M foundation subsequently executed live on the OPPO in V13, and four neural arms passed per-decision token/action parity under their recorded scopes. All five evaluated policies nevertheless completed zero of five calculator tasks each. The full decision path with a 1,024-token observation was approximately 9.2–9.4 seconds median.

Together these experiments separate three kinds of achievement: valid computation, valid execution, and intelligent choice. A parity test checks whether representations and implementations agree; an acknowledgment checks whether the interaction was dispatched; neither confirms correctness of the goal-directed action.

Representation compaction in V14 reduced the mean token count from 1,024 to 244.48 (76.125% reduction). Yet the original model's recorded joint result declined from 12/25 in the complete-action representation to 9/25 in the compact variant. The adapted V9 model declined from 9/25 to 5/25. Native-question oracle subgoals produced stronger diagnostic scores, but the study did not establish an autonomous planner. These are the measured effects of specific formatting choices, not a universal relationship between token count and competence.

V22 later provided a more direct representation-boundary diagnostic: the same parent checkpoint scored 37/48 under its existing format and 3/48 in a new compact format before adaptation. Adaptation preserved the new-format result at 3/48. Because the collapse precedes the training intervention, the evidence localizes an important problem to the changed interface/representation rather than to failed gradient updates alone. The dataset is limited; the finding does not imply all representation errors share one cause or that additional capacity could not help.

## 6. Learning from real Android interactions

V16 developed replay-qualified corrective curricula, including 686 distinct newly verified search/corrective states from 47 successful teacher trajectories, alongside historical replay. Nineteen safe-abstention states after an irreversible strict failure were tracked separately rather than treated as successful demonstrations. Adaptation changed 854,020 LoRA values and 5,383 auxiliary objective-head values while retaining the foundation. Corrective training achieved 16/16 strict development tasks, but only 12/24 fresh related-simulator tasks, with incorrect, duplicate and extra writes and ten false completion stops. This was not a qualified deployment candidate. In separate scoped physical tests, the selected phone-local checkpoint completed one of five calculator tasks; a targeted real-balanced checkpoint later completed three of five matched new physical tasks versus one of five preserved corrective. These modest results require careful cohort labels.

V17 enlarged the real-observation training data. A clean curriculum contained 971 new real training states drawn from 131 trajectories, 2,048 replay rows and 198 derived native-question views (not additional unique states). Held real recorded-state agreement increased from 65/144 to 130/144, and exact field/value joint prediction from 8/18 to 17/18. Yet a later fresh paired physical comparison scored 0/10 for both the parent and the follow-up. The main simulator retention cohort remained 16/16, while fresh transfer missed its reliability gate.

The important observation is a disparity, not a universal causal law: stronger real-observation supervision improved predictions on recorded states, while actual agent-induced state transitions, long-horizon task progress and termination remained unresolved. Increasing the amount of recorded real data is insufficient evidence of broader competence unless the autonomous evaluation also changes.

V20 moved the research into an actual Android emulator, collecting 190 verified GUI teacher trajectories and 917 accepted training states across Notes, Calendar and Files applications. In V21 the foundation and inference environment were qualified for emulator coexecution, including numerical parity repairs. Both the incumbent and V20 candidate scored 0/4 on the matched fresh real-Android pilot. A simulator reference result of 37/48 versus the matched starting baseline 31/48 did not establish emulator autonomy. Grounding and real executable trajectories are useful supervision, but the system must show that it can generalize to the new states resulting from its own actions.

## 7. Separating physical execution reliability from model intelligence

The V23 lineage explored controlled physical collection, execution and independently verified replay. The initial pilot reported strict physical completion from 1/6 to 2/6 with host inference, but did not qualify an overnight training mission. The overnight run later gathered many exploratory observations; only independently verified and deduplicated examples were classified as corresponding supervised states. Raw exploratory events were not counted as successful demonstrations.

Physical qualification required repairs to software focus and accessibility mechanisms. In V23.2, two fresh control rounds eventually completed 10/10 each after earlier 6/10 rounds. A 30-minute stability cohort confirmed 269/269 interactions and 73/73 mechanical tasks across 24 three-app switching cycles, with no observed mechanical failures or wrong-package dispatches in that post-repair cohort. This establishes scoped execution infrastructure evidence, not neural intelligence.

In V23.3, with the qualified execution mechanism and common typed objective and authorized argument binding, the prior physical research reference completed 6/15 strict tasks and the newly trained candidate 4/15. Both reached seven requested outcomes. Some tasks had unknown side effects that could not be independently adjudicated. The adapted checkpoint was not promoted.

V24 subsequently retained the prior physical reference and built a balanced 1,438-state native curriculum from 2,262 unique compatible states. Its final held simulator comparison did not qualify replacement of the earlier reference. No new physical result was claimed.

The experiments support a practical evaluation order: qualify mechanical execution, qualify numerical parity, check recorded model behavior, then run frozen autonomous outcomes under the same action and side-effect contract. The requirements are cumulative. The first two cannot substitute for the fourth.

## 8. Preliminary discussion

### 8.1 The accuracy-reliability gap

The historical record contains multiple examples of improvement on a proxy without corresponding improvement in the actual agent task. V7 improves development action prediction but fails confirmation; V10 preserves all requested outcomes while regressing strict reliability; V17 sharply improves recorded-state agreement but does not improve the later paired physical suite. The shared empirical conclusion is that reliable sequential behavior is a separate evaluation target.

This matters because an action can be locally reasonable but globally harmful. A repeated write may be plausible given the input, especially if the observation does not expose whether a prior action persisted. A task-conditioned representation that discards relevant progress evidence can produce equivalent model inputs that warrant different outcomes. Supervision should not force opposite labels for observationally indistinguishable states. Instead, researchers should identify the relevant visible state, action outcome or history required to distinguish them.

### 8.2 Diagnose errors before increasing capacity

The V5 encoder comparisons, V14 compaction, V22 pre-adaptation regression and V12 live constant-action failure motivate distinguishing capacity bottlenecks from action-contract, observation and runtime bottlenecks. Our experiments do not measure a universal scaling law. They show that additional training, different parameter counts or more data cannot be credited for improvement unless the comparison holds inputs and outcomes sufficiently constant.

### 8.3 A useful negative-result taxonomy

We recommend a taxonomy in which failures are attached to the earliest observable causal event where evidence permits: required target missing; target present but misranked; wrong operation; wrong argument or literal; ambiguous state; progress/recovery error; incorrect stop; duplicated side effect; stale observation; runtime dispatch or conversion failure; and resource admission stop. Unknown attribution remains unknown. In a few cases the causal stage is established by matched controls (for example, V22 before versus after adaptation); in others the classification is merely a diagnostic hypothesis requiring further tests.

### 8.4 Limits of Part I

Most controlled simulation uses narrow families and internally authored tasks; real physical cohorts are small and often focus on a few applications. Adaptation datasets may overlap a pretrained foundation's earlier training. Static neural inference times differ in token budget, precision, architecture and device placement. Some composite systems rely on deterministic role or objective controls. We deliberately preserve those distinctions.

The historical data contains exploratory tests, failed qualification experiments and previously exposed official test episodes. They have research value, but they do not establish state-of-the-art or general Android autonomy. More complete evaluation, exact provenance auditing, appropriate release rights, and the later Windows evidence are required before broad claims or the publication of model artifacts.

---

## Part II — in preparation

The completed paper will add the full training transition from the compact accessibility-based lineage to the independently based vision-language Glacier 4B, including V25–V29 reports, the qualified and rejected teacher/learning experiments, the Atlas/DPO and supervised-adaptation runs, comparative Benchmark B, native holdouts, and resource/reproducibility audits. No later experiment will be invented, and no score will be revised apart from explicitly documented corrections to the underlying measurement or reporting.

Final abstract, combined findings, comparative charts, full conclusion, author list, public supplement, data/model card, and release statement will be completed once those sources are available and independently checked.

## References (working bibliography)

[1] Li, W., Bishop, W., Li, A., Rawles, C., Campbell-Ajala, F., Tyamagundlu, D., and Riva, O. (2024). *On the Effects of Data Scale on UI Control Agents.* [arXiv:2406.03679](https://arxiv.org/abs/2406.03679). [AndroidControl repository](https://github.com/google-research/google-research/tree/master/android_control).

[2] *AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents.* (2024; ICLR 2025). [arXiv:2405.14573](https://arxiv.org/abs/2405.14573). [Official benchmark](https://google-research.github.io/android_world/).

[3] *OS-ATLAS: A Foundation Action Model for Generalist GUI Agents.* (2024). [arXiv:2410.23218](https://arxiv.org/abs/2410.23218). [OS-Atlas-Pro-4B](https://huggingface.co/OS-Copilot/OS-Atlas-Pro-4B).

[4] *Laya Android* (model card). [ByunByun/laya-android](https://huggingface.co/ByunByun/laya-android).

[5] *MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases.* (2024). [arXiv:2402.14905](https://arxiv.org/abs/2402.14905).

[6] *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model.* (2025). [arXiv:2502.02737](https://arxiv.org/abs/2502.02737).

[7] *Same Tasks, Different Apps: Why Mobile GUI Agents Fail to Generalize?* (2026). [arXiv:2609.34139](https://arxiv.org/abs/2609.34139).

[8] *UIAnchor: Anchoring UI Perception and Action Execution for Reliable Service-Composed Mobile Task Automation with GUI Agents.* (2026). [arXiv:2611.20753](https://arxiv.org/abs/2611.20753).

**Provenance:** Results in this report come from Mirror's internal experiment reports (the Mirror Mini pilot, the scale and overnight studies, and the numbered V3–V24 reports), each registered with a SHA-256 digest. A public reproducibility supplement will accompany the complete paper.
