# DECOMPOSITION — the task in named parts, before any code

**The task.** Given the shop, obtain an ordering policy by each of three routes (order-up-to sweep, value iteration, Q-learning), score all three by one rule, see what changes when one condition of the shop changes, and recommend one route in writing.

I read the task as five jobs that must all be done and that depend on each other in one direction only: *define the shop and the one scoring rule*, *produce a policy by each route*, *compare them fairly*, *change one condition*, *argue from the evidence*. The seven subproblems below are those jobs, with the three routes kept separate.

## 1. The subproblems

| # | Name | What it does (one job) | Done when |
|---|---|---|---|
| S1 | Shop and scoring rule | Defines the shop (`ShopParams`, with an optional delivery fee `K`) and the single scoring rule: exact expected discounted return from start stock 5 in an endless shop, γ = 0.95. Also defines regret = optimum − score. | `score_policy` returns one number in tenge for any legal policy. |
| S2 | Order-up-to sweep | Tries every order-up-to level 0..10 in the simulator, keeps the level with the best simulated mean return, returns it as a policy. | A policy is returned and the days used are counted. |
| S3 | Value iteration | Uses the model (P, R) and repeats the Bellman optimality backup until the values stop moving; returns the greedy policy. My part: `bellman_backup`. | Values move by less than the tolerance; the policy is optimal under S1's rule. |
| S4 | Q-learning | Lives in the shop one day at a time, without P or R, and updates one table entry per day; returns the greedy policy of the table. My parts: `epsilon_greedy` and `q_update`. | The requested number of days is used; a policy is returned. |
| S5 | Fair comparison | Runs S2–S4 on one shop, one γ, one scoring rule and the same ten seeds; reports score, regret, days used, backups, seconds and spread (sd, min, max). | One table in which only the route differs. |
| S6 | Change one condition (S5 reused as a function with a new fee `K`; nothing new to implement except the budget comparison) | Repeats S5 on a shop with a delivery fee K > 0 chosen from the table of fees, and compares S2 and S4 when each gets the same number of days. | A fee table, a comparison at fee K, and a table by budget of days. |
| S7 | Recording and justification | Writes `results.json` from the printed numbers and writes `JUSTIFICATION.md` using only those numbers. | Every number in the write-up appears in the notebook's output. |

**How a reader can check that the set is complete and has no overlap.** Take each verb of the task and find its owner:

| Verb in the task | Owner |
|---|---|
| *obtain a policy by each route* | S2, S3, S4 (one each) |
| *score by one rule* | S1 (defines it), S5 (applies it) |
| *see what changes when one condition changes* | S6 |
| *recommend one route in writing* | S7 |

Each verb has an owner, and no route appears twice. The scoring rule exists only in S1: S2–S6 call it and never re-implement it.

**Why not fewer, and why kept apart.** A smaller set could merge S3 and S4 ("the two learning routes"), but they need different inputs (a model versus only experience) and fail in different ways, and that difference is what the comparison is about. S1 and S5 are separate so that the rule that scores the routes is defined once and cannot differ between them.

## 2. Inputs, outputs and data flow

| # | Input (name, type, shape) | Output (name, type, shape) |
|---|---|---|
| S1 | fee `K` (float ≥ 0); shop constants (capacity 10, prices, demand probabilities) | `ShopParams`; `score_policy(params, policy, gamma) -> float` (tenge); `legal_mask`: bool array, states × actions = 11 × 11 |
| S2 | `ShopParams`; γ; number of episodes (int ≥ 2, enforced by the harness); seed (int) | `TablePolicy` (probabilities, 11 × 11); the chosen level; score (float); days used (11 levels × episodes × 100) |
| S3 | `p_next` (actions × states × states); `reward` (states × actions); `mask` (states × actions, bool); γ < 1; tolerance | `q` (states × actions) from my backup; values `v` (states,); `TablePolicy`; number of sweeps; number of backups; score; 0 days |
| S4 | `ShopParams` (only to build the simulator and the mask); γ < 1; number of days; seed; step size α = 0.5 decaying as α/(1 + n/50); ε = 0.2 | table `q` (11 × 11, −inf on orders that do not fit); `TablePolicy`; score; days = backups = number of days |
| S5 | the shop and rule from S1; the three route functions; seeds 0..9 | table: mean/sd/min/max of score, mean regret, days, backups, sec/run |
| S6 | fee `K`; budgets of 1,000 to 100,000 days | fee table; comparison at fee K; regret by budget for Q-learning and the sweep |
| S7 | the tables from S5 and S6 | `results.json`; `JUSTIFICATION.md` |

**Data flow, in order.**
1. S1 builds the shop and the scoring rule.
2. S2, S3 and S4 each receive the same shop and each return a policy (S3 also needs `p_next` and `reward`, derived from the shop; S2 and S4 only see simulated days).
3. S1's `score_policy` scores every policy.
4. S5 takes the optimum (S3's score) and turns every score from S2 and S4 into regret against it, then aggregates over the seeds. (S3 → S5 is the only place where one route's output feeds another.)
5. S6 repeats steps 1–4 with the fee K, then gives S2 and S4 equal days.
6. S7 records the tables and argues from them.

**What each part does when something is wrong** (checked against `lab07_core.py`).
- S1: `TablePolicy` raises `ValueError` if a row is not a probability distribution or puts weight on an order that does not fit on the shelf, so no illegal policy can be scored.
- S2: the harness raises `ValueError` if fewer than two episodes are asked for (it needs a standard error), so the smallest sweep is 2 episodes × 11 levels × 100 days = 2,200 days.
- S3: `run_value_iteration` stops when no value moved by more than the tolerance (1e-6 tenge). If values are still moving after the safety limit of 10,000 sweeps it raises `RuntimeError`, and I use no result as the optimum. It raises `ValueError` if `bellman_backup` returns the wrong shape or a non-finite value on a legal order. The greedy policy breaks ties towards the smaller order.
- S4: needs 0 ≤ γ < 1 (otherwise `ValueError`). An order that does not fit has Q = −inf and is masked, so it is never chosen.
- S5: `compare_strategies` raises `ValueError` if given fewer than two seeds, because then there would be no spread to report.

Each subproblem could be implemented from its row in this table without reading the others, because its inputs, outputs and shapes are all named.

## 3. Constraints, assumptions and the reason for the split

**Constraints, by subproblem.**
- S1: one scoring rule for every route; γ < 1; start stock 5.
- S2: may only simulate the shop; searches only the order-up-to family.
- S3: may use P and R and uses no days; must ignore Q on orders that do not fit.
- S4: must not see P or R; the last day of a 100-day episode must still look ahead from the next stock (truncation, not termination); must use the step size it is given.
- S5 and S6: same shop, γ, scoring rule and seeds for every route; in the budget comparison, the same number of days.
- Whole task: numpy only, no API key, no GPU, no cost.

**Assumptions, and where each matters.**
- The shop is stationary (demand and prices do not drift): matters most for S2 and S4, which learn from samples.
- The model (P, R) is complete and correct: matters only for S3.
- The simulator is faithful to the real shop: matters for S2 and S4.
- Ten seeds are enough to show the spread between runs: matters for S5 and S6.

**Why this split.** It follows what each route needs (a simulator, a model, only experience) and what each gives (the best rule of a family, the exact optimum, a policy that improves with days). Each subproblem therefore has one clear requirement and one clear way to fail, and the comparison in S5 isolates the difference between routes.

**One alternative split, considered and rejected.** Group the routes by *where their data comes from* instead of by route: one block "uses the model" (S3) and one block "learns from sampled days" containing both the sweep (S2) and Q-learning (S4). This is a natural split, because S2 and S4 both draw days from the simulator and both are charged in days. I rejected it for three reasons. (1) They learn different things: the sweep estimates the value of whole fixed policies from complete episodes and can only return a member of one family, whereas Q-learning estimates a value for every (state, order) pair from one day at a time and can return any policy. A single block would hide that difference, and Part 4 is designed to probe exactly that, by changing a condition under which the best policy may leave the order-up-to family. (2) Their costs are counted differently (the sweep does no backups; Q-learning's backups equal its days), so one block would need two accounting rules inside it. (3) My functions `epsilon_greedy` and `q_update` belong only to Q-learning and have to be checked separately by `check_q_learning`, which is easier when Q-learning is its own subproblem. So I keep S2 and S4 apart and let S5 put them side by side under one rule.

**The assumption that would hurt most if it were wrong:** that the model (P, R) is correct and available. If a real manager does not have it, S3 cannot run, and its perfect score says nothing about the shop that the manager actually runs; the comparison would then be between S2 and S4 only.
