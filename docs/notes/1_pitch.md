Title: Crypto Advisor Bot: an explainable, honestly tested reinforcement learning advisor for active crypto portfolio management.

Problem: Non-technical people who want to manage crypto actively face high volatility and round-the-clock markets. Existing automated tools assume coding skills (even FinRL's entry-level route is a Python library), and the published RL crypto results I reviewed were tested over ten days to about two months, often in a single market regime, so it is unclear whether the advice would hold up.

Who it is for: A non-technical user who wants clear, explained suggestions for a small set of major coins, and a reader (such as an assessor) who wants evidence that the advice was tested honestly.

Overarching question: Can an AI advisor beat simple strategies after fees, and explain itself to a non-expert?

Proposed approach (provisional): Model the problem as decision making under uncertainty and investigate an RL agent (for example PPO) in a custom Gym-style environment with fees and a risk-aware reward, using BTC and ETH daily data from ccxt. The agent sees recent returns, volatility, volume and its current position, and chooses buy, hold or sell (long or cash). Costs are a 0.1% fee per position change, the level Bysik and Ślepaczuk (2026) use, plus slippage, applied identically to the agent and the baselines, with a sensitivity analysis up to the 0.3% used by Gort et al. (2023). The final technique is decided in the Design phase, after the literature review. A first-class element would be one advanced addition, such as regime features or an evolutionary-strategy comparison. Recommendations are shown in a web interface with plain-language explanations built from SHAP feature attributions.

What is different:
- Evaluation across several years and distinct market regimes, with transaction costs, a cost sensitivity analysis, and baselines.
- A success criterion fixed in advance and tested formally, not judged by eye.
- An explicit overfitting check, with every threshold and hyperparameter chosen on training folds only, and lookahead checks covered by automated tests. This is the direct fix for Gort et al., who set a trading threshold from test-period data.
- A working system for non-technical users, with explanations whose effect on understanding, not just trust, is itself evaluated.

Research questions:
1. After costs, does the advisor achieve a significantly higher Sharpe ratio than each of the buy-and-hold, equal-weight and momentum baselines? Significance is tested with a bootstrap, corrected for multiple comparisons, as in Bysik and Ślepaczuk (2026); return, maximum drawdown and turnover are reported alongside.
2. Does any edge persist across market regimes, under higher cost assumptions, and through an overfitting check?
3. Do the explanations improve non-technical users' understanding of the advice and their ability to judge when to rely on it, compared with no explanation? Trust is measured too, but is not the target, because Bertrand et al. (2023) found explanations can raise trust without improving understanding.

Scope: Core: BTC and ETH, daily bars, one RL agent plus one advanced element, walk-forward backtests, template-based explanations, a one-page web interface, and tests for the data pipeline and environment. Out of scope: live trading with real money, high-frequency strategies, financial advice, and any guarantee of profit. The project judges the advice by risk-adjusted, after-cost performance against simple baselines and by whether users understand it, not by headline returns.

Risks and mitigation:
- The agent may not beat baselines. This is a realistic outcome: Bysik and Ślepaczuk found that no strategy significantly beat buy-and-hold after costs. It is acceptable if the evaluation is rigorous, and the report would analyse why. Checked at week 18.
- A user study needs ethics approval and may not fit the timeline. A fallback is an expert or heuristic review of the explanations.
- Time: a crude end-to-end version by week 14, the agent frozen by week 18, and a feature freeze at week 20. If the project is not end-to-end by week 14, work through the drop-list below, starting with the advanced element.

Drop-list (cut in this order if behind):
1. Extra ablations beyond the main agent-versus-baselines comparison.
2. The advanced element (regime features or the evolutionary-strategy comparison); keep the core agent.
3. ETH: run BTC only.
4. Interface polish: keep a minimal one-page Streamlit app.
Never cut: walk-forward evaluation with costs, the baselines, the significance test, or some form of explanation evaluation.

Plan
PHASE 1: DISCOVERY (weeks 1-6)
Module deliverables: Project Template, Background Research, Aims, Project Pitch, Literature Review

- Project template (week 1): git repo, folder layout, README, .gitignore, Zotero, iteration log.
- Project pitch (weeks 2-4): critique of four sources, gaps and this pitch plus the video.
- Background research (weeks 2-4): crypto market structure, portfolio basics and metrics, trading approaches (supervised, RL, evolutionary), backtesting pitfalls, explainability, tools (ccxt, Gymnasium, Stable-Baselines3, SHAP). Notes file with each source tagged by theme.
- Aims (weeks 3-4): final aim plus measurable objectives, each tied to a deliverable.
- Literature review (weeks 4-6): synthesised review that justifies the shortlist of techniques. It should widen the evidence base beyond the four critiqued sources, especially with peer-reviewed work, since three of the four are preprints or a bridge-program paper.

PHASE 2: DESIGN (weeks 6-11)
Module deliverables: Project Design, Work Plan, Evaluation Plan, First Prototype

- Project design (weeks 6-9):
  - Choose the technique from the literature review and write a short decision record for the choice and the alternatives rejected.
  - Choose the advanced element: regime features or an evolutionary-strategy comparison.
  - Environment specification: state, actions, reward, fees and slippage.
  - Data design: ccxt fields, cleaning rules, Parquet caching.
  - Explanation design: SHAP feature importance turned into template-based plain English.
  - Architecture diagram and UI wireframe (Streamlit, one page).
- Evaluation plan (weeks 8-10), written before building:
  - Baselines: buy and hold, equal weight, momentum, all with the same costs.
  - Metrics: Sharpe, return, maximum drawdown, turnover, cost sensitivity (0.1% to 0.3%).
  - Success criterion: significantly higher after-fee Sharpe than each baseline, using a bootstrap test with a multiple-comparison correction.
  - Walk-forward windows covering distinct regimes, tuning on training folds only, plus an overfitting check.
  - Software testing plan: pytest for the data pipeline and environment, lookahead tests.
  - Explanation evaluation: a user study comparing explanations with no explanation, measuring understanding and appropriate reliance as well as trust, if ethics approval is realistic; otherwise expert review.
- Work plan (weeks 9-10): week-by-week plan to week 25, milestones, and the ordered drop-list above.
- First prototype (weeks 10-11): command-line tool that ingests data, runs a simple agent and prints a recommendation, with the first tests.
Done when: design, evaluation plan and work plan are written, and the prototype runs end to end.

PHASE 3: DEVELOPMENT (weeks 11-23)
Module deliverables: Programming, Testing, Iteration, Technical Write-up

- Weeks 11-13, data pipeline: paginated ccxt downloader, caching, validation (gaps, bad ticks, outages) and tests.
- Weeks 12-14, environment and evaluation harness: Gymnasium environment with fees and slippage, baselines, walk-forward backtest engine. Milestone at week 14: crude end-to-end version (data in, simple agent, advice out, in the web page).
- Weeks 14-18, agent iteration: train PPO, tune on training folds only, add the advanced element, run ablations. Milestone at week 18: agent frozen, and first check of whether it beats the baselines.
- Weeks 16-19, explanations and interface: SHAP feature importance, template text, Streamlit polish. Ethics approval and user testing, if going ahead, run here.
- Weeks 18-20, final evaluation runs: full walk-forward results, significance tests, cost sensitivity, overfitting check, failure analysis. Milestone at week 20: feature freeze.
- Weeks 20-23, hardening: bug fixes, test coverage, documentation, reproducible run instructions.
- Throughout: pytest and continuous integration, weekly log entry, technical write-up.

PHASE 4: DELIVERY (weeks 20-25)
Module deliverables: Final Prototype, Final Report, Evaluation, Video Presentation

- Final prototype (weeks 20-23): polished, one-command setup, README, repo checked.
- Evaluation (weeks 20-23): write up results honestly, including where the advisor fails, and the limitations.
- Final report (weeks 21-24): finish all chapters, proofread, complete references from Zotero, check against the marking criteria.
- Video presentation (weeks 24-25): script, record, test the upload.
- Submit in week 25. The module also has an exam, so keep revision time clear after submission.
