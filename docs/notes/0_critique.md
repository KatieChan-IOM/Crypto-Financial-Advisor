I critique four pieces of prior work that between them cover the three parts of the project:
reinforcement learning (RL) for crypto trading, rigorous backtesting and explanations for non-technical users.
Two user studies are cited as supporting evidence but not critiqued.
Each critique ends with a note on the source's publication status and quality.

1. FinRL (Liu, Yang, Gao and Wang, 2021)
	What it is: An open-source framework that packages a full pipeline for RL trading: market data, Gym-style environments, plug-in RL algorithms (Stable-Baselines3, ElegantRL, RLlib) and tutorials for stock trading, portfolio allocation and crypto.

Strengths:
- Modular and reproducible, which lowers the barrier to building RL trading agents.
- Its crypto use case includes transaction costs and compares the agent against an equal-weight portfolio and BTC buy-and-hold.

Weaknesses:
- The crypto demonstration uses 5-minute data, training on 1 to 20 October 2021 and testing on 21 to 30 October 2021. That is ten days in one market phase. It is presented as a reproduction of an earlier published study (Jiang and Liang, 2017), and the framework supports rolling retraining windows, so this limits the demo, not the framework.
- Results are close: PPO returned 103%, against 99% for equal weight and 93% for BTC buy-and-hold. Only cumulative return is reported for this case, and one short window cannot show whether such a gap is skill or luck.
- The paper says FinRL caters for entry-level users, but even that route is a Python library worked through in notebooks, so it still assumes coding skills and offers nothing a non-technical user could act on. The core paper has no explanation layer (its reference list includes a separate explainable-DRL portfolio paper, Guan and Liu (2021), not reviewed here).

Lesson: Reuse the idea of a Gym-style environment with costs and baselines, but evaluate over far longer and more varied periods.

Source quality: Peer-reviewed (ACM ICAIF 2021, doi:10.1145/3490354.3494366). The authors built the framework, so the demonstrations are showcases and not independent tests. Three of its authors (Liu, Gao and Wang) also wrote Gort et al. (2023), so the two are not independent evidence.

2. Gort et al. (2023): backtest overfitting in crypto deep RL

What it is: A paper arguing that earlier deep RL crypto results were optimistic because of backtest overfitting. It frames overfitting detection as a hypothesis test, using combinatorial cross-validation to estimate a probability of overfitting and rejecting agents above a 10% threshold.

Strengths:
- Names the problem directly and gives a quantitative method. It criticises walk-forward testing for validating in only one market situation, and standard k-fold cross-validation for assuming independent data.
- Includes a 0.3% fee per trade and tests PPO, TD3 and SAC, rejecting SAC (21.3% estimated overfitting probability) while accepting PPO (8.0%) and TD3 (9.6%).
- In a falling market its PPO agent lost the least (-34.96%, against -50.78% for the S&P BDM index).

Weaknesses:
- Data is thin: training from 2 February to 30 April 2022 and testing from 1 May to 27 June 2022, on 5-minute bars. The test window is about two months, and it covers a crash.
- Assumes trades execute at market price and ignores slippage, justified only by high liquidity.
- The volatility-index (CVIX) threshold that triggers selling everything (90.1) was set from the average index value during the two crash periods inside the test window. The paper states this, so test-period information leaks into the strategy.
- Its Table 3 shows every strategy lost money in the test window (PPO -34.96%, equal weight -47.78%), so the claim is a smaller loss, and the paper does not isolate how much of that comes from the sell-all rule.
- Passing the overfitting test does not imply profitability: TD3 passed (9.6%) yet lost 59.08%, and PPO with k-fold validation passed (7.9%) yet lost more (-55.54%) than PPO with walk-forward validation, which failed (17.5%, -49.39%). Only return and volatility are reported.
- No explanation component and no user interface.

Lesson: Take the overfitting concern seriously and report an overfitting check, but test across several years and regimes, with every threshold chosen from training data only.

Source quality: Presented at the AAAI-23 Bridge Program on AI for Financial Services, according to the authors' code repository; I cite the arXiv version (arXiv:2209.05559). The arXiv PDF carries an ICAIF 2022 header, but I could not find it in the ACM proceedings or an ACM DOI, so I treat it as a lightly reviewed bridge-program paper rather than a full conference paper. It is strongest as a statement of the overfitting problem and method. Its empirical section is short and partly leaks test information, so use it for the idea and not for performance claims.

3. Bysik and Ślepaczuk (2026): ML Bitcoin trading under transaction costs

What it is: A preprint evaluating XGBoost, LSTM and iTransformer forecasts of hourly returns on a BTC/USDT USD-margined futures contract from Binance, using about 70,000 observations from 2018 to 2026 in a 27-fold walk-forward protocol (12-month training, 3-month validation and 3-month test windows, rolled forward quarterly).

Strengths:
- Long, strictly forward in time, and honest about costs. Simple sign-based strategies stop working once 10 basis points of costs (an all-in effective cost per position change) are imposed, and a cost-aware filter that only trades when the expected move exceeds costs restores profitability in some configurations.
- Statistically cautious. Bootstrap tests do not support claiming one model is better than the others, and Sharpe-ratio comparisons against the passive buy-and-hold benchmark do not reject after bootstrap adjustment, so none of the strategies is shown to beat simply holding Bitcoin.

Weaknesses:
- Forecasts returns rather than learning a decision policy, so it does not address sequential decision-making under uncertainty.
- Bitcoin only (and a futures contract, not spot), with no explanation or user-facing component.
- A recent preprint with no peer review that I could find.

Lesson: A good model for my evaluation design: many walk-forward folds, a cost sensitivity analysis, buy-and-hold as the benchmark to beat, and a formal significance test rather than a raw comparison. It also sets a realistic expectation: beating buy-and-hold after costs is a high bar.

Source quality: An arXiv preprint (arXiv:2606.00060, dated May 2026) with no peer review that I could find, so cite it as a preprint and treat its results with caution. Its headline returns come from selected configurations, and the authors themselves describe several effects as statistically fragile.

4. Kumar, Vishal and Ravi (2022): SHAP for RL stock trading

What it is: An application of SHAP to a DQN agent trading stocks from the SENSEX and DJIA indices, trained on daily data from January 2014 to May 2021 and tested from June 2021 to June 2022.

Strengths:
- Shows that SHAP can be attached to an RL trading agent, and presents explanations as waterfall plots.

Weaknesses:
- The agent has two actions (buy or sell). The explanation describes how the previous 30 days of predicted rewards influenced today's decision, which is hard for a layperson to interpret.
- The paper's own summary table lists the target audience as experts and executives.
- Explanations are not tested with users, and the paper reports no trading performance, baselines or transaction costs. Some worked examples are hard to follow (for instance advising against buying on a day with a positive predicted reward for buying), and nothing checks that the explanations are faithful or useful.
- Stocks, not crypto.

Lesson: SHAP is feasible, but turning attributions into advice a non-expert can act on, and checking that it helps, is left open.

Source quality: An arXiv preprint (August 2022, 28 pages including references) with no journal or conference version found. It works as a proof of concept, but its claim to be the first explainable RL method for stock trading should be checked, since FinRL's reference list cites an earlier explainable-DRL portfolio paper (Guan and Liu, 2021).

Supporting evidence (cited but not critiqued)

- Bertrand, Eagan and Maxwell (2023), ACM FAccT, pp. 943-958: in a life-insurance robo-advisor study, feature-based explanations did not improve appropriate reliance or understanding compared with no explanation, and dialogue-style explanations raised trust, sometimes to the user's detriment.
- Ben David, Resheff and Tron (2021), AIES, pp. 390-400: explanations increased adoption of AI financial advice and willingness to pay.
Together: explanations can raise trust and adoption without improving understanding, and neither study covers RL or crypto. Explanations therefore need to be tested for understanding, not just trust.

Gaps identified

(The pitch slides group gaps 1 and 2 under "Evaluation".)

1. Short evaluation windows in RL crypto work. The RL crypto examples reviewed test over ten days (FinRL) and about two months (Gort et al.), while the most rigorous work (Bysik and Ślepaczuk) uses a long walk-forward protocol but forecasts returns instead of learning a policy, and finds no strategy that significantly beats buy-and-hold. Gort et al. also set a trading threshold from test-period data, and every strategy in their test window lost money, so their evidence is thinner than it first looks.
2. Inconsistent cost assumptions. Costs range from 10 basis points (0.1%) to 0.3% per trade, FinRL's crypto demo does not state its rate, and slippage is often ignored. Results are rarely shown as a function of cost.
3. Explanations are not connected to RL crypto advice or tested with users. The SHAP-on-RL paper targets experts and does not test users. In robo-advice, explanations raised trust and adoption but not understanding, and neither user study covers RL or crypto. Explanation quality therefore has to be evaluated, not assumed.
4. Usability. Even FinRL's entry-level route assumes coding skills, and none of the four sources delivers plain-language advice to a non-technical user.

Caveat on the evidence: Two of the four critiqued sources share authors (FinRL and Gort et al.), and three are not fully peer-reviewed (two preprints, Bysik and Ślepaczuk and Kumar et al., plus Gort et al. as a bridge-program paper), so these gaps are tentative and the literature review should widen the base.

References

Ben David, D., Resheff, Y.S. and Tron, T. (2021) Explainable AI and adoption of financial algorithmic advisors: an experimental study. In Proceedings of the 2021 AAAI/ACM Conference on AI, Ethics, and Society (AIES '21). New York: ACM, pp. 390-400. doi:10.1145/3461702.3462565.

Bertrand, A., Eagan, J.R. and Maxwell, W. (2023) Questioning the ability of feature-based explanations to empower non-experts in robo-advised financial decision-making. In Proceedings of the 2023 ACM Conference on Fairness, Accountability, and Transparency (FAccT '23). New York: ACM, pp. 943-958. doi:10.1145/3593013.3594053.

Bysik, A. and Ślepaczuk, R. (2026) Machine learning-based Bitcoin trading under transaction costs: evidence from walk-forward forecasting. arXiv preprint arXiv:2606.00060.

Gort, B.J.D., Liu, X.-Y., Sun, X., Gao, J., Chen, S. and Wang, C.D. (2023) Deep reinforcement learning for cryptocurrency trading: practical approach to address backtest overfitting. AAAI-23 Bridge Program on AI for Financial Services. arXiv:2209.05559.

Kumar, S., Vishal, M. and Ravi, V. (2022) Explainable reinforcement learning on financial stock trading using SHAP. arXiv preprint arXiv:2208.08790.

Liu, X.-Y., Yang, H., Gao, J. and Wang, C.D. (2021) FinRL: deep reinforcement learning framework to automate trading in quantitative finance. In Proceedings of the 2nd ACM International Conference on AI in Finance (ICAIF '21). New York: ACM. doi:10.1145/3490354.3494366.
