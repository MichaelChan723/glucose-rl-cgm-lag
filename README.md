# Memory vs CGM Lag in RL Insulin Dosing

BIOE70077 Reinforcement Learning for Bioengineers: coursework supplementary code.

> **Status:** all experiments complete (105 glucose runs + 15 Pendulum runs). Headline: CGM lag had no detectable
> effect, because in this single-patient basal-only task a constant basal rate (1.84 U/h, 99.7% TIR) beats every RL
> policy and the policies act largely open-loop. See *Results summary* below.

Online repository: https://github.com/MichaelChan723/glucose-rl-cgm-lag (release `v1.1`)

## What is in this folder

| Path | Contents |
|---|---|
| `src/`, `scripts/`, `tests/` | Our code |
| `configs/` | One configuration file per experiment: `main` (Grid A), `notime` (Grid B), `pendulum` (reproduction), `pilot` |
| `results/raw/` | Raw results of every run: resolved config, versions and timing, training logs, learning curve, per-day results and full glucose/insulin traces |
| `results/processed/`, `results/figures/`, `results/logs/` | Tables, statistics, all plots, console logs |
| `figures/` | The figures as they appear in the paper |
| `requirements.txt`, `THIRD_PARTY_LICENSES.md` | Exact package versions; licences of reused software |

No dataset is needed: all data come from the simulator, which `pip` installs. Trained models (`model.zip`, 14.5 MB for
105 glucose runs and 2 pilot runs) are not in the folder. Download:
<https://github.com/MichaelChan723/glucose-rl-cgm-lag/releases/download/v1.1/trained_models.zip>, then unzip it in this folder; or retrain them with the commands below.

## Coursework task

As continuous-glucose-monitor (CGM) lag increases, does a recurrent (LSTM) PPO policy keep
glycaemic control better than a memoryless MLP PPO policy, and is any benefit due to
recurrence specifically, or simply to seeing past readings (frame-stacked MLP)?

**Hypotheses**
- **H1:** MLP-PPO time-in-range (TIR, 70–180 mg/dL) decreases monotonically from 0 to 15 min of added lag.
- **H2:** at 15 min lag, RecurrentPPO loses ≤ 50% of the TIR that MLP-PPO loses relative to 0 lag.
- **H3 (control):** a 4-frame-stacked MLP-PPO matches RecurrentPPO, so the benefit comes from history, not recurrence.

## Source work (inherited, unchanged)

| Component | Source | Version | Licence |
|---|---|---|---|
| UVA/Padova T1D simulator (patients, CGM noise, pump, meals, risk index) | simglucose, J. Xie, <https://github.com/jxx123/simglucose> | 0.2.11 (PyPI) | MIT |
| PPO | Stable-Baselines3 (Raffin et al., JMLR 2021) | 2.9.2 | MIT |
| RecurrentPPO (PPO + LSTM) | sb3-contrib | 2.9.2 | MIT |
| Pendulum-NoVel hyperparameters, `MaskVelocityWrapper` | RL Baselines3 Zoo (rl_zoo3) | 2.9.2 | MIT |

Papers for these methods:
- PPO: J. Schulman et al., "Proximal policy optimization algorithms", arXiv:1707.06347, 2017.
- LSTM: S. Hochreiter and J. Schmidhuber, "Long short-term memory", Neural Computation 9(8), 1997.
- Stable-Baselines3: A. Raffin et al., JMLR 22(268), 2021.
- Simulator: B. P. Kovatchev et al., "In silico preclinical trials", J. Diabetes Sci. Technol. 3(1), 2009;
  J. Xie, "Simglucose", 2018.

Reproduced result: the published `ppo_lstm-PendulumNoVel-v1` agent, <https://huggingface.co/sb3/ppo_lstm-PendulumNoVel-v1>
(mean return −266.9 ± 180.4). Licence texts are in `THIRD_PARTY_LICENSES.md`.

## Our contribution (separated from inherited code)

| File | What it is |
|---|---|
| `src/glucose_rl/env.py` | New Gymnasium env on simglucose's simulator core: per-reset re-seeding (new day every episode), basal-only piecewise-linear action centred on patient steady-state basal, observation `[CGM, prev action, sin/cos time]`, reward `1 − risk(true BG)/100`. `FastT1DPatient`: identical physics, ~7.5× faster (see below). |
| `src/glucose_rl/wrappers.py` | `CGMLagWrapper` (the independent variable), `ObsNoiseWrapper` (optional extra noise). |
| `src/glucose_rl/metrics.py` | TIR / TBR / TAR / LBGI / HBGI / CV. |
| `scripts/` | Config generation, training + evaluation, benchmark, Pendulum reproduction, grid runner, analysis. |
| `scripts/cgm_ablation.py` | Diagnostic: closed-loop CGM-blind evaluation + ±30 mg/dL action-sensitivity probe for every trained policy. |
| `scripts/fixed_basal_baseline.py` | Non-learning baseline: best constant basal, selected on days 0–19, reported on the 20 test days. |
| `scripts/multipatient_basal.py` | Same sweep across all ten simulator adolescents (evaluation only): is the constant-rate shortcut specific to our patient? |
| `tests/` | Unit tests for lag correctness, seeding, reward independence from CGM, fast-patient equivalence. |

### Why not simglucose's own Gym wrapper?
In v0.2.11, `simglucose.envs.T1DSimGymnaisumEnv` (a) depends on the 2017 `gym` seeding API, which is broken
on current `gym`, and (b) calls `_raw_reset()`, which replays **the same random meal day on every episode**.
An agent trained on it sees one repeated day. `T1DBasalEnv` fixes both.

### Why `FastT1DPatient`?
Profiling showed ~90% of simulator time spent in pandas `Series.__getattr__` inside the ODE right-hand side.
`FastT1DPatient` passes the same parameter values as a `SimpleNamespace`. Trajectories are bit-identical
(`tests/test_env_wrappers.py::test_fast_patient_matches_original`). Throughput goes from 26 to about 195 env-steps/s per core.

### Design notes
- Sensor: simglucose `GuardianRT` (5-min sampling, same noise model as `Dexcom`), so lag levels 0/5/10/15 min = 0/1/2/3 steps.
- simglucose's CGM already measures subcutaneous glucose (Gsub), so a physiological plasma-to-interstitial
  delay is in the patient model. Our lag is *additional* sensor/processing delay.
- Reward is computed from true BG, so lag changes only what the agent sees, not what it is rewarded for.
- Meals are unannounced, with no bolus. Episodes are 24 h (288 steps), terminating if BG < 40 or > 600 mg/dL.

## Installation

Tested on Windows 11, Python 3.12.7, 16-core CPU (training is CPU-only).

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install --no-deps -r requirements.txt
pip install -e .
pytest -q          # 13 tests, ~15 s
```

`requirements.txt` pins exact versions. Note that `simglucose` 0.2.11 declares `gym==0.9.4` (2017), which no
longer imports on Python 3.12. We pin `gym==0.26.2` and `setuptools<81` (for `pkg_resources`), and only
simglucose's simulator core is used. `--no-deps` is
needed because of this conflict (without it pip refuses to install); the file lists every package required.

## Running

```bash
# simulator speed + fixed-policy reference (zero / steady-state / max basal)
python scripts/benchmark_env.py --days 5

# regenerate all configs (single source of truth for budgets/hyperparameters)
python scripts/make_configs.py

# baseline reproduction: PPO vs RecurrentPPO on Pendulum-NoVel
python scripts/repro_pendulum_novel.py --seeds 0 1 2 3 4

# pilot (checks learning, picks budget)
python scripts/train.py --config configs/pilot/mlp_lag0.yaml --seed 0

# one run
python scripts/train.py --config configs/main/lstm_lag15.yaml --seed 0 --vec dummy

# Grid A (main, clock input): 3 policies x lags 0/5/10/15 x seeds 0-4 = 60 runs (resumable)
python scripts/run_grid.py --config-dir main --jobs 4 --seeds 0 1 2 3 4
# Grid B (follow-up, no clock input): 3 policies x lags 0/15/30 x seeds 0-4 = 45 runs
python scripts/run_grid.py --config-dir notime --jobs 4 --seeds 0 1 2 3 4

# diagnostics and non-learning baseline (need the trained model.zip files)
python scripts/cgm_ablation.py --procs 6                   # Grid A -> results/processed/cgm_ablation.csv
python scripts/cgm_ablation.py --procs 6 --prefix notime   # Grid B -> cgm_ablation_notime.csv
python scripts/fixed_basal_baseline.py --procs 6           # -> fixed_basal_sweep.csv, fixed_basal_best.csv

# ten-patient constant-rate check (no trained models needed, ~30 min with 8 processes)
python scripts/multipatient_basal.py --procs 8             # -> multipatient_basal_{select,test}.csv, table_multipatient.tex
```

Use at most 4 parallel jobs with `--vec dummy` on a 16 GB machine: the first attempt (3 jobs × 12
`SubprocVecEnv` workers) ran out of memory. `run_grid.py` sets single-threaded BLAS for each run.

Outputs go to `results/raw/<run_name>/seed<k>/`: resolved config, `meta.json` (versions, hardware, compute
time), Monitor training logs, `eval_curve.csv`, `final_eval_days.csv`, `final_eval_traces.csv`.

## Evaluation protocol
Deterministic policy, 20 held-out simulated days (env seeds 100000–100019), identical across all conditions.
Learning curves use the first 10 of those days every 25k steps (monitoring only, no checkpoint selection).
Unit of analysis = training seed (n = 5): 95% t-intervals, per-seed slope + one-sided Wilcoxon and Friedman
tests for the lag effect, Welch t-test (Mann–Whitney check) between policies.

## Expected runtime
Measured on a 16-logical-core AMD laptop CPU, 15 GB RAM, Windows 11, 4 runs in parallel with `--vec dummy`
(per-run times in `results/raw/<run>/seed<k>/meta.json`): 300k steps take about 50 min (MLP), 46 min (frame
stack) and 100 min (LSTM) per run. Summed over runs, Grid A ≈ 66 h and Grid B ≈ 46 h, so about 16 h and 12 h
of computing with 4 parallel jobs (longer if paused). Pendulum reproduction: 3–4 min (PPO) / 27 min (LSTM) per run. CGM ablation and
constant-basal sweep: minutes.

## Regenerating figures and tables
```bash
python scripts/analyze.py      # reads results/raw/**, writes results/processed/* and results/figures/*
```
| Paper item | File in `results/` |
|---|---|
| Reproduction figure | `figures/fig_pendulum_repro.pdf`, `processed/pendulum_summary.csv` |
| Learning curves | `figures/fig_learning_curves.pdf` |
| TIR against lag, both grids | `figures/fig_tir_vs_lag_both.pdf`, `processed/summary_main.csv`, `summary_notime.csv` |
| Hypothesis tests quoted in the text | `processed/hypothesis_tests.csv`, `hypothesis_tests_notime.csv` |
| Main results table | `processed/table_paper.tex` |
| CGM diagnostics, Grid A | `figures/fig_cgm_ablation.pdf`, `processed/cgm_ablation_summary.csv` |
| CGM diagnostics, Grid B | `figures/fig_cgm_ablation_notime.pdf`, `processed/cgm_ablation_notime_by_lag.csv` |
| Example day (Grid B, 30 min lag, seed 0) | `figures/fig_traces_lag30_notime.pdf` |
| Constant-basal baseline | `figures/fig_basal_sweep.pdf`, `processed/fixed_basal_*.csv` |
| Ten-patient constant-rate table | `processed/table_multipatient.tex`, `multipatient_basal_test.csv` |

`analyze.py` needs no trained models. It reads `results/raw/` plus the saved outputs of the two diagnostic scripts,
`processed/cgm_ablation*.csv` and `processed/fixed_basal_*.csv`. Trained models are needed only to re-run
`cgm_ablation.py`. The zip itself is built with `python scripts/make_supplementary.py --name FirstName_LastName --models`.

## Results summary
- **Reproduction (Pendulum-NoVel, 100k steps, 5 seeds):** PPO full obs. −207 ± 96, PPO masked −1074 ± 227,
  RecurrentPPO masked −328 ± 208 (published SB3 agent: −267 ± 180).
- **Grid A (clock):** no lag effect on TIR for any policy (all Friedman p > 0.4); H1 not supported, H2 undefined,
  H3 not supported (stack 7–11 pp below LSTM, n.s.). Blinding the CGM changes TIR by ≤ 4 pp: the policies
  are time-of-day schedules.
- **Grid B (no clock):** still no lag effect. MLP/stack now use the CGM (blinding costs the MLP ~10 pp at
  0–15 min); the MLP's CGM sensitivity falls with lag; the LSTM ignores the CGM throughout.
- **Constant basal 1.84 U/h** (selected on separate days): 99.7% TIR, 0% hypoglycaemia, better than every RL
  condition (means 72–88%).
- **Ten-patient check** (evaluation only, no retraining): no constant rate out of 41 avoids an early termination
  for all ten adolescents. The best shared rate reaches 63.0% mean TIR only by causing 23.4% time below 70 mg/dL.
  Per-patient safe rates average 66.7%. adolescent#001 (99.7%) is an outlier; the other nine average 63.1%.
  So the constant-rate shortcut is specific to our training patient.

## Known limitations
Simulated patients only, not clinical evidence. Fixed (not time-varying) lag. Single patient in the main grid.
Basal-only control without meal announcement. The ten-patient check is evaluation only, so it shows the
constant-rate shortcut disappears across patients, not that lag would then matter. Reduced training budget compared with published glucose-control work;
5-seed learning curves are still noisy at 300k steps, so policies may not be fully converged. Grid B was added
after Grid A's diagnostics and is exploratory.

## Generative AI and tools acknowledgement
I used Claude (Opus 5.5, Anthropic, https://claude.ai) through Claude Code (Anthropic's desktop app) to help
write and debug the environment, wrappers, experiment and analysis scripts, to launch and monitor the training
runs on my laptop, and to draft and revise the paper text. I reviewed, tested and edited all code and text.
I also used Claude Code's web search, and the PubMed MCP server from Anthropic's "bio-research" plugin for Claude Code
(https://pubmed.mcp.claude.com/mcp), to find and check references. No agent, plugin or MCP server other than Claude
Code itself was used for any run, result or figure. I confirm that the submitted
work is my own and that every reported result comes from my own logged runs.

## Collaboration
I worked on this project alone and did not collaborate with other students.
