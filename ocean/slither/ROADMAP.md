# Slither — performance state and training roadmap

## Current throughput (4060 Ti, 16-mirror worlds, sustained end-to-end)

| config | sustained SPS |
|---|---|
| pre-optimization (solo env, scans over full pellet pool) | 538K |
| active-pellet list + drift fix | 2.81M (1B-step run) |
| + segment spatial grid 16x16 (final) | **3.13M sustained, 4.0M peak** |

Measured walls:
- Env phase ~30% / GPU train phase ~70% of wall time.
- Train phase: 524,288 transitions per epoch in ~78ms = **6.7M transitions/s
  hardware ceiling** on the 4060 Ti. This caps sustained SPS regardless of env
  speed.
- Measured regressions (do not use): minibatch_size 65536 breaks the
  cudagraph path (1.45M sustained), num_threads=20 and total_agents=32768
  both measured slower than the 4096-agent / 8192-minibatch / 16-thread
  defaults on this machine.

## Train phase: kernel fusion plan

The train epoch should take ~8ms of pure compute on this GPU; it takes
~78ms. The 10x gap is launch overhead, memory-bound element-wise chains,
and sequential scans. Ranked work items:

| item | replaces | expected |
|---|---|---|
| MinGRU parallel prefix scan | 128 sequential step-kernels per layer | biggest single win; log-depth recurrence |
| fused per-step GRU kernel | gate + state update + output split across kernels | ~2x on recurrence |
| fused PPO loss | separate policy/value/entropy/KL kernels | one minibatch read instead of four |
| fused GAE | sequential advantage loop | log-depth + single pass |
| fused Muon update | Newton-Schulz passes per tensor | fewer small kernels |

Expected total: 78ms -> 20-30ms per epoch => sustained SPS ~8-12M.
Effort: days. The MinGRU scan needs exact numerical parity with the
sequential version (parity harnesses exist in tests/). Only worth it if
multi-hour selfplay leagues become a regular workload; a 1B-step run
already completes in ~6 minutes.

## Training roadmap

### Phase 1 — solo vs bots, swept and scaled (current)
1. Hyperparameter sweep: `./puffer sweep` with config/slither.ini
   ([sweep] section, metric = score). Trials cost ~1-2 min each at
   current SPS; 20-40 trials is under an hour.
2. Long run at the winning config: 1-5B steps, solo (num_agents=1,
   num_bots=15), reset_on_death=1, num_food=160.
3. Plateau trigger: eval perf curve flattens AND kills/ep saturates.
   The ceiling is the scripted bot AI, not the architecture — once the
   policy fully exploits it, gradient signal goes to zero.

### Phase 2 — selfplay fine-tune (only after phase 1 plateaus)
1. Seed the selfplay pool with the phase-1 checkpoint
   (base.load_model_path; the pool starts from the loaded policy).
2. Keep bots in the world (hybrid, e.g. num_agents=12, num_bots=6).
   Pure-mirror worlds catastrophically overfit: a 1B-step 16-mirror
   run with zero bots evaluated at perf 1.2 vs bots (near-random),
   while hybrid mirror+bots transferred normally.
3. Trainer selfplay knobs: selfplay.enabled, selfplay.max_size,
   selfplay.opp_timeout_steps, vec.num_policies,
   vec.hist_policy_percent. Single-agent envs need the round-robin
   frozen-slot fallback in env_setup (already patched in
   src/pufferl.cu).

## Key findings so far
- Loot economy drives hunting: corpse drops at 2x mass + 8-kill reward
  took kills/ep from 0.02 to ~4. Food scarcity alone did not.
- reset_on_death=1 gives cleaner per-episode data at no performance
  cost; also fixes silent pellet-pool drift.
- Pure-mirror selfplay from scratch overfits to the mirror ecology;
  hybrid worlds (mirrors + bots) transfer to vs-bots evaluation.
- Env hot loops: pellet scans dominate unless the active-pellet list is
  maintained; segment queries need a spatial grid once agents exceed a
  handful. Both are in place (see slither.h).
