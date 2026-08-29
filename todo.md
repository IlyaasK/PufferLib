# Slither — work status (2026-08-28)

Training checkpoints pushed with commit 2bc74d4a (543 bins, ~841M).

## Web showcase
- [x] Touch controls + web build (90 steps/sec, PLATFORM_WEB)
- [x] Per-env web shell (web_shell.html) + slither_web.ini
- [x] Push touch build to GitHub Pages (ilyaask.github.io/slither)
- [ ] Adapt web viewport to actual canvas size (phone CSS size, not 1920x1080)
- [ ] Rebuild WASM after viewport fix
- [ ] Verify mobile and desktop rendering

## Training
- [x] Diagnose solo exit-1 crash — stale binary predating the reward rework;
      rebuilt puffer_slither from current slither.h
- [x] Retrain launched with updated rewards (solo vs scripted bots,
      num_agents=1, num_bots=15, num_food=80), total_timesteps =
      107374182400 (100B), checkpoint_interval=100 epochs (~52M steps);
      stop manually when it stops learning
- [ ] After plateau: Phase 2 selfplay fine-tune seeded from phase-1 checkpoint

## Notes
- Reward rework committed: killer-only credit (KILL_REWARD 8 + 0.2/seg),
  wall death -8, food respawn after 60 ticks, no idle reward.
- run_train now loads base.load_model_path (src/pufferl.cu).
- Retrain run: pid 6476 (`slither_solo` hub process, persistent), fresh
  checkpoints in checkpoints/slither/<new-run-id>/.
