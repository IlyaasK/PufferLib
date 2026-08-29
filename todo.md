# Slither — work status (2026-08-28)

Pushed with commit 9e63da8c and later commits. Training checkpoints pushed to
`checkpoints/slither/` (543 bins, ~841M).

## Web showcase
- [x] Touch controls + web build (90 steps/sec, PLATFORM_WEB)
- [x] Per-env web shell (web_shell.html) + slither_web.ini
- [x] Push touch build to GitHub Pages (ilyaask.github.io/slither)
- [ ] Adapt web viewport to actual canvas size (phone CSS size, not 1920x1080)
- [ ] Rebuild WASM after viewport fix
- [ ] Verify mobile and desktop rendering

## Training
- [ ] Diagnose solo exit-1 crash (solo run died at ~201.9M steps / epoch 385;
      no visible error in hub log tail — last checkpoint 157.3M)
- [ ] Retrain with updated rewards (solo vs scripted bots, num_agents=1,
      num_bots=15, num_food=80), total_timesteps = 107374182400 (100B) so it
      never auto-ends; checkpoint periodically; stop manually when it stops
      learning
- [ ] After plateau: Phase 2 selfplay fine-tune seeded from phase-1 checkpoint

## Notes
- Reward rework committed: killer-only credit (KILL_REWARD 8 + 0.2/seg),
  wall death -8, food respawn after 60 ticks, no idle reward.
- run_train now loads base.load_model_path (src/pufferl.cu).
- Failed solo runs kept checkpoints in checkpoints/slither/<run_id>/.
