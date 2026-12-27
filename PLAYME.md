# Play this Project — Quick Start

Welcome! This repository contains a Super Mario Bros research and playground environment. This `PLAYME.md` is a short, friendly guide for someone who just wants to play the game or try the human-run demo.

**Quick start (Windows)**

Prerequisites:

- Python 3.9+ (recommended). A virtual environment is highly recommended.
- The repository `requirements.txt` has the Python dependencies.

1. Open a terminal in the repository root.
2. Create and activate a virtual environment (PowerShell example):

```powershell
python -m venv .venv
& .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Run the human-play demo (this launches the in-game renderer):

```powershell
python mario_rl_env/run_human.py
```

This opens the level selector, with a preview of each map: move with the arrows, tick levels with Space, and press Enter to play (the mouse works too, here and in every menu), or press `I` for the infinite run (it needs the world generation API running). To skip it, use `--levels 1-1 4-2` or `--domain overworld`. Results are saved in `history/`.

The infinite run starts with a warm-up arena while its world is generated: chain kills for a bigger combo and collect coins and mushrooms to start the match with more time. If Mario ends the warm-up big, he starts the match big. Dying restarts the same world, so the difficulty only changes through the red and blue pipes.

Controls and configuration

- Move with the arrows or A/D, jump with Z or Space, run with X or Shift, crouch and enter pipes with Down or S, quit with Q or Esc.
- `F3` shows or hides the debug data (position, speed, reward, world generation).
- For the exact key mappings, see [mario_rl_env/run_human.py](mario_rl_env/run_human.py#L1).
- If rendering is headless or fails, try disabling the renderer flags in the same script or run the agent demos instead.

Want to try an agent instead of playing?

- Run the tabular Q-learning demo or training pipeline via `main.py` or the agent runner scripts. Example (simple run):

```powershell
& .venv\Scripts\python.exe main.py
```

Or run the agent runner directly:

```powershell
python mario_rl_env/run_agent.py
```

Files to look at next

- `main.py` — high-level pipeline for generation, validation and agent runs.
- `mario_rl_env/run_human.py` — human-play entry point and renderer glue.
- `mario_rl_env/run_agent.py` — agent runner for training/evaluation.
- `world_generation/` — generation, Map-Elites, and solvability routines.


Contributing and experiments

- This project supports research workflows (generation → validation → training). If you want to modify reward balancing or generation parameters, check `main.py` and `world_generation/`.
- For reproducible experiments, store agent runs in `checkpoints/`; `history/` is only for human play.

Music credits

- Infinite run warm-up: music by [RCCrawlersfourlife](https://pixabay.com/users/rccrawlersfourlife-32384387/?utm_source=link-attribution&utm_medium=referral&utm_campaign=music&utm_content=131248) from [Pixabay](https://pixabay.com//?utm_source=link-attribution&utm_medium=referral&utm_campaign=music&utm_content=131248) (`rccrawlersfourlife-mario-type-beat-131248.mp3`).
- Gameplay: music by [MPC.](https://pixabay.com/users/howling_hound_music-39347795/?utm_source=link-attribution&utm_medium=referral&utm_campaign=music&utm_content=187380) from [Pixabay](https://pixabay.com//?utm_source=link-attribution&utm_medium=referral&utm_campaign=music&utm_content=187380) (`howling_hound_music-retro-egyptian-theme-187380.mp3`).

The original attribution text is in [mario_rl_env/music/rights.txt](mario_rl_env/music/rights.txt).

Have fun!
