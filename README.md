<div align="center">

# Humanoid Civilization

**A town where behaviour is learned, not scripted.**

Multi-agent reinforcement learning agents live whole lives: jobs with shifts, lunch at the canteen, families, school, theft and gossip.<br>
Their only reward is happiness. Watch the 3D replays at each stage of training, or step into a live town in your browser.

[**Watch the replays →**](https://neomorrison.github.io/humanoid-civilization/) &nbsp;·&nbsp; [Live sandbox](https://neomorrison.github.io/humanoid-civilization/?live=1) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [Run locally](#run-locally) &nbsp;·&nbsp; [Roadmap](ROADMAP.md)

[![Live replays](https://img.shields.io/badge/demo-live-2ea44f?style=flat-square)](https://neomorrison.github.io/humanoid-civilization/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/Python-3-3776ab?style=flat-square&logo=python&logoColor=white)
![JAX](https://img.shields.io/badge/JAX-MAPPO-a8b9cc?style=flat-square)
![three.js](https://img.shields.io/badge/three.js-viewer-000?style=flat-square&logo=threedotjs&logoColor=white)
[![Stars](https://img.shields.io/github/stars/neomorrison/humanoid-civilization?style=flat-square)](https://github.com/neomorrison/humanoid-civilization/stargazers)

<br>

<a href="https://neomorrison.github.io/humanoid-civilization/"><img src="docs/screenshot.jpg" alt="Town Life 3D viewer: the town map, the people list and the training stage picker" width="100%"></a>

</div>

## Why

Most social simulations hard-code what people do: a schedule, a job, a rule for when to steal. Here nothing happens to anyone's money, goods or relationships unless someone chose it. Agents get a body to keep fed and rested, a town, and a reward for being happy. Routines, families, work habits and crime have to emerge from training, and the replays show how they change as training goes on.

The long-term direction is agents that invent their own skills, communication and culture, then live in physical bodies. See the [roadmap](ROADMAP.md).

## Features

- **Three playable versions.** v1 Economy (a few jobs; everyone learned to steal), v2 Society (whole lives, families, three foods, reputation) and v3 Town Life (hours and seasons, sleep, shifts, canteen, shop, houses, school).
- **Happiness as the only reward.** Fed, rested, healthy, with company, a partner, thriving children, the regard of others and a little savings, minus grief.
- **Choices, not systems.** Gifts, sales at your own price, theft, gossip, shunning, courtship, volunteering as police and arrests are all actions someone takes. The fixed rules that remain (wages, shift and docking terms, shop prices) are listed in the config as the next things to hand over to agents.
- **3D replays per training stage.** A three.js viewer shows the town at each checkpoint, so you can watch behaviour form.
- **A live sandbox in the browser.** The simulator and trained policy run client-side with Pyodide in a Web Worker. Remove someone, add a newcomer or a harm-seeker, or change a rule mid-life.
- **Honest measurement.** Metrics for routine, work, family, inequality, justice and wellbeing on any replay, plus ablations that switch one ingredient off and compare across seeds.

## How it works

**Shared-actor MAPPO.** `civ/mappo.py` is multi-agent PPO in JAX with one actor network shared by every agent (role is an input), so the worker, the farmer and the police officer are the same species with different jobs. The critic sees the whole town (centralised training, decentralised execution); each policy only uses its own observation. `civ/mappo_rnn.py` adds recurrent policies whose memory lasts a lifetime.

**Town Life (v3).** One step is an hour and each day is a season. People need three kinds of food, sleep (best in their own bed at night) and money. Jobs pay per hour present on shift and dock pay per hour missing outside the lunch break. Everything else (lunch, groceries, family dinners, courtship, children, school) is a choice. Details in [DESIGN.md](DESIGN.md).

**Warm start.** Checkpoints store the names of what agents sense and do (`civ/warmstart.py`), so adding an input or an action keeps everything already learned instead of starting over.

**Framework-free inference.** `civ/numpy_policy.py` runs trained policies with numpy only. That is what lets the replay recorder, the sandbox and the browser version share one policy file without JAX.

**Wild (in development).** A JAX world with bodies to keep in balance, materials instead of recipes, and primitive actions only. Its v3 design moves to raw senses (a small retina, smell, taste, touch, pain, hearing) so agents must learn what things are. It also defines behavioural tests for signs of feeling, borrowed from animal-sentience research, with a written commitment: if agents show them, harm-seeking agents and painful interventions are removed from the tools. See [docs/WILD.md](docs/WILD.md).

| Version | World | What is learned |
| --- | --- | --- |
| v1 Economy | warehouse, farmer, police | a policy choosing among a few jobs |
| v2 Society | whole lives, families, three foods, reputation | high-level intentions, happiness as reward |
| **v3 Town Life** | hours and seasons, sleep, shifts, canteen, shop, houses, school | daily routines, families, crime |
| Wild | bodies to keep in balance, materials, hidden recipes | primitive actions only; inner values evolve |

## Run locally

```bash
git clone https://github.com/neomorrison/humanoid-civilization.git
cd humanoid-civilization
pip install -r requirements.txt
python scripts/train_town.py --minutes 600 --out runs/town     # train and record replays
```

```bash
python -m civ.metrics runs/town/replays/replay_it00350.json    # score a replay
python scripts/ablate_town.py --base runs/town/checkpoint.pkl  # switch ingredients off, compare
python scripts/train_evil.py --town runs/town/policy.npz       # a newcomer who only wants harm
python scripts/build_site.py --run runs/town --v2 runs/society --v1 runs/economy --out site
```

Wild runs on an NVIDIA GPU through JAX (Linux or WSL2). Setup and long-run scripts are in [docs/GPU.md](docs/GPU.md).

## Project structure

```
civ/
  town.py, record_town.py   Town Life (v3) and its hourly replays
  sandbox.py                live interventions on a running town (also runs in the browser)
  numpy_policy.py           trained policies with numpy only
  metrics.py                behaviour metrics
  mappo.py, mappo_rnn.py    multi-agent PPO (feed-forward and recurrent), warm start
  wild.py, ppo_wild.py      Wild: JAX world and all-JAX PPO (in development)
  society.py, economy.py    v2 Society, v1 Economy
scripts/                    training, ablations, site building, scripted baselines, GPU runs
viewer3d/                   3D viewers published to GitHub Pages
docs/                       replay format, Wild design, GPU guide
```

## Contributing

Ideas and pull requests are welcome. Good first additions: new metrics for `civ/metrics.py`, an ablation for a rule that isn't covered yet (prices, seasons, school), moving one of Town Life's fixed rules into an agent choice, or porting the Town Life step to JAX so many towns run in parallel (Phase 2 of the [roadmap](ROADMAP.md)). Open an issue first for anything large.

If Humanoid Civilization saved you an afternoon, a ⭐ helps other people find it.

## License

[MIT](LICENSE). 3D models in the viewer are credited in [viewer3d/CREDITS.md](viewer3d/CREDITS.md).
