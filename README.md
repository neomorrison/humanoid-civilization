# First World

A world built to find out whether beings can come to talk, explore, fight, invent and help each other because of where they live, and not because anyone told them to.

There is no language model, no reward and no recipe in it. There is land, weather, living matter, bodies and hands.

## See it

```
pip install numpy scipy numba
python view/server.py
```

Open http://127.0.0.1:8850. Click anyone to follow them.

## What exists

- **Land.** A 6.4 km continent with mountains, rivers that follow gravity, a dry east behind the ridge, and an island whose causeway dries out only in cold ages.
- **Climate.** Seasons and days, with long calm ages broken by wild ones. Sea level follows the ice.
- **Life.** Seven kinds of plants and six kinds of animals, two of them people, all on one shared stock of living matter. Only light comes from outside.
- **Bodies.** Every animal has the same kind of body with different inherited settings: size, gut, brain, fur, fear, care, play and more. Brains are expensive. Children differ by genes, by the womb and by chance.
- **Water.** Wading, swimming, drowning, and getting cold when wet.
- **Matter.** Sixteen materials described only by numbers, and physical acts for hands. Two of its laws do not exist on Earth.
- **Ground.** It can be dug, piled, trodden and roofed. Dirt caves in. Mud with stalks in it holds.

## What does not exist yet

Minds. Every animal runs on the same fixed instincts for now. Playing beings handle the things around them at random, but they do not learn from it. Nobody here can talk, plan or invent yet.

## Checks

| Script | Question |
|---|---|
| `audit/rules.py` | Does the world break any of its own promises? |
| `audit/hands.py` | Do digging, roofing and blind fumbling behave? |
| `audit/worlds.py 18 1 2 3` | Do all kinds last together in different worlds? |
| `audit/lone.py` | Can each kind live here at all? |
| `audit/last_days.py` | What were they doing before they died? |

The design is in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md), and what went wrong along the way is in [docs/AUDIT.md](docs/AUDIT.md).

This repository used to hold Town Life, a different experiment. It is kept at the tag `town-life-v3`.
