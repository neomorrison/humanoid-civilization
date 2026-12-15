# First World: environment spec

Goal: beings that come to communicate, invent, explore, fight and maybe leave their world, because of the
conditions they live in. Nobody tells them to and nothing scores them for it.

## Rules of the project
1. **No reward or fitness function.** Beings eat, tire, age, die and have children. That is the only filter.
2. **Force the problem, never the solution.** Every pressure needs several workable answers.
3. **No behaviour names in the code.** No "tribe", "war", "trade", "language", "space".
4. **No tool names in the code.** Only materials, actions and laws. No recipes.
5. **No language model in their heads.** Small brains that evolve and also learn during life.
6. **Prove a pressure works before adding the next.** Scripted beings first, evolution second.

## Design principles (pass 1, under discussion)
A harsh world makes survivors. A generative world makes cultures. It needs:
1. **Depth:** far more to discover than survival requires.
2. **Unevenness:** every place has something and lacks something.
3. **Memory:** paths, ruins, bodies and marks stay.
4. **Rhythm:** days, seasons and rare events.
5. **Mystery:** things they can see but not reach or explain.
6. **Slack:** safe, fed hours with nothing to do.
7. **Other minds:** rivals who adapt are a challenge that never runs out.
8. **Consequence:** they change the land and must live with it.

Status: settings in Part 1 come from scripted beings. Evolved populations collapsed in every world that needed
cooperation (`b_evolve.txt`, `g_evolve.txt`), so no signals have evolved yet.

## Design pass 2: lessons from the real record
**Start:** early-human-like beings. Hands, voices, faces, attachment, imitation, play. No knowledge, words, tools or customs.

### Brains must be paid for
- Brain size is inherited. Every unit burns energy all day, used or not. Real figure: about 2% of body weight,
  15 to 20% of resting energy.
- Ways to pay: richer food, more food per hour, less gut, less muscle, more fat as a buffer, slower breeding.
  The world does not say which. (Humans burn about 400 kcal/day more than chimps at equal size, so "earn more"
  mattered, not only "save elsewhere". The gut trade-off alone is disputed.)
- Bigger brains also mean helpless babies and long childhoods.
- **The koala exit stays open.** One region has dull, steady, low-energy food that rewards small brains and slow
  lives. If intelligence cannot lose, it was not selected, it was decreed.

### Changing form
- Inherited sliders: size, limb length, strength, gut, brain, fat, fur, sight, hearing, voice range, diet,
  childhood length. No new limbs or body plans.
- All animals use the same sliders from different starting points: grazers, predators, a rival human-like line.
- New species are never declared. Groups split when separated long enough to stop choosing or being able to breed.

### Missing pieces found in the record
1. **Unstable climate:** long calm spells, then spells of wild swings. Rewards flexible over specialised.
2. **Doors that open and close:** falling water exposes land bridges, ice and desert shut them. Groups part, change,
   meet again as strangers.
3. **Babies too costly for one parent:** makes helpers, grandparents and lasting bonds worth having.
4. **Wild fire:** lightning and burning ground exist first. Fire is found and kept before it is made.
5. **Night:** dark, cold, dangerous, and unsuited to gathering. Hours together with little to do.
6. **Living things that respond:** prey that grow wary, predators that learn, plants and animals that change
   when kept.
7. **Disease:** spreads with crowding and contact. Invisible cause.
8. **Storable food:** grain-like plants that keep. Enables wealth, theft, rank, guarding.
9. **Fragile knowledge:** skills die with their holders. Small cut-off groups may lose them (debated).
10. **Dense buried energy:** rare fuels far beyond wood. Without it no heavy industry, so probably no way out.
11. **Two clocks:** genes change slowly, culture fast. The way out must come from culture.
12. **Luck:** run many worlds. One world is an anecdote.

### Expectation
Homo sapiens is about 300,000 years old, farming about 12,000, spaceflight under 100. Long quiet stretches are
realistic, not failure. Foraging Agta people have about a third of daylight free; more farming meant less.

## Design pass 2b: difference, harm and justice
**No "evil" value exists anywhere in the code.** Beings differ, some differences lead to harm, and the others decide
what to make of it.

### Where differences come from
| Source | In the world |
|---|---|
| Genes | Inherited mix of two parents plus mutation |
| Womb | Mother's hunger, injury, illness and fear while pregnant shift the child's traits |
| Upbringing | Care, neglect, violence and example during childhood set how feelings develop |
| Life | Famine, loss, injury, betrayal, good luck |
| Chance | Development is noisy: same genes and home still give different beings |

These multiply rather than add: a fearless child may become a protector in one home and a raider in another.

### What varies
Pull of others' distress, attachment, fear, anger, patience, risk taking, want for rank, play, memory, learning
speed, senses, strength, body form. Extremes are rare. Most traits cut both ways. Disability is variation in body
or mind, never linked to harmfulness; whether a being is carried, sidelined or finds a role is up to its group.

### What must be physically possible
- **Harm:** hit, steal, poison, abandon, kill.
- **Deceive:** signal falsely, hide food, act when unseen.
- **Know who did it:** recognise individuals, remember, see or miss the act.
- **Pass it on:** tell others, truthfully or not.
- **Respond:** avoid, refuse to share, drive out, attack, forgive. Responding costs effort and risk.

Being driven out must really hurt (hunger, cold, predators, loneliness), or exile means nothing.
Never provided: laws, judges, guilt, a "crime" event.

### Why it belongs
In the probes, freeloaders who could not be recognised or refused took over nearly every survivable world. Nobody
had a way to respond. That is the missing half of cooperation.

### Watch for
Exploiters do best while rare. Punishers pay while others enjoy the safety. Groups may punish the wrong one, or the
merely different, including the inventor. We log who harmed whom; only they decide what is wrong.

### Exile is hard, not final
Outcast thinkers existed all through history and some of their ideas won anyway. So being cast out must never be a
built-in death sentence:
- One being alone can survive for a while in good land, at real risk.
- Outcasts can join other groups, or found their own.
- Objects, marks and places outlive their maker. An idea can be found, copied or revived later by strangers.
- Groups can change their minds, and one friend inside is enough to carry an idea.
- We can see what history cannot: the log keeps every discovery that died with its maker.

## Part 1: conditions that make communication worth it

| Rule | Setting in the test world | Evidence |
|---|---|---|
| Some food must need more hands than chance brings together | 6 beings at one patch; 3 was too few on crowded land | `results/a_pay.txt` |
| Land must be thinly populated | Crowded: groups form by accident and talking is worthless. Too empty: everyone dies | `results/d_crowding.txt` |
| Silence must be survivable | 70% of patches can be eaten alone. With 0%, evolving beings starved before signals appeared | `results/b_evolve.txt`, `d2_middle.txt` |
| The call must help the caller | Announcing all food loses to freeloaders everywhere. Calling only when more hands are needed survives | `results/f_help.txt` |
| Land split into valleys, rare movement between them | Let calling spread from 10% of beings about half the time; open land almost never did | `results/f_help.txt` |
| Sight short, hearing long | Sight 5, hearing 40. With sight 20 callers lost even to the deaf | `results/a_pay.txt` |
| Bodies make noise by accident | Eating is audible. A free cue that others can learn to use before anyone "speaks" | Bernard et al. 2023; untested here |

Not tested yet, required before we call anything a language:
- **Learning during life.** Evolution alone gives fixed calls, like a bird's alarm. Words need learning.
- **A world that changes at a medium pace.** Example: which plants are poisonous shifts every few
  generations. Slower and genes handle it; faster and parents' knowledge is stale. Published models find
  learning from others wins in the middle.
- **Long childhood beside parents**, so knowledge passes on.
- **Many things worth saying**, so combining sounds beats having one call for each.

### Is it really communication?
Replay the evolved beings three ways: normal, deafened, and with voices swapped between individuals (same
places, wrong message). Only a loss in the swapped run shows that the *message* matters. Also keep one world
that could never hear.

## Part 2: laws that allow invention
**Materials** are numbers: weight, stiffness, springiness, toughness, edge when broken, burn energy, heat
tolerance, stickiness. Generated per world, so nothing matches Earth by name.

**Actions:** grab, hit, bend, tie, stack, heat, throw.

**Laws**
1. Damage rises with speed and weight, and with how small the contact edge is.
2. Bent things store energy and return it on release, or snap past their limit.
3. Joined things act as one object, as strong as the weakest joint.
4. Heat changes a material's numbers; some materials release more heat.
5. Trapped energy leaves through the weakest side and pushes back.
6. Matter and energy are conserved. Food grows from soil and light; nothing appears from nothing.

Plus one or two laws Earth does not have (examples: a mineral that gets lighter when heated, a crystal that
stores a hit). Their way off the world may then not be a rocket.

**Bodies** are weak and slow on purpose: limited arm speed and strength are what make tools worth having.

### Acceptance tests
- Random tinkering gives something useful now and then.
- A crude version already helps, and better versions help more.
- A scripted being can leave the world using only legal actions. It is then removed.
- At least some useful objects are ones we did not plan.
- The detailed bow check (`probes/bow_physics.py`: 54 m/s from a springy rod and cord, 20 m/s bare arm,
  brittle materials snap) and the simple laws agree on which builds work.

## Part 3: bodies, mates and free time
**Overeating costs the body.** Extra food becomes fat. A little is insurance against famine. A lot makes a being
heavier, slower, quicker to tire and easier to catch. No rule says "do not overeat".

**Mate choice.** Two parents, and either can refuse. Beings can see size, speed, injuries and skill in others.
Which of those they find attractive is inherited and can shift by copying others. We never write "fit is
attractive": where fat slows you down, choosers of fit mates should have more surviving children. In a
famine-prone valley, the taste may go the other way.

**Innate play.** Every being is born with a want for novelty and fun, the way hunger is built in. It rises when fed,
rested and safe, and fades under threat. It is wanted for itself, and nothing pays for it. Any skill gained is
a side effect. The strength varies by birth, with a minimum above zero so lean times cannot breed it out. We
never define what counts as fun: chasing, making noise, stacking, decorating and wandering are all open.

**Time to spare.** A good meal lasts, childhood is long and children are few, so extra food turns into free
time instead of more mouths. Measure: share of the day spent on neither food, rest nor danger.

## Part 4: hardships still missing
Predators, rival groups, injury, disease, weather and seasons, uneven resources, and the death of individuals
others remember and were attached to. Bodies remain after death.

## Build order
1. Communication world: Part 1 settings, evolution, live viewer.
2. Learning during life, childhood, medium-pace change, remembering individuals.
3. Fat, two parents, mate choice, innate play, free time.
4. Rivals, predators, injury.
5. Materials, actions and laws, with the acceptance tests.
6. Seasons, disasters, terrain, larger land.
7. The way out: a visible moon with useful material falling from it. Only after 1 to 6 hold.

## Added while building (2026-12-14)

### One scale
One cell is 20 metres, heights are metres, the world is 6.4 km across and ends in sea on every side. A person is 1.7 m.
Slopes slow and tire a climber, more so a heavy one, and past about 48 degrees nothing can walk.

### Water
Water has depth. Wading slows you. Out of your depth you swim: slow, tiring, and once exhausted you drown. Wet bodies lose
warmth, and wet fur works half as well. Rested animals will swim a river but not a sea. So a river is a real border, and
crossing dry, or carrying something across, is a real problem.

### Hands, not items
There is no list of things that can be made, and no item has a name in the code (`audit/rules.py` fails if one appears).
There are pieces of matter with size, edge, wetness, heat and joints, and physical acts: pick up, strike, cut, bend, twist,
press, wet, drape, tie, heat, dig, pile, tread. What a result is good for is worked out from its numbers:
- anything thin and limp against the skin keeps warmth in, less so when wet
- anything hollow holds water for as long as its walls do not leak or melt
- anything hard with a fine broken edge cuts
- anything tough and thick takes the sting out of a blow
- anything stiff and long enough spans a gap

### Ground
Worked ground becomes half-metre blocks. A block stands if something holds it from below or if its material can reach back
to such a block. Dry packed dirt reaches about one block, soaked dirt none, mud with stalks several, a log most of a room.
A plain dirt roof falls on whoever is under it; a reinforced one holds. Nobody wrote a rule about roofs.

### Needs that could lead somewhere
| Hardship | What in the world could ease it |
|---|---|
| Cold, worse when wet | limp warm matter on the skin, fire, a roof, walls against wind |
| Water far from food | hollows that do not leak, lined pits, living near rivers |
| Two hands | hollow or limp things that hold other things |
| Tough raw food | heat, cutting, pounding |
| Predators | staying together, hard or pointed matter, walls, fire |
| Rivers and sea | matter that floats, spans |
