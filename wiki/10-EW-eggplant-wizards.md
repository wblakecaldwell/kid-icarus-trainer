# Eggplant Wizards: what we showed by experiment, and how

Source keys are defined in [sources.md](sources.md). These are game facts,
which are foundation material. Everything on this page was found on our own
ROM on 2026-10-13, in the first fortress, in a made-up room. Nothing here
comes from a guide or from memory of the game.

Each entry says how far to trust it:

- **Shown** means the running game was watched doing it, by a script anyone
  can run again. Its source is LOCAL-PROBE-20261013.
- **Read** means it was read in the game's code and not tried in the running
  game. Its source is LOCAL-CODE-20261013 alone. A reading can be wrong.
- **Read, then shown** means both: the code said it, and the game then did it.

The shorter entries [KI-65 to KI-70](08-KI-kid-icarus-notes.md) on the Kid
Icarus page cover the same ground and were written first. This page is the
fuller record. If the two ever disagree, this page is the later one.

## How it was done

This documents the Eggplant Wizard's exact throw behavior from the ROM in three steps.

**1. A room to watch him in.** Eggplant Wizards live in the fortresses. The
gym's wizard room ([experiment log](../experiments/log.md), run 43) puts one
wizard on a flat floor in the first fortress: the game is started in its third
stage with an exit door written in beside Pit, he walks through it, and the
fortress's list of rooms is pointed at a room of ours. The game's code for the
wizard is not changed. Two things about the room are ours and not the game's:
the second wizard the game puts in is taken out, and the first is stood in the
middle of the floor.

**2. Reading the code.** The game's code for the first fortress was taken
apart with a small disassembler written for the purpose and not kept. The ROM
was read where it sits, outside the repository; nothing from it was copied in.
The wizard's routine was found by searching the code for writes to the memory
byte that had been seen to change when Pit became an eggplant, and working
outwards from there to the eggplant's routine and the wizard's own. The rules
were written down from that reading before the game was run again.

**3. Checking the rules against the running game.** A probe script,
`experiments/probes/probe_eggplant_wizard.py`, builds the room and lets the
game run for 3,000 frames (50 seconds). It does not read the ROM. On every
frame it reads the wizard's and the eggplant's bytes of memory before and
after, works out from the rules what the eggplant's place and speed should be
after the frame, and counts the frames on which the game agreed. So that every
eggplant flies its whole path, Pit is kept from harm for this part by holding
his "flashing after a hit" counter up, which is a change to the game made only
in the probe. Two shorter parts follow: the wizard held close to Pit by a
wall, to see how fast he can throw; and Pit left alone until he is cursed,
then made to press shoot, to see what the curse does.

To run it again, from the repository root; no seed, every input is fixed, and
two runs gave the same output:

```sh
venv/bin/python -m experiments.fake_levels.wizard_room /some/folder
venv/bin/python -m experiments.probes.probe_eggplant_wizard
```

## Throwing

| Id | Entry | Source | Checkable |
| --- | --- | --- | --- |
| EW-01 | Read, then shown. A wizard owns one eggplant. On any frame on which it is not in flight and the wizard is up and walking, it is thrown. There is no timer and no wait. In 28 throws over 3,000 frames, each came exactly one frame after the eggplant before it had gone. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-02 | Shown. How often he throws therefore depends on how long each eggplant lasts. With Pit standing at the left door and the wizard walking the floor, throws came 28 to 154 frames apart, about half a second to two and a half. With the wizard held 8 pixels left of Pit, 48 pixels from the right side of the screen, he threw every 42 frames for as long as it was watched. | LOCAL-PROBE-20261013 | Yes |
| EW-03 | Read, then shown. The eggplant starts 16 pixels above the wizard, within a pixel of his place across. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-04 | Read, then shown. It goes sideways 1 pixel a frame, towards the side Pit is on at the moment it is thrown, and does not turn if Pit moves. All 28 throws watched went towards Pit's side. Pit stood to the left for all of them; a throw to the right was seen only in the part with the wizard held by the wall. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-05 | Read, then shown. There are two throws, high and low. The high one peaked 81 to 84 pixels above where it started, the low one 27 to 30. Of 28 throws, 10 were high and 18 low. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-06 | Read. Which throw it is comes from one bit of the game's random number at the moment of the throw. The probe did not check which bit went with which throw. | LOCAL-CODE-20261013 | Yes |
| EW-07 | Read, then shown. After its peak the eggplant falls, speeding up to 4 pixels a frame, and keeps that speed. Floors and walls do not stop it or turn it. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-08 | Read, then shown. The eggplant is gone when it is within 16 pixels of the bottom of the screen, within 8 of the right side, past the left side, or touching Pit. Every flight watched ended at the bottom or a side. A high throw that left by the bottom was in flight 153 frames, a low one 138; ones that left by a side, as few as 27. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-09 | Shown. The rules of EW-03, EW-04, EW-05, EW-07 and EW-08, written as code, gave the eggplant's place across, place down and speed exactly on 2,944 of 2,945 frames in flight. On the one frame that differed, its place down was off; it was not looked into. | LOCAL-PROBE-20261013 | Yes |

## The curse

| Id | Entry | Source | Checkable |
| --- | --- | --- | --- |
| EW-10 | Read, then shown. An eggplant that touches Pit sets the byte at 0x006F from 0 to 1, and from then on he is drawn as an eggplant with legs. Left alone at the left door, Pit was cursed on frame 109. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-11 | Read, then shown in part. While Pit is flashing after any hit (the byte at 0x0728 is not 0) an eggplant does not touch him. Shown: with that byte held up, no eggplant in 3,000 frames cursed him. Also seen in log run 43: walking into the wizard, which hurts him and starts the flashing, got him across the room uncursed. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-12 | Read, then shown. A cursed Pit cannot shoot. The code skips his shooting while 0x006F is not 0. Pressing shoot for 40 frames made an arrow as himself and none when cursed. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-13 | Read. The curse is lifted, 0x006F back to 0, in a room of kind 0x15 on the fortress's map, taken to be the hospital. Not tried. | LOCAL-CODE-20261013 | Yes |
| EW-14 | Shown once, not measured. Being cursed took 2 health in log run 43 (6 to 4). Whether that is always so is not known. | LOCAL-PROBE-20261013 | Yes |

## The wizard himself

| Id | Entry | Source | Checkable |
| --- | --- | --- | --- |
| EW-15 | Read, then shown. He walks 1 pixel every 4 frames. In 2,999 frames he moved 722 pixels, never more than 1 in a frame. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-16 | Read, then shown in part. He turns round at a wall, where the floor ends, within 8 pixels of the left of the screen and within 16 of the right. Shown: on a floor with a wall at each end he went from 13 to 241 across and turned 3 times. Turning at the end of a floor was read and not tried. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| EW-17 | Read. Where Pit is makes no difference to his walking: the code that moves him does not look at Pit. Only the direction of a throw does. | LOCAL-CODE-20261013 | Yes |
| EW-18 | Read. A wizard has 10 health in the game's table of enemies. Not tried: how many arrows that is, or what killing him does. | LOCAL-CODE-20261013 | Yes |
| EW-19 | Read. The game's code for wizards works on two of them in a room and no more, each with its own eggplant. | LOCAL-CODE-20261013 | Yes |
| EW-20 | Shown. The game's own routines for a wizard and for his eggplant, called for four wizards a frame where the game calls them for two, ran four wizards in one room, each walking and throwing by the rules above, for the 15 seconds watched. This is a room the game itself never makes. How it is done is in `experiments/fake_levels/wizard_room.py`, at `begin_four`; log run 45. | LOCAL-PROBE-20261013 | Yes |

## What this does not cover

- The frame-by-frame check was of one wizard in one room of one fortress. Four
  together were watched and filmed (EW-20) but not checked frame by frame, and
  the other two fortresses were not looked at.
- The first video of the wizard room showed him at his slowest, because Pit
  began far from him and every eggplant flew its whole path.
- Identification of the Eggplant Wizard sprite and curse byte at 0x006F comes
  from frame inspection and RAM probing.
