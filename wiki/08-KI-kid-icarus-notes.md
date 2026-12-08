# Kid Icarus notes that bear on the learning approach

Source keys are defined in [sources.md](sources.md). These are game facts,
which are foundation material. They are recorded here because they shape which
learning methods fit. None has been checked against our ROM unless its source
is a local check, and none should feed a rule until it has been. The entries
checked on our ROM are KI-40 onward.

## Memory

| Id | Entry | Source | Checkable |
| --- | --- | --- | --- |
| KI-01 | A community RAM map lists health at 0x00A6, score at 0x0131-0x0133, strength level at 0x0152, hearts (currency) at 0x014A-0x014B, health containers at 0x00AA, boss health at 0x006B and invincibility frames at 0x0728, among about 30 entries. | DC-KI-RAM | Yes |
| KI-02 | Stable-Retro's bundled integration reads health at address 166 and a three-byte score at address 305. In hexadecimal these are 0xA6 and 0x131, matching KI-01. | LOCAL-RETRO-KI | Yes |
| KI-03 | The RAM map has an entry at 0x0130 for the stage number within vertical levels, and lists no address for the player's position, the current world, the current room in a fortress, or scroll position. | DC-KI-RAM | Yes |
| KI-04 | The RAM map notes values the game checks at the end: health containers, strength level, weapons and hearts. These decide which ending is shown. | DC-KI-RAM, KI-STRUCT | Yes |
| KI-05 | Our ROM's header declares 8 program banks of 16 KB, no graphics ROM, and mapper 1. | LOCAL-ROM-HDR | Yes |
| KI-06 | The RAM map lists hammers at 0x014F, feathers at 0x0150 and an eggplant-status flag at 0x006F. | DC-KI-RAM | Yes |
| KI-07 | One packet's RAM table describes 0x0130 as a vertical scroll height counter and 0x0150 as the hammer count, and builds its suggested progress reward on the first. Both differ from KI-03 and KI-06, and no source was given. | UNVERIFIED-NOTES | Yes |

## Structure

| Id | Entry | Source | Checkable |
| --- | --- | --- | --- |
| KI-10 | The game has three worlds of four stages, each ending in a fortress, then a final stage against the last boss, Medusa. Secondary sources describe the count differently. | KI-STRUCT, TAS-6876 | Yes |
| KI-11 | Worlds 1 and 3 scroll upward only, and falling below the screen kills the player. World 2 scrolls sideways. | KI-STRUCT, UNVERIFIED-NOTES | Yes |
| KI-12 | Each fortress is a maze of single-screen rooms with a boss to find. The mazes are reported as 32, 40 and 48 rooms. | KI-STRUCT | Yes |
| KI-13 | The game has five endings depending on the player's upgrades, and uses passwords to resume. | KI-STRUCT | Yes |
| KI-14 | Strength upgrades depend on score earned within a stage, and points are tallied at the end of a stage, which takes time. | TAS-6876 | Proxy |

## Known fast play

| Id | Entry | Source | Checkable |
| --- | --- | --- | --- |
| KI-20 | The fastest tool-assisted run found finishes in 19:26.41, which is 70,100 frames, made in FCEUX 2.2.3 on the USA ROM. Its input file is downloadable in FM2 format. | TAS-6876 | Yes |
| KI-21 | The run uses wall clips in all three fortresses, a door touched from the wrong side to skip rooms, and a screen wrap. An earlier run skipped a fortress boss with a door glitch. | TAS-6876, TAS-4576-4819 | No |
| KI-22 | Ducking resets the arrow cooldown, so alternating shoot and duck fires rapidly. | TAS-6876 | Yes |
| KI-23 | Lava and thorns damage the player only once every 32 frames. Enemy contact pushes the player 4 pixels left and projectiles 4 pixels right. | TAS-6876 | Yes |
| KI-24 | Enemy and platform patterns can be influenced by the player's inputs, and the run does so on purpose. | TAS-6876 | Proxy |
| KI-25 | A human leaderboard snapshot showed a best any% time near 21 minutes; the snapshot's age is unknown. | KI-STRUCT | No |

## Hazards and mechanics reported without a source

| Id | Entry | Source | Checkable |
| --- | --- | --- | --- |
| KI-30 | Jump height is said to depend on how long the jump button is held, so with a 4-frame action step a full jump needs the jump action chosen several times in a row. | UNVERIFIED-NOTES | Yes |
| KI-31 | An enemy's thrown eggplant is said to turn the player into an eggplant that cannot shoot until cured at a hospital room. | UNVERIFIED-NOTES | Yes |
| KI-32 | Some enemies are said to spawn endlessly from fixed points, which a score-based reward would pay an agent to farm. | UNVERIFIED-NOTES | Proxy |
| KI-33 | Doors lead to side rooms (treasure rooms, shops) and return the player to the stage afterwards. | UNVERIFIED-NOTES | Yes |

## Checked on our ROM, 2026-10-11

Direct checks by probe script. Each holds only for what the script did, almost
all of it at the start of stage 1-1. Commands are under "Reproduce the probe
checks" below.

| Id | Entry | Source | Checkable |
| --- | --- | --- | --- |
| KI-40 | From power-on the title screen appears; Start brings a menu offering START and CONTINUE; Start again begins stage 1-1, and the player can be moved about 320 frames later. | LOCAL-PROBE-20261011 | Yes |
| KI-41 | At the start of stage 1-1, health at 0x00A6 is 7, the three score bytes at 0x0131 are zero, the two hearts bytes at 0x014A are zero, and 0x0130 is zero. This agrees with KI-01 and KI-02 for where health and score are kept. | LOCAL-PROBE-20261011 | Yes |
| KI-42 | 0x0014 rises by one every frame and wraps after 255: a frame counter. | LOCAL-PROBE-20261011 | Yes |
| KI-43 | The player's position on the screen is at 0x0723 (across) and 0x0720 (down). Holding Right raises 0x0723 by one pixel a frame; on release the player slides about 8 pixels and stops. During a jump 0x0720 falls by about 27 and returns. No source had listed these (KI-03). | LOCAL-PROBE-20261011 | Yes |
| KI-44 | 0x00FD fell from 238 to 198 as the view rose 40 pixels in stage 1-1. Treating it as the vertical scroll position wrapping at 240, a search measured a climb of 2,585 pixels. The wrap at 240 is our assumption, consistent with the console's screen height. | LOCAL-PROBE-20261011 | Proxy |
| KI-45 | 0x0130 was checked after every 16 frames of every try in that search and never left zero, through a climb of about eleven screens. In stage 1-1 it does not count height, against KI-07. Other stages were not tested. It may be the stage number as KI-03 says; that is unconfirmed, because no stage was cleared. | LOCAL-PROBE-20261011 | Yes |
| KI-46 | Pressing Start during play pauses the game: the number of memory bytes changing over 60 frames falls from 46 to 8. | LOCAL-PROBE-20261011 | Yes |
| KI-47 | Stage 1-1 has doors, and going through one puts the player in a separate single-screen room. This confirms the first half of KI-33; the return to the stage was not checked. | LOCAL-PROBE-20261011 | Yes |
| KI-48 | During the search the low score byte took the values 0, 100, 144 and 200 with the next byte 0 or 1, and the low hearts byte took 0 and 1. Which events caused them was not observed. | LOCAL-PROBE-20261011 | Proxy |
| KI-49 | Waiting 1, 2, 7, 60 or 256 extra frames on the title screen changed 0x00EF and 0x00F0 at the start of the stage. After the same 1,200 frames of play, between 3 and 23 of 2,048 memory bytes differed and the screen was identical. A wait on the title screen alone did not visibly change the early game. | LOCAL-PROBE-20261011 | Yes |
| KI-50 | A simple search using snapshots (seed 0, 50,000 tries of 48 random frames, about four minutes) climbed 2,585 pixels, about eleven screens, without finishing stage 1-1, and ended with health at 1. | LOCAL-PROBE-20261011 | Yes |
| KI-51 | 0x0721 is 128 while the player is alive and under control in stage 1-1, 192 while he is dying after his health has run out, and 0 once he is gone. It was 128 in every saved position where play was going on. It is also 0 on the title screen and 144 while the stage is being introduced, so it tells death apart only once play has begun. | LOCAL-PROBE-20261011 | Yes |
| KI-52 | Death by enemy hits: health at 0x00A6 reaches 0 and 0x0721 becomes 192; the player then drops off the screen, 0x0720 reaches 248 and 0x0721 becomes 0. Seen three times. | LOCAL-PROBE-20261011 | Yes |
| KI-53 | Death by falling off the bottom of the screen: 0x0720 reaches 248 and 0x0721 becomes 0 while the health byte is unchanged. So health reaching zero does not catch every death. | LOCAL-PROBE-20261011 | Yes |
| KI-54 | After either death the game shows "I'M FINISHED!" and then a "SACRED WORDS" screen with a password, and stays there; it did not restart by itself in 500 frames. On those screens the health byte reads 15, so it means health only during play. This confirms that passwords exist (KI-13). | LOCAL-PROBE-20261011 | Yes |
| KI-55 | 0x04D1 counts the screens climbed in stage 1-1, starting at 1, and 0x001A is always 256 minus it. Height in pixels is (0x04D1 - 1) x 240 + (239 - 0x00FD) mod 240 - 1, with 0x00FD the scroll position of KI-44. This equalled the climb measured by adding up scroll movements in every saved position with the player alive but one, up to 2,451 pixels. It confirms KI-44's assumption that the scroll position wraps at 240. | LOCAL-PROBE-20261011 | Yes |
| KI-56 | The one exception to KI-55 was a blank grey screen on which these addresses held their stage-start values. What that screen is was not established. | LOCAL-PROBE-20261011 | Proxy |
| KI-57 | Standing still at the start of stage 1-1 for 12,000 frames cost no health. | LOCAL-PROBE-20261011 | Yes |
| KI-58 | Stage 1-1 ends at a door about 11 screens up. In two searches the last steady reading before the player went through it was a height of 2,632 and 2,635 pixels, 215 across, 162 and 165 down. Beyond the door is a screen that shows the score, across which the player walks to the right by himself for about 240 frames. An earlier version of this entry said 17 screens and 4,075 pixels; that was a misreading of the values in KI-60. | LOCAL-PROBE-20261011 | Yes |
| KI-59 | At the end of that walk 0x0130 changes from 0 to 1, and about a second later play begins in a new stage with the player at the same position stage 1-1 began from (32 across and 170 down on the first frame of play, settling at 34) and his health carried over. Seen in two searches. This confirms KI-03: 0x0130 is the stage number, counting from 0, and its change marks a cleared stage. | LOCAL-PROBE-20261011 | Yes |
| KI-60 | Going through the exit door, the height addresses of KI-55 stop meaning height. For about eight frames they give values that jump about (3,835, 4,075, 80, 464 and others were seen), and on the score screen that follows they give 240. All the while 0x0721 still says the player is playing. For 56 frames after 0x0130 changes, 0x0721 is neither playing, dying nor gone. So a jump in height or a change of status is not, by itself, a death or a cleared stage, and a height reading is only to be trusted while it changes smoothly. | LOCAL-PROBE-20261011 | Yes |
| KI-61 | Random button presses from the start of stage 1-1 never climbed more than 54 pixels in 30 attempts of at least 3,600 frames, and 18 of the 30 ended in death by enemies on the bottom floor. | LOCAL-PROBE-20261011 | Proxy |
| KI-62 | The walk across the score screen takes no notice of the buttons. Started from the same moment just inside the exit door and given nothing, Left, Left with jump, Start, or a mix of everything, the player was at the same place every 60 frames and the stage number changed after the same 245 frames. So once the player is through the exit door of stage 1-1, the stage is cleared whatever is pressed. | LOCAL-PROBE-20261011 | Yes |
| KI-63 | The second stage is also an upward climb and ends the same way as the first: an exit door, the score-screen walk, and 0x0130 going up by one, from 1 to 2, after which a third stage begins from the same starting position. Its exit was reached with the height reading at 3,115 pixels in one search and 3,119 in another, about 13 screens. Two of four searches found it. | LOCAL-PROBE-20261011 | Yes |
| KI-64 | In the second stage the height formula of KI-55 agreed with the climb added up from scroll movements in 1,043,879 of 1,043,886 checks across four searches. The seven that disagreed were all in one search and were not looked into. The state reader reported both cleared stages and no death when run over a replay of the two stages. | LOCAL-PROBE-20261011 | Yes |
| KI-65 | The Eggplant Wizard, in the first fortress, owns one eggplant. On any frame on which that eggplant is not in flight and the wizard is up and walking, it is thrown. So he throws again one frame after the last one is gone: there is no wait and no timer. In 50 seconds in a made-up room, 28 throws came 28 to 154 frames apart, always one frame after the one before had gone. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| KI-66 | A thrown eggplant starts 16 pixels above the wizard and moves 1 pixel a frame sideways, towards the side Pit is on at the moment of the throw, and never turns. Its rise starts at one of two values, chosen by one bit of the game's random number: a high throw peaks about 83 pixels up, a low one about 29. It then falls, speeding up to 4 pixels a frame. Floors and walls do not stop it. It is gone when it reaches the bottom of the screen, either side, or Pit. A high throw that leaves by the bottom is in flight about 153 frames, a low one about 138; one that leaves by a side, far fewer. With the wizard held 8 pixels left of Pit near the right wall, throws came every 42 frames. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| KI-67 | The rules of KI-66, written as code, gave the eggplant's place and speed exactly on 2,944 of 2,945 frames in flight. The one frame that differed was not looked into. | LOCAL-PROBE-20261013 | Yes |
| KI-68 | An eggplant that touches Pit sets 0x006F from 0 to 1, and he is drawn as an eggplant with legs. It does not do so while he is flashing after an earlier hit (0x0728 not 0). While 0x006F is 1 the game skips his shooting: pressing shoot made an arrow before the curse and none after. This confirms KI-31's "cannot shoot". The code clears 0x006F in a room of kind 0x15, taken to be the hospital; that was read and not tried. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| KI-69 | The wizard walks 1 pixel every 4 frames and turns round at a wall, at the end of a floor, and within 8 pixels of the left of the screen or 16 of the right. Where Pit is makes no difference to his walking. In 50 seconds he covered 722 pixels and turned 3 times. He has 10 health in the game's table of enemies. | LOCAL-CODE-20261013, LOCAL-PROBE-20261013 | Yes |
| KI-70 | In the first fortress Pit's status byte 0x0721 reads 129 while playing, where the stages give 128, and 0x0130 reads 0. The fortress's rooms are 12 rows of 16 blocks. The game puts two enemies of one kind in a room, from a table with one byte for each place on the fortress's map; 0x60 to 0x62 in that table give Eggplant Wizards. | LOCAL-PROBE-20261013 | Yes |

Tried and not settled:

- **Jump height (KI-30).** At the start of stage 1-1 the jump rose 25 to 27
  pixels whether A was held for 1 frame or 40, but a ceiling is close overhead
  there, and a jump from a lower ledge rose 42. Not a fair test.
- Enemy randomness, the ending and everything beyond the first moments of
  the third stage were not reached. Which events change the score and hearts
  bytes (KI-48) was not observed.

Settled since first written: stage clear and the stage number (KI-58 to
KI-60); how death shows in memory (KI-51 to KI-54); and
the health byte reading 15, which is what it holds on the screens after a
death (KI-54).

## Reproduce the probe checks

Run from the repository root. The last command takes about four minutes; give
it a folder outside the repository if screenshots are wanted.

```sh
venv/bin/python experiments/probes/probe_game_facts.py    # KI-40 to KI-43, KI-46
venv/bin/python experiments/probes/probe_determinism.py   # KI-49
venv/bin/python experiments/probes/climb_search.py 0 50000   # KI-44, KI-45, KI-47, KI-48, KI-50
venv/bin/python experiments/probes/probe_state.py           # KI-51 to KI-57; about two minutes
```

KI-58 to KI-60 take longer, about twelve minutes for each search, and write
their files to a folder outside the repository:

```sh
venv/bin/python experiments/stage1_search.py 2 100000 /some/folder
venv/bin/python experiments/make_clear_replay.py /some/folder/search_2.pkl /some/folder/clear.replay.json
venv/bin/python -m src.replay verify tests/data/stage1_clear.replay.json
venv/bin/python experiments/probes/probe_score_corridor.py   # KI-62; a few seconds
```

KI-63 and KI-64, about a quarter of an hour for each search:

```sh
venv/bin/python experiments/stage1_search.py 1 100000 /some/folder tests/data/stage1_clear.replay.json
venv/bin/python experiments/make_clear_replay.py /some/folder/search_1.pkl /some/folder/stage2.replay.json tests/data/stage1_clear.replay.json
venv/bin/python -m src.replay verify experiments/replays/stage2_clear_search_seed1.replay.json
```

## Reproduce the local checks

Run from the repository root. Neither command copies ROM data into the
repository; the second prints only header fields.

```sh
D=$(venv/bin/python -c "import stable_retro,os;print(os.path.dirname(stable_retro.data.get_file_path('KidIcarus-Nes-v0','rom.sha')))")
cat "$D/data.json" "$D/scenario.json" "$D/metadata.json"
ls -l "$D/Level1.state"
ls "$(venv/bin/python -c "import stable_retro,os;print(os.path.join(os.path.dirname(stable_retro.__file__),'cores'))")"
```

```sh
venv/bin/python -c "
b=open('../Kid Icarus.nes','rb').read(16)
print('PRG 16KB banks',b[4],'CHR 8KB banks',b[5],'mapper',(b[6]>>4)|(b[7]&0xF0))"
```

Observed 2026-10-11: `PRG 16KB banks 8 CHR 8KB banks 0 mapper 1`.

The sweep counts in CS-42 and CS-43 come from reading every bundled
`metadata.json` beside the Kid Icarus one and counting the `runs` entries,
their names, settings and tags.

KI-65 to KI-70 are set out in full, with how each was found and how far to
trust it, on [the Eggplant Wizards page](10-EW-eggplant-wizards.md).

KI-65 to KI-70, a few seconds each; the first builds the room and shows it
can be passed, the second checks the wizard's rules frame by frame:

```sh
venv/bin/python -m experiments.fake_levels.wizard_room /some/folder
venv/bin/python -m experiments.probes.probe_eggplant_wizard
```
