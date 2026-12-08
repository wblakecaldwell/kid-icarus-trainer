# Emulator and ROM observations

Recorded 2026-10-11 (America/New_York). This is preliminary compatibility evidence,
not adoption of an emulator, an accepted solver result, or a performance floor.

| Id | Observation | Source | Checkable |
| --- | --- | --- | --- |
| EM-01 | The current ROM is `../Kid Icarus.nes`, outside the repository, and its whole-file SHA-256 matches the previously inspected `Kid Icarus (UE).nes`. | LOCAL-EM-20261011, USER-ROM-20261011 | Yes |
| EM-02 | Stable-Retro 1.0.1 selects the bundled FCEUmm core for NES files in the inspected installation; Python is 3.12.14 on arm64. | LOCAL-EM-20261011 | Yes |
| EM-03 | The ROM payload SHA-1 differs from the installed `KidIcarus-Nes-v0/rom.sha`; matching excludes the 16-byte NES header. | LOCAL-EM-20261011 | Yes |
| EM-04 | Loading this ROM directly and advancing 120 frames completed without an exception and returned a `(224, 240, 3)` uint8 image with pixel values ranging from 0 to 248. | LOCAL-EM-20261011 | Yes |
| EM-05 | Interactive playback test worked; individual controls and full-game correctness were not separately verified. | LOCAL-EM-20261011 | No |
| EM-06 | Interactive playback felt slower than 60 fps in pyglet; no frame-rate measurement was captured. | LOCAL-EM-20261011 | No |

## Checked with probe scripts, 2026-10-11

Every row was produced by a script in `experiments/probes/`; the commands are
under "Reproduce the probe checks" below. Adopted as the project's emulator by
[D-013](decisions.md).

| Id | Observation | Source | Checkable |
| --- | --- | --- | --- |
| EM-07 | The same button inputs from power-on, run in two separate processes, gave identical memory and screen at frames 1, 60 and 400, at the start of stage 1-1, and after a further 1,200 frames of scripted play. Memory at power-on is therefore not filled randomly. | LOCAL-PROBE-20261011 | Yes |
| EM-08 | A snapshot taken during play is 21,567 bytes. Restored in the same process, and in a different process, it replayed 1,200 frames of scripted play to the identical memory and screen. | LOCAL-PROBE-20261011 | Yes |
| EM-09 | With no window, one process ran about 10,000 to 10,700 game frames per second, about 170 times the console's speed; reading the screen and memory every fourth frame cost under a tenth of that. Sixteen processes together ran about 116,000 frames per second, about 7,250 each. Measured on the 18-core M5 Pro; timings vary between runs. | LOCAL-PROBE-20261011 | Proxy |
| EM-10 | A second emulator created while the first is still alive in the same process is refused with an error, so parallel games need one process each. This confirms LB-09. | LOCAL-PROBE-20261011 | Yes |
| EM-11 | The emulator exposes the console's 2 KB of memory (addresses 0x0000 to 0x07FF) and 8 KB of cartridge memory (0x6000 to 0x7FFF). | LOCAL-PROBE-20261011 | Yes |
| EM-12 | The bundled `Level1.state` loads on our ROM despite the checksum mismatch in EM-03, and play continues from it. Health, stage byte, player position, hearts and score match the stage start we reach ourselves from power-on; 84 of 2,048 memory bytes differ. | LOCAL-PROBE-20261011 | Yes |
| EM-13 | Proposed in spec 001, not a fact about the game: a replay file carries format version 1 and a fingerprint every 600 frames (about ten seconds of play), the watch window is drawn at three times the console's picture size, and it stays open two seconds after a replay ends. | PROPOSED | No |
| EM-14 | The emulator produces the game's sound as 16-bit stereo samples at 32,040.5 per second, 533 or 534 for each frame, and the title screen's music is not silent. Read through the library's own audio call; nothing was played aloud. | LOCAL-PROBE-20261011 | Yes |
| EM-15 | Proposed in spec 002, not a fact about the game: the watch window keeps the game one and a half seconds ahead of what is being heard, because the installed window library holds one second of sound in hand (`_ideal_buffer_size` in its OpenAL player, read in the installed source). | PROPOSED | No |

## Artifact identity

| Item | Observed value |
| --- | --- |
| ROM length | 131088 bytes |
| ROM SHA-256, including header | `caa6e5a173c403618e0fb2a9389ffed9836a1fa4aec7084ea71e548f8288fadc` |
| ROM payload SHA-1 | `2c27ec6ecc67645a3a3dec3496dc4ab5d35049af` |
| Bundled integration's expected payload SHA-1 | `920b7e56f917690b89258a627edacf2a4650685d` |
| Core filename | `fceumm_libretro.dylib` |
| Core SHA-256 | `5ac157fbce6dbadfd95d93e089cb79cd45dc474340578acbf9f069213f24b9d2` |
| Stable-Retro | 1.0.1 |
| Python / architecture | 3.12.14 / arm64 |
| NumPy / pyglet | 2.5.4 / 1.5.31 |

Hashes identify the observed artifacts; they are not enforced golden outputs.
No separate upstream FCEUmm revision was established. The core hash identifies
the exact installed binary. No ROM content is stored in this repository.

## Reproduce the local inspection

Run from the repository root with the existing virtual environment. This is a
record of the diagnostic command, not a foundation check or regression test.
No random seed or model is used; the boot check supplies no controller actions.

```sh
venv/bin/python - <<'PY'
from pathlib import Path
import hashlib, platform, sys
from importlib.metadata import version
import stable_retro as retro

rom = Path('../Kid Icarus.nes')
blob = rom.read_bytes()
print('ROM bytes:', len(blob))
print('ROM SHA-256:', hashlib.sha256(blob).hexdigest())
with rom.open('rb') as stream:
    _, digest = retro.data.groom_rom(str(rom), stream)
print('Payload SHA-1:', digest)
print('Integration SHA-1:', Path(retro.data.get_file_path(
    'KidIcarus-Nes-v0', 'rom.sha')).read_text().strip())
print('Python:', sys.version.split()[0], 'Architecture:', platform.machine())
for package in ('stable-retro', 'numpy', 'pyglet'):
    print(package, version(package))
print('NES info:', retro.get_system_info('Nes'))
core = Path(retro.get_core_path('Nes'))
print('Core name:', core.name)
print('Core SHA-256:', hashlib.sha256(core.read_bytes()).hexdigest())
emu = retro.RetroEmulator(str(rom))
for _ in range(120):
    emu.step()
frame = emu.get_screen()
print('Frame:', frame.shape, frame.dtype, int(frame.min()), int(frame.max()))
PY
```

## Reproduce the probe checks

Run from the repository root. No ROM data is written into the repository. The
first two take a few seconds; the speed probe takes about a minute.

```sh
venv/bin/python experiments/probes/probe_determinism.py   # EM-07, EM-08, KI-49
venv/bin/python experiments/probes/probe_speed.py         # EM-09, EM-10
venv/bin/python experiments/probes/probe_game_facts.py    # EM-11, EM-12
```

## Repeat the interactive observation

The command below preserves the earlier interactive diagnostic, changing only
the ROM filename. It loads from power-on without the bundled integration's
saved state, rewards, or memory definitions. It does not play audio or record
controller input. No seed applies: inputs are supplied manually, and the original
input sequence is unavailable. Repeating this command cannot reproduce the exact
original gameplay session.

```sh
venv/bin/python - '../Kid Icarus.nes' <<'PY'
import sys
from pathlib import Path
import numpy as np
import stable_retro as retro
import pyglet
from pyglet.window import key

emu = retro.RetroEmulator(str(Path(sys.argv[1]).resolve()))
emu.step()
buttons = retro.get_system_info('Nes')['buttons']
mapping = {
    'START': key.ENTER, 'SELECT': key.TAB,
    'UP': key.UP, 'DOWN': key.DOWN,
    'LEFT': key.LEFT, 'RIGHT': key.RIGHT,
    'A': key.Z, 'B': key.X,
}
window = pyglet.window.Window(720, 672, caption='Kid Icarus ROM test')
keys = key.KeyStateHandler()
window.push_handlers(keys)

def update(dt):
    pressed = np.array(
        [bool(keys[mapping[b]]) if b in mapping else False
         for b in buttons], dtype=np.uint8
    )
    emu.set_button_mask(pressed, 0)
    emu.step()

@window.event
def on_draw():
    frame = emu.get_screen()
    height, width, _ = frame.shape
    window.clear()
    pyglet.image.ImageData(
        width, height, 'RGB', frame.tobytes(), pitch=-width * 3
    ).blit(0, 0, width=window.width, height=window.height)

pyglet.clock.schedule_interval(update, 1 / 60)
pyglet.app.run()
PY
```

Controls: Enter starts, arrows move, Z sends A, X sends B, Tab sends Select,
and Escape closes the window. Inspect the title screen, start a game, and check
movement, jumping, shooting, and graphics. These are proposed inspection steps,
not individually established outcomes from the initial interactive test.

The command advances one frame per scheduled callback and has no catch-up loop.
Timing and display overhead are possible explanations for slowness, not a
measured diagnosis. Headless execution has not been benchmarked.

## Enforcement and remaining work

Not yet enforced: No approved foundation spec, persistent checks, or regression
tests exist for these observations. No replay was recorded to pin the interactive
feedback. See [reviews](../docs/reviews.md) and [conflicts and gaps](conflicts-and-gaps.md).
