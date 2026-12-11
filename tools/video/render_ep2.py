"""Episode 2 renderer: eight blind Stage 1 clears finishing together, the wall of failed runs, and the closing card.

Subcommands (run from repo/):
    venv/bin/python tools/video/render_ep2.py scan [workers=16] [seeds=100-250]
        Replays every candidate checkpoint on blind Stage 1 for each seed and writes scan.json.
    venv/bin/python tools/video/render_ep2.py capture plan=PATH
        Replays the chosen (checkpoint, seed) attempts, checks each against the scan, and stores raw 240x224
        frames (.npy memmap), NES audio (.wav), per-frame game state (.json) and the sound engine's RAM page (_snd.npy).
    venv/bin/python tools/video/render_ep2.py wallcap
        Freeze frames of every other failed blind attempt in scan.json, for the zoomed-out death wall.
    venv/bin/python tools/video/render_ep2.py bed
        Records a clean Stage 1 music bed (stage start, no buttons, so no SFX) to bed.wav.
    venv/bin/python tools/video/render_ep2.py sfxlib | sfxsurvey
        Records every sound effect in isolation (music stopped) to sfxlib/, or lists the effects the clips use.
    venv/bin/python tools/video/render_ep2.py frames clip=NAME at=F0,F1,...
        Writes raw frames for visual inspection.
    venv/bin/python tools/video/render_ep2.py timeline [grid=20]
        Syncs all eight clears to walk through the corridor's exit door on one frame, schedules the death wall and the voice cues, and lists
        every game-audio segment (music bed, rebuilt SFX, real clip audio) in timeline.json.
    uv run --with pillow --with numpy python3 tools/video/render_ep2.py cards
        Renders the text overlays (Avenir Next) to RGBA .npy sprites.
    venv/bin/python tools/video/render_ep2.py render [workers=14] [at=T1,T2,...]
        Composites the 1920x1080 video at the NES frame rate in parallel chunks (or writes stills).
    uv run --with numpy --with scipy --with soundfile --with pedalboard python3 tools/video/render_ep2.py mux
        Builds game.wav, voice.wav and master.wav (-14 LUFS), captions.srt, and the final MP4.

Audio note: the NES mixes music and sound effects into one stream. To play one music track under all eight
clears (and a constant bed under the death wall), each clip's effects are rebuilt from the game's own per-frame
"SFX playing" bits ($0388/$0389/$038B/$038C) with clean samples of each effect recorded in isolation. Music
changes such as the Reaper alarm are not effects, so they drop out.

All outputs go to ../videos/episode-02-eight-blind-clears/ (outside git).
The replay protocol matches experiments/bench.py: model.set_random_seed(seed), env.reset(seed=seed),
model.predict(obs, deterministic=False), CPU inference with one thread.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
import wave

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parent.parent
OUT = Path(os.environ.get("KID_ICARUS_EP2_DIR", REPO.parent / "videos" / "episode-02-eight-blind-clears"))
CLIPS = OUT / "clips"
sys.path.insert(0, str(REPO))

import numpy as np

# Candidate Pure-Gym checkpoints (real_stage.share == 0.0); short name -> (run, copy file)
CHECKPOINTS = {
    "071@60": ("071", "model_at_60_minutes.zip"),
    "069@75": ("069", "model_at_75_minutes.zip"),
    "070@75": ("070", "best_model.zip"),
    "067@45": ("067", "model_at_45_minutes.zip"),
    "072@45": ("072", "model_at_45_minutes.zip"),
    "068@75": ("068", "best_model.zip"),
}
CLEAR_TAIL_FRAMES = 900      # frames kept after the stage number goes up (corridor walk + fanfare)
DEATH_TAIL_FRAMES = 150      # frames kept after a death is reported (death animation + sting)
DEATH_KEEP_BEFORE = 420      # frames kept before a death (7 s); clears keep the whole attempt


def _load(ckpt):
    import torch
    import yaml
    from experiments.play_real import stage_env
    from experiments.runs import find_run

    torch.set_num_threads(1)
    run, copy = CHECKPOINTS[ckpt]
    run_dir = find_run(run)
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    if saved.get("real_stage", {}).get("share", 0.0) != 0.0:
        raise SystemExit(f"{ckpt} trained on real stages; not Pure-Gym")
    env, _ = stage_env(dict(saved, judge_stage=1))
    model = load_ppo(run_dir / copy)
    return env, model


def load_ppo(path):
    """PPO.load, falling back to policy-weights-only loading for compact archived checkpoints (no optimizer state)."""
    from stable_baselines3 import PPO
    try:
        return PPO.load(path, device="cpu")
    except KeyError:
        from stable_baselines3.common.save_util import load_from_zip_file
        data, params, _ = load_from_zip_file(path, device="cpu")
        model = PPO(policy=data["policy_class"], env=None, device="cpu", _init_setup_model=False)
        model.__dict__.update(data)
        model._setup_model()
        model.policy.load_state_dict(params["policy"])
        return model


def _nearest_enemy_kind(emulator):
    from experiments.train_screen import enemy_list
    found = enemy_list.enemies(enemy_list.ram(emulator))
    near = [(k, a, d) for k, a, d in found.values() if k != enemy_list.HEART]
    if not near:
        return None
    return int(min(near, key=lambda item: max(abs(item[1]), abs(item[2])))[0])


def _play(env, model, seed, after_reset=None):
    """One blind attempt with the bench protocol. Returns a summary dict."""
    model.set_random_seed(int(seed))
    obs, _ = env.reset(seed=int(seed))
    if after_reset:
        after_reset()
    killer, side_steps, steps = None, 0, 0
    while True:
        action, _ = model.predict(obs, deterministic=False)
        if env.away_from is None:
            kind = _nearest_enemy_kind(env.emulator)
            if kind is not None:
                killer = kind
        obs, _, done, stopped, info = env.step(action)
        steps += 1
        if env.away_from is not None:
            side_steps += 1
        if done or stopped:
            s = info["episode_summary"]
            outcome = "cleared" if s["cleared"] else "fell" if s.get("fell") else "hp_death" if s["died"] else "stalled"
            return {
                "seed": int(seed), "outcome": outcome, "climbed": int(s["climbed"]),
                "altitude": int(env.best_altitude - env.first_altitude),
                "steps": steps, "side_steps": side_steps,
                "killer": None if outcome != "hp_death" else killer,
                "health_at_end": int(s.get("health_at_end", -1)),
            }


def _scan_chunk(task):
    ckpt, seeds = task
    env, model = _load(ckpt)
    rows = []
    try:
        for seed in seeds:
            row = _play(env, model, seed)
            row["ckpt"] = ckpt
            rows.append(row)
    finally:
        env.close()
    return rows


def cmd_scan(opts):
    lo, hi = (int(x) for x in opts.get("seeds", "100-250").split("-"))
    workers = int(opts.get("workers", 16))
    ckpts = opts.get("ckpts", ",".join(CHECKPOINTS)).split(",")
    tasks = []
    for ckpt in ckpts:
        seeds = list(range(lo, hi + 1))
        for i in range(0, len(seeds), 10):
            tasks.append((ckpt, seeds[i:i + 10]))
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for chunk in pool.map(_scan_chunk, tasks):
            rows.extend(chunk)
            print(f"{len(rows)} attempts scanned ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scan.json").write_text(json.dumps(rows, indent=1))
    for ckpt in ckpts:
        mine = [r for r in rows if r["ckpt"] == ckpt]
        counts = {k: sum(r["outcome"] == k for r in mine) for k in ("cleared", "fell", "hp_death", "stalled")}
        print(ckpt, counts)
    print(f"wrote {OUT / 'scan.json'} in {time.time() - t0:.0f}s")




def _write_wav(path, chunks, fps):
    snd = np.concatenate(chunks)
    rate = sum(len(c) for c in chunks) / (len(chunks) / fps)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(snd.shape[1]); w.setsampwidth(2); w.setframerate(int(round(rate)))
        w.writeframes(snd.astype("<i2").tobytes())
    return rate


def _capture_one(task):
    """Replay one attempt, filming every frame (picture, audio, game state, and the sound engine's RAM page,
    whose per-frame 'SFX playing' bits drive the SFX rebuild). task = (name, ckpt, seed, expect)."""
    from src import state as states
    name, ckpt, seed, expect = task
    env, model = _load(ckpt)
    emu = env.emulator
    fps, srate = emu.frame_rate(), emu.audio_rate()
    frames, audio, readings, held, snd_ram = [], [], [], [], []
    orig = emu.step

    def film(buttons=(), n=1):
        for _ in range(n):
            orig(buttons, 1)
            held.append(tuple(buttons))
            frames.append(emu.screen())
            audio.append(emu.audio().astype(np.int16))
            m = emu.memory()
            r = states.from_memory(m)
            readings.append([r.x, r.y, r.height, r.health, r.status, r.stage])
            snd_ram.append(np.frombuffer(m[0][0x300:0x400], np.uint8))

    try:
        def start_filming():               # reset frames are not filmed
            frames.clear(); audio.clear(); readings.clear(); held.clear(); snd_ram.clear()
            emu.step = film
        try:
            summary = _play(env, model, seed, after_reset=start_filming)
        finally:
            emu.step = orig
        end_frame = len(frames)            # frames up to and including the terminating step
        tail = CLEAR_TAIL_FRAMES if summary["outcome"] == "cleared" else DEATH_TAIL_FRAMES
        emu.step = film
        try:
            emu.step((), tail)
        finally:
            emu.step = orig
    finally:
        env.close()

    if (summary["outcome"], summary["climbed"]) != (expect["outcome"], expect["climbed"]):
        raise RuntimeError(f"{name}: replay gave {summary['outcome']}/{summary['climbed']}, scan said "
                           f"{expect['outcome']}/{expect['climbed']}")
    keep_from = 0 if summary["outcome"] == "cleared" else max(0, end_frame - DEATH_KEEP_BEFORE)
    arr = np.stack(frames[keep_from:])
    CLIPS.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(CLIPS / f"{name}.npy", mode="w+", dtype=np.uint8, shape=arr.shape)
    mm[:] = arr
    mm.flush()
    true_rate = _write_wav(CLIPS / f"{name}.wav", audio[keep_from:], fps)
    np.save(CLIPS / f"{name}_snd.npy", np.stack(snd_ram[keep_from:]))
    meta = {"name": name, "ckpt": ckpt, "seed": int(seed), "summary": summary, "fps": fps,
            "audio_rate_nominal": srate, "audio_rate_true": true_rate,
            "samples_per_frame": [len(a) for a in audio[keep_from:]],
            "n_frames": int(arr.shape[0]), "end_frame": end_frame - keep_from,
            "readings": readings[keep_from:]}
    (CLIPS / f"{name}.json").write_text(json.dumps(meta))
    return name, summary, int(arr.shape[0]), end_frame - keep_from


def cmd_bed(opts):
    """Stage 1 from its start with no buttons: a clean Stage 1 music bed (Pit stands still, so no SFX play)."""
    from src import state as states
    n = int(opts.get("frames", 3600))
    env, _ = _load("071@60")
    emu = env.emulator
    fps = emu.frame_rate()
    env.reset(seed=0)
    chunks, snd, health = [], [], []
    for _ in range(n):
        emu.step((), 1)
        chunks.append(emu.audio().astype(np.int16))
        m = emu.memory()
        health.append(states.from_memory(m).health)
        snd.append(np.frombuffer(m[0][0x300:0x400], np.uint8))
    env.close()
    _write_wav(OUT / "bed.wav", chunks, fps)
    S = np.stack(snd)
    np.save(OUT / "bed_snd.npy", S)
    sfx = int(sum((S[1:, c] & ~S[:-1, c]).any() for c in SFX_CONT))
    print(f"bed: {n / fps:.1f}s, health {min(health)}..{max(health)}, SFX bytes that ever rose: {sfx}, "
          f"music track values {sorted(set(S[:, 0x8D].tolist()))}")

def cmd_capture(opts):
    plan = json.loads(Path(opts["plan"]).read_text())
    workers = int(opts.get("workers", 12))
    tasks = [(p["name"], p["ckpt"], p["seed"], p) for p in plan]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name, summary, n, end in pool.map(_capture_one, tasks):
            print(f"captured {name}: {summary['outcome']} {summary['climbed']}px, {n} frames, end at {end}", flush=True)


def cmd_frames(opts):
    """Dump selected raw frames of a clip as one horizontal strip .npy plus PPM files for inspection."""
    name = opts["clip"]
    arr = np.load(CLIPS / f"{name}.npy", mmap_mode="r")
    idx = [int(x) for x in opts["at"].split(",")]
    insp = OUT / "inspect"
    insp.mkdir(parents=True, exist_ok=True)
    for i in idx:
        f = np.asarray(arr[i])
        h, w, _ = f.shape
        (insp / f"{name}_{i:05d}.ppm").write_bytes(f"P6 {w} {h} 255\n".encode() + f.tobytes())
    print("wrote", len(idx), "frames to", insp)


# ---------------------------------------------------------------------------------------------
# Episode 2 timeline, cards, compositor and mux
# ---------------------------------------------------------------------------------------------

W, H = 1920, 1080
FULL_RECT = (480.0, 92.0, 960.0, 896.0)            # crisp 4x full-screen NES view
CELL_W, CELL_H, CELL_GAP = 464, 433, 16
GRID_X0 = (W - (4 * CELL_W + 3 * CELL_GAP)) // 2    # 8
GRID_Y0 = (H - (2 * CELL_H + CELL_GAP)) // 2        # 99
CENTER_RECT = (600.0, 204.0, 720.0, 672.0)         # 3x centre stage in Act 2
CLOSING_SUBTITLE = ("Practiced only in computer-generated levels  \u00b7  Never saw the real game until these runs  "
                    "\u00b7  Trained on a MacBook Pro")
OTHER_TILE_SFX = 0.7                                # SFX level of the seven tiles whose music is not the bed
GAME_GAIN = 2.4                                     # "100%" NES level: raw NES audio sits ~16 dB under the mastered voice cues
ACT2_SCHEDULE = ([(5.0, 0.6)] + [(3.0, 0.5)] + [(2.0, 0.4)] + [(1.0, 0.3)] * 3        # (play s, freeze s) per death
                 + [(0.6, 0.2)] * 6 + [(0.45, 0.15)] * 12)                                 # 24 deaths
# The wall of every failed blind run: 36 x 24 tiles of 47 x 44 px (NES aspect) on a 48 x 45 pitch, filling the
# frame's height. The 24 Act 2 deaths are its central 6 x 4 block; at zoom WALL_S0 that block fills the screen.
WALL_COLS, WALL_ROWS, WALL_TW, WALL_TH, WALL_PX, WALL_PY = 36, 24, 47, 44, 48, 45
WALL_X0 = (W - WALL_COLS * WALL_PX) // 2                # 96
BLOCK_C0, BLOCK_R0 = 15, 10
WALL_S0 = 1076.0 / (4 * WALL_PY - 1)
DEATH_ORDER = ["death01", "death26", "death05", "death10", "death38", "death14", "death02", "death31", "death19",
               "death45", "death09", "death24", "death33", "death06", "death17", "death40", "death03", "death29",
               "death12", "death35", "death20", "death42", "death15", "death47", "death22", "death34", "death11",
               "death50", "death04", "death28", "death16", "death39", "death21", "death32", "death13", "death30",
               "death08", "death23", "death18"]
CLEAR_ORDER = [f"clear{i}" for i in range(1, 9)]
FALL_CLIP = "fall1"


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def lerp(a, b, u):
    return a + (b - a) * u


def lerp_rect(r0, r1, u):
    return tuple(lerp(a, b, u) for a, b in zip(r0, r1))


def cell_rect(i):
    col, row = i % 4, i // 4
    return (float(GRID_X0 + col * (CELL_W + CELL_GAP)), float(GRID_Y0 + row * (CELL_H + CELL_GAP)), float(CELL_W), float(CELL_H))


def wall_cell(j):
    """Wall cell (col, row) of Act 2 death j: row-major inside the central block."""
    return BLOCK_C0 + j % 6, BLOCK_R0 + j // 6


def wall_rect(col, row, s):
    """Screen rect of a wall cell at zoom s (s = 1: the whole wall fits the frame), zooming about the centre of the
    Act 2 block, so at WALL_S0 the block exactly fills the frame and at s = 1 the wall sits where it belongs."""
    cx = WALL_X0 + BLOCK_C0 * WALL_PX + (6 * WALL_PX - 1) / 2
    cy = BLOCK_R0 * WALL_PY + (4 * WALL_PY - 1) / 2
    x, y = WALL_X0 + col * WALL_PX, row * WALL_PY
    return (W / 2 + (x - cx) * s, H / 2 + (y - cy) * s, WALL_TW * s, WALL_TH * s)


def _clip_meta(name):
    return json.loads((CLIPS / f"{name}.json").read_text())


def clear_marks(name):
    """door = first black frame of the top exit-door transition; exit = Pit walking into the corridor's exit door."""
    m = _clip_meta(name)
    arr = np.load(CLIPS / f"{name}.npy", mmap_mode="r")
    e = m["end_frame"]
    door = next(i for i in range(e - 450, e) if np.asarray(arr[i]).max() < 20)
    corridor = next(i for i in range(door, e) if np.asarray(arr[i]).max() >= 20)
    xs = [r[0] for r in m["readings"]]
    lockstep = next(i for i in range(corridor + 30, e) if xs[i] >= 226)
    exit_ = next(i for i in range(lockstep, e) if xs[i] >= 250)
    if any(xs[i + 1] - xs[i] != 1 for i in range(lockstep, exit_ - 1)):   # the last step snaps him into the door
        raise RuntimeError(f"{name}: Pit does not walk 1 px/frame from x=226 to the exit door")
    return {"door": door, "corridor": corridor, "exit": exit_, "end": e}


# --------------------------------------------- timeline ---------------------------------------------

def cmd_timeline(opts):
    voice_run = opts.get("voice", "qwen_am_fenrir")
    voice = json.loads((OUT / "voice" / "runs" / voice_run / "cues_verified.json").read_text())
    cues = {c["id"]: c for c in voice}
    fps = _clip_meta("clear1")["fps"]
    dur = {k: c["verification"]["duration_s"] for k, c in cues.items()}
    last_word = {k: c["verification"]["words"][-1]["end"] for k, c in cues.items()}

    placed = []
    t = 1.0
    for cid in ("01_hook", "02_blind", "03_callback"):
        placed.append((cid, t))
        t += dur[cid] + 0.45
    z = placed[-1][1] + last_word["03_callback"] - 0.15     # zoom-out starts as the last word lands
    zoom = 0.9
    ts = z + zoom / 2                                       # #1's SFX hand over from its opening to its synced climb

    # All eight Pits walk through the corridor's exit door on the same output frame. After the score tally every
    # Pit walks 1 px per frame, so from x=226 to the door (x=250) the eight tiles are identical frame for frame.
    marks = {n: clear_marks(n) for n in CLEAR_ORDER}
    t_exit = round((z + zoom + float(opts.get("grid", 20.0))) * fps) / fps   # on an output frame boundary
    tiles = []
    for n in CLEAR_ORDER:
        mk = marks[n]
        tiles.append({"clip": n, "door_f": mk["door"], "exit_f": mk["exit"],
                      "door_t": t_exit - (mk["exit"] - mk["door"]) / fps})
    act1_end = t_exit + 1.6 + 1.0

    pivot_t = act1_end + 0.35
    placed.append(("04_pivot", pivot_t + 0.6))
    act2_t = pivot_t + 0.6 + dur["04_pivot"] + 0.7

    deaths = [FALL_CLIP] + DEATH_ORDER
    clips2, t2 = [], act2_t
    for j, (name, (play, hold)) in enumerate(zip(deaths, ACT2_SCHEDULE)):
        m = _clip_meta(name)
        freeze = m["end_frame"] - 2 if name.startswith("fall") else m["end_frame"] + 3
        clips2.append({"clip": name, "start_t": t2, "play": play, "hold": hold, "freeze_f": freeze,
                       "n_frames": m["n_frames"], "cell": j, "land_t": t2 + play + hold})
        t2 += play + hold
    reveal_t = t2                                           # the 24-death wall is complete
    wall_zoom_t = reveal_t + 1.0                            # then pull back to every failed blind run in the pool
    wall_zoom_dur = 3.6
    act3_t = wall_zoom_t + wall_zoom_dur + 1.6
    placed.append(("05a_close", act3_t + 0.9))
    placed.append(("05b_next", act3_t + 0.9 + dur["05a_close"] + 0.65))
    placed.append(("06_luck", placed[-1][1] + dur["05b_next"] + 0.8))
    voice_end = placed[-1][1] + dur["06_luck"]
    end_t = voice_end + 1.4 + 1.0

    segs = []
    door1_t = tiles[0]["door_t"]
    # Act 1 music: one continuous Stage 1 music bed from the stage start (the same tune #1 hears), ducked under the
    # narration and swelling into the grid, cut where the game itself cuts it: at #1's exit door.
    segs.append({"kind": "file", "src": "bed.wav", "src_t0": 0.0, "dst_t0": 0.0, "dur": door1_t + 0.03,
                 "env": [(0.0, 0.0), (0.02, 0.75), (1.0, 0.75), (1.6, 0.20), (z, 0.20), (z + zoom, 1.0),
                         (door1_t - 0.01, 1.0), (door1_t + 0.03, 0.0)]})
    # #1's own SFX during the opening (same ducking), then every tile's SFX from its synced climb up to its door.
    duck = [(0.0, 0.75), (1.0, 0.75), (1.6, 0.20), (z, 0.20)]
    segs.append({"kind": "sfx", "clip": "clear1", "f0": 0.0, "f1": (ts + 0.05) * fps, "dst_t0": 0.0,
                 "env": duck + [(ts - 0.05, 0.20 + 0.8 * (ts - 0.05 - z) / zoom), (ts + 0.05, 0.0)]})
    for i, tile in enumerate(tiles):
        start = ts - 0.05 if i == 0 else z + 0.05 * i
        f0 = tile["exit_f"] - (t_exit - start) * fps
        lvl = 1.0 if i == 0 else OTHER_TILE_SFX
        env = ([(0.0, 0.0), (0.1, 0.20 + 0.8 * (ts + 0.05 - z) / zoom), (z + zoom - start, 1.0)] if i == 0
               else [(0.0, 0.0), (0.6, lvl)])
        segs.append({"kind": "sfx", "clip": tile["clip"], "f0": f0, "f1": float(tile["door_f"]), "dst_t0": start,
                     "env": env + [(tile["door_t"] - start - 0.03, lvl), (tile["door_t"] - start, 0.0)]})
    # From #1's door on: its real audio, the stage-clear fanfare and score tally.
    segs.append({"kind": "file", "src": "clips/clear1.wav", "src_t0": marks["clear1"]["door"] / fps, "dst_t0": door1_t,
                 "dur": act1_end - door1_t,
                 "env": [(0.0, 0.0), (0.01, 1.0), (t_exit + 0.4 - door1_t, 1.0), (act1_end - 0.2 - door1_t, 0.0)]})
    # Death wall: one continuous Stage 1 music bed, each run's SFX on top, no alarm or death jingles.
    bed_dur = act3_t + 1.2 - act2_t
    segs.append({"kind": "file", "src": "bed.wav", "src_t0": 0.0, "dst_t0": act2_t, "dur": bed_dur,
                 "env": [(0.0, 0.0), (0.05, 0.8), (act3_t - act2_t, 0.8), (bed_dur, 0.0)]})
    for c in clips2:
        f0 = c["freeze_f"] - c["play"] * fps
        f1 = min(c["n_frames"], c["freeze_f"] + 0.35 * fps)
        d = (f1 - f0) / fps
        segs.append({"kind": "sfx", "clip": c["clip"], "f0": f0, "f1": f1, "dst_t0": c["start_t"],
                     "env": [(0.0, 0.0), (0.01, 1.0), (max(0.02, d - 0.08), 1.0), (d, 0.0)]})

    voice_cues = []
    for cid, start in placed:
        c = cues[cid]
        voice_cues.append({"id": cid, "start": start, "wav": c["wav"], "duration": dur[cid],
                           "display_text": c["display_text"], "words": c["verification"]["words"]})
    wall = json.loads((OUT / "wall" / "wall.json").read_text())
    tl = {"fps": fps, "end_t": end_t, "zoom_t": z, "zoom_dur": zoom, "exit_t": t_exit, "tiles": tiles,
          "act1_end": act1_end, "pivot_t": pivot_t, "act2_t": act2_t, "act2": clips2, "reveal_t": reveal_t,
          "wall_zoom_t": wall_zoom_t, "wall_zoom_dur": wall_zoom_dur, "wall_count": len(wall) + len(clips2),
          "act3_t": act3_t, "voice_end": voice_end, "game_segments": segs, "voice_cues": voice_cues}
    (OUT / "timeline.json").write_text(json.dumps(tl, indent=1))
    spread = max(x["door_t"] for x in tiles) - min(x["door_t"] for x in tiles)
    print(f"zoom at {z:.2f}s, all eight through the exit door at {t_exit:.3f}s (frame {round(t_exit * fps)}), "
          f"top-door entries spread over {spread:.2f}s")
    print(f"act1 ends {act1_end:.2f}s, pivot {pivot_t:.2f}s, act2 {act2_t:.2f}s, 24-wall {reveal_t:.2f}s, "
          f"wall zoom {wall_zoom_t:.2f}s ({tl['wall_count']} runs), act3 {act3_t:.2f}s, end {end_t:.2f}s "
          f"({int(end_t // 60)}:{end_t % 60:05.2f})")


# --------------------------------------------- cards (Pillow, run under uv) ---------------------------------------------

def cmd_cards(opts):
    from PIL import Image, ImageDraw, ImageFont
    font_path = "/System/Library/Fonts/Avenir Next.ttc"
    def font(size, face):
        return ImageFont.truetype(font_path, size, index=face)
    cards = OUT / "cards"
    cards.mkdir(parents=True, exist_ok=True)

    def centered(draw, text, f, cx, cy, fill, spacing=0):
        if spacing:
            widths = [draw.textlength(ch, font=f) for ch in text]
            total = sum(widths) + spacing * (len(text) - 1)
            x = cx - total / 2
            for ch, w_ in zip(text, widths):
                draw.text((x, cy), ch, font=f, fill=fill, anchor="lm")
                x += w_ + spacing
        else:
            draw.text((cx, cy), text, font=f, fill=fill, anchor="mm")

    # FINISHED! banner for a 464x433 tile (RGBA)
    im = Image.new("RGBA", (CELL_W, CELL_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    band_h = 86
    y0 = (CELL_H - band_h) // 2
    d.rectangle([0, y0, CELL_W, y0 + band_h], fill=(12, 15, 22, 196))
    d.rectangle([0, y0, CELL_W, y0 + 2], fill=(52, 211, 153, 255))
    d.rectangle([0, y0 + band_h - 2, CELL_W, y0 + band_h], fill=(52, 211, 153, 255))
    centered(d, "FINISHED!", font(50, 0), CELL_W / 2, CELL_H / 2 + 2, (248, 250, 252, 255), spacing=4)
    np.save(cards / "finished.npy", np.asarray(im))

    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    centered(d, "Congratulations, Pit!", font(56, 7), W / 2, H / 2 - 6, (245, 247, 250, 255))
    np.save(cards / "pivot.npy", np.asarray(im))

    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    centered(d, "No scripts. No memorization. 100% blind Stage 1.", font(50, 0), W / 2, H / 2 - 40, (248, 250, 252, 255))
    centered(d, CLOSING_SUBTITLE, font(26, 2), W / 2, H / 2 + 34, (148, 163, 184, 255))
    np.save(cards / "closing.npy", np.asarray(im))

    # Failed-run counter: a dark pill with its label; digits are composited per frame from a fixed-width atlas.
    bw, bh = 620, 250
    im = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=26, fill=(15, 18, 25, 218), outline=(251, 146, 60, 255), width=3)
    centered(d, "FAILED BLIND RUNS", font(30, 0), bw / 2, 212, (251, 146, 60, 255), spacing=5)
    np.save(cards / "counter_bg.npy", np.asarray(im))
    f = font(150, 0)
    cw = int(max(d.textlength(str(k), font=f) for k in range(10))) + 6
    atlas = []
    for k in range(10):
        g = Image.new("RGBA", (cw, 170), (0, 0, 0, 0))
        ImageDraw.Draw(g).text((cw / 2, 85), str(k), font=f, fill=(248, 250, 252, 255), anchor="mm")
        atlas.append(np.asarray(g))
    np.save(cards / "digits.npy", np.stack(atlas))
    print("wrote cards to", cards)


# --------------------------------------------- compositor ---------------------------------------------

def _axis_weights(n_src, dst0, dst_len, n_canvas):
    """Sharp-bilinear resampling weights mapping a source axis onto canvas pixels covering [dst0, dst0+dst_len).

    Returns (first canvas index, weight matrix [n_out, n_src], edge coverage [n_out])."""
    a = int(math.floor(dst0))
    b = int(math.ceil(dst0 + dst_len))
    a_c, b_c = max(0, a), min(n_canvas, b)
    if b_c <= a_c:
        return a_c, None, None
    centers = np.arange(a_c, b_c, dtype=np.float64) + 0.5
    scale = dst_len / n_src
    u = (centers - dst0) / scale - 0.5                       # source coordinate, texel centres at integers
    i0 = np.floor(u)
    f = u - i0
    f = np.clip((f - 0.5) * scale + 0.5, 0.0, 1.0)
    i0 = i0.astype(int)
    wm = np.zeros((b_c - a_c, n_src), np.float32)
    rows = np.arange(b_c - a_c)
    wm[rows, np.clip(i0, 0, n_src - 1)] += (1 - f)
    wm[rows, np.clip(i0 + 1, 0, n_src - 1)] += f
    lo = np.maximum(centers - 0.5, dst0)
    hi = np.minimum(centers + 0.5, dst0 + dst_len)
    cov = np.clip(hi - lo, 0.0, 1.0).astype(np.float32)
    return a_c, wm, cov


def place(canvas, img, rect, alpha=1.0, gain=1.0):
    """Composite img (h,w,3 uint8/float) into canvas (float32 0..255) at a float rect with sharp scaling."""
    x0, y0, w_, h_ = rect
    if alpha <= 0.001 or w_ < 1 or h_ < 1:
        return
    sh, sw = img.shape[:2]
    if abs(w_ - 4 * sw) < 1e-6 and abs(h_ - 4 * sh) < 1e-6 and float(x0).is_integer() and float(y0).is_integer():
        out = np.repeat(np.repeat(np.asarray(img, np.float32), 4, axis=0), 4, axis=1)
        ys, xs = slice(int(y0), int(y0) + 4 * sh), slice(int(x0), int(x0) + 4 * sw)
        canvas[ys, xs] = canvas[ys, xs] * (1 - alpha) + out * (gain * alpha)
        return
    ax, wx, cx = _axis_weights(sw, x0, w_, canvas.shape[1])
    ay, wy, cy = _axis_weights(sh, y0, h_, canvas.shape[0])
    if wx is None or wy is None:
        return
    src = np.asarray(img, np.float32)
    tmp = np.tensordot(wy, src, axes=(1, 0))                 # (oh, sw, 3)
    out = np.tensordot(tmp, wx, axes=(1, 1))                 # (oh, 3, ow)
    out = np.transpose(out, (0, 2, 1))
    a = (cy[:, None] * cx[None, :] * alpha)[:, :, None]
    region = canvas[ay:ay + out.shape[0], ax:ax + out.shape[1]]
    region[:] = region * (1 - a) + out * gain * a


def overlay_rgba(canvas, rgba, x, y, alpha=1.0):
    if alpha <= 0.001:
        return
    h_, w_ = rgba.shape[:2]
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0 * alpha
    region = canvas[y:y + h_, x:x + w_]
    region[:] = region * (1 - a) + rgba[:, :, :3].astype(np.float32) * a


def frame_border(canvas, rect, width, color, alpha=1.0):
    if alpha <= 0.001:
        return
    x0, y0, w_, h_ = (int(round(v)) for v in rect)
    col = np.array(color, np.float32)
    for (ya, yb, xa, xb) in ((y0 - width, y0, x0 - width, x0 + w_ + width), (y0 + h_, y0 + h_ + width, x0 - width, x0 + w_ + width),
                             (y0, y0 + h_, x0 - width, x0), (y0, y0 + h_, x0 + w_, x0 + w_ + width)):
        ya, yb, xa, xb = max(0, ya), min(H, yb), max(0, xa), min(W, xb)
        if yb > ya and xb > xa:
            canvas[ya:yb, xa:xb] = canvas[ya:yb, xa:xb] * (1 - alpha) + col * alpha


def darken_rect(canvas, rect, pad, alpha):
    x0, y0, w_, h_ = rect
    xa, ya = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    xb, yb = min(W, int(x0 + w_ + pad)), min(H, int(y0 + h_ + pad))
    canvas[ya:yb, xa:xb] *= (1 - alpha)


class Compositor:
    def __init__(self, tl):
        self.tl = tl
        self.fps = tl["fps"]
        self.clips = {}
        self.finished = np.load(OUT / "cards" / "finished.npy")
        self.pivot = np.load(OUT / "cards" / "pivot.npy")
        self.closing = np.load(OUT / "cards" / "closing.npy")
        self.counter_bg = np.load(OUT / "cards" / "counter_bg.npy")
        self.digits = np.load(OUT / "cards" / "digits.npy")
        self._block = None
        self._full_wall = None
        self._cells = None

    def clip(self, name):
        if name not in self.clips:
            self.clips[name] = np.load(CLIPS / f"{name}.npy", mmap_mode="r")
        return self.clips[name]

    def nes(self, name, f):
        arr = self.clip(name)
        return np.asarray(arr[int(min(max(0, math.floor(f + 1e-6)), arr.shape[0] - 1))])

    def frame(self, t):
        tl = self.tl
        canvas = np.zeros((H, W, 3), np.float32)
        if t < tl["act1_end"]:
            self.act1(canvas, t)
        elif t < tl["act2_t"]:
            overlay_rgba(canvas, self.pivot, 0, 0, smooth((t - tl["pivot_t"]) / 0.6))
        elif t < tl["reveal_t"]:
            self.act2(canvas, t)
        else:
            self.wall(canvas, t)
        return np.clip(canvas + 0.5, 0, 255).astype(np.uint8)

    # ---- Act 1: eight clears, all through the exit door on one frame ----
    def act1(self, canvas, t):
        tl, fps = self.tl, self.fps
        z, zd, tiles, t_exit = tl["zoom_t"], tl["zoom_dur"], tl["tiles"], tl["exit_t"]
        fade = 1.0 - smooth((t - (tl["act1_end"] - 1.0)) / 1.0)
        if t < z:
            place(canvas, self.nes("clear1", t * fps), FULL_RECT)
            return
        done = t >= t_exit - 1e-9
        gain = lerp(1.0, 0.45, smooth((t - t_exit) / 0.4)) if done else 1.0
        banner = smooth((t - t_exit) / 0.35) if done else 0.0
        order = list(range(1, 8)) + [0] if t < z + zd else list(range(8))   # #1 glides over the fading-in grid
        for i in order:
            tile = tiles[i]
            if i == 0:
                rect = lerp_rect(FULL_RECT, cell_rect(0), smooth((t - z) / zd))
                alpha = 1.0
            else:
                rect = cell_rect(i)
                alpha = smooth((t - z - 0.05 * i) / 0.6)
            alpha *= fade
            if alpha <= 0.001:
                continue
            f = min(tile["exit_f"] + (t - t_exit) * fps, tile["exit_f"])
            frame_border(canvas, rect, 2, (34, 34, 40), alpha)
            place(canvas, self.nes(tile["clip"], f), rect, alpha=alpha, gain=gain)
            if i == 0 and t < z + zd:            # #1 dissolves from its opening climb into its synced late climb
                early = 1.0 - smooth((t - z - 0.15) / 0.6)
                place(canvas, self.nes("clear1", t * fps), rect, alpha=early, gain=gain)
            if banner > 0:
                overlay_rgba(canvas, self.finished, int(rect[0]), int(rect[1]), banner * alpha)

    # ---- Act 2: 24 deaths, one at a time in the stationary centre box, each popping into the wall ----
    def block_tiles(self):
        if self._block is None:
            self._block = []
            for j, c in enumerate(self.tl["act2"]):
                x, y, w_, h_ = wall_rect(*wall_cell(j), WALL_S0)
                xi, yi, wi, hi = int(round(x)), int(round(y)), int(round(x + w_)) - int(round(x)), int(round(y + h_)) - int(round(y))
                img = np.zeros((hi, wi, 3), np.float32)
                place(img, self.nes(c["clip"], c["freeze_f"]), (0.0, 0.0, float(wi), float(hi)))
                self._block.append((xi, yi, img))
        return self._block

    def act2(self, canvas, t):
        clips2 = self.tl["act2"]
        for j, c in enumerate(clips2):
            if c["land_t"] <= t:
                x0, y0, img = self.block_tiles()[j]
                canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img * 0.55
        active = next((c for c in clips2 if t < c["land_t"]), None)
        if active is None:
            return
        lt = t - active["start_t"]
        f = active["freeze_f"] - max(0.0, active["play"] - lt) * self.fps
        darken_rect(canvas, CENTER_RECT, 14, 0.55)
        frame_border(canvas, CENTER_RECT, 3, (226, 232, 240), 0.85)
        place(canvas, self.nes(active["clip"], f), CENTER_RECT)

    # ---- The wall: pull back from the 24 to every failed blind run, then the closing card ----
    def cells(self):
        """[(col, row, image_getter)] for all wall cells: the Act 2 block plus every other failure from the pool."""
        if self._cells is None:
            frames = np.load(OUT / "wall" / "wall.npy", mmap_mode="r")
            block = {wall_cell(j): (lambda c=c: self.nes(c["clip"], c["freeze_f"])) for j, c in enumerate(self.tl["act2"])}
            rest = [(cc, rr) for rr in range(WALL_ROWS) for cc in range(WALL_COLS) if (cc, rr) not in block]
            self._cells = [(cc, rr, g) for (cc, rr), g in block.items()]
            self._cells += [(cc, rr, (lambda k=k: np.asarray(frames[k]))) for k, (cc, rr) in enumerate(rest[: len(frames)])]
        return self._cells

    def full_wall(self):
        if self._full_wall is None:
            img = np.zeros((H, W, 3), np.float32)
            for cc, rr, g in self.cells():
                place(img, g(), wall_rect(cc, rr, 1.0))
            self._full_wall = img
        return self._full_wall

    def wall_scale(self, t):
        u = smooth((t - self.tl["wall_zoom_t"]) / self.tl["wall_zoom_dur"])
        return math.exp(math.log(WALL_S0) * (1.0 - u))

    def draw_counter(self, canvas, value, alpha):
        if alpha <= 0.001:
            return
        bh, bw = self.counter_bg.shape[:2]
        x0, y0 = (W - bw) // 2, (H - bh) // 2
        overlay_rgba(canvas, self.counter_bg, x0, y0, alpha)
        digits = str(int(value))
        dh, dw = self.digits.shape[1:3]
        dx = (W - dw * len(digits)) // 2
        for k, ch in enumerate(digits):
            overlay_rgba(canvas, self.digits[int(ch)], dx + k * dw, y0 + 22, alpha)

    def wall(self, canvas, t):
        tl = self.tl
        zt, a3 = tl["wall_zoom_t"], tl["act3_t"]
        if t < zt:                                   # the finished 24-death wall brightens
            g = lerp(0.55, 1.0, smooth((t - tl["reveal_t"]) / 0.5))
            for x0, y0, img in self.block_tiles():
                canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img * g
            return
        s = self.wall_scale(t)
        gain = 1.0 if t < a3 else lerp(1.0, 0.27, smooth((t - a3) / 1.0))
        if s <= 1.0 + 1e-6:
            canvas += self.full_wall() * gain
        else:
            for cc, rr, g in self.cells():
                r = wall_rect(cc, rr, s)
                if r[0] + r[2] > 0 and r[0] < W and r[1] + r[3] > 0 and r[1] < H:
                    place(canvas, g(), r, gain=gain)
        shown = sum(1 for cc, rr, _g in self.cells()
                    if 0 <= wall_rect(cc, rr, s)[0] + wall_rect(cc, rr, s)[2] / 2 <= W
                    and 0 <= wall_rect(cc, rr, s)[1] + wall_rect(cc, rr, s)[3] / 2 <= H)
        counter_alpha = smooth((t - zt) / 0.3) * (1.0 - smooth((t - a3) / 0.6))
        self.draw_counter(canvas, shown, counter_alpha)
        overlay_rgba(canvas, self.closing, 0, 0, smooth((t - a3 - 0.4) / 0.8))
        canvas *= 1.0 - smooth((t - (tl["end_t"] - 1.0)) / 1.0)


def _render_chunk(task):
    idx, f0, f1, path = task
    tl = json.loads((OUT / "timeline.json").read_text())
    comp = Compositor(tl)
    import subprocess
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", "937978/15607", "-i", "-", "-c:v", "libx264", "-preset", "fast",
                             "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "2", "-an", str(path)], stdin=subprocess.PIPE)
    for f in range(f0, f1):
        pipe.stdin.write(comp.frame(f / tl["fps"]).tobytes())
    pipe.stdin.close()
    if pipe.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on chunk {idx}")
    return idx, f1 - f0


def cmd_render(opts):
    import subprocess
    tl = json.loads((OUT / "timeline.json").read_text())
    n = int(round(tl["end_t"] * tl["fps"]))
    if "at" in opts:      # stills for inspection
        comp = Compositor(tl)
        insp = OUT / "inspect"
        insp.mkdir(exist_ok=True)
        for s in opts["at"].split(","):
            img = comp.frame(float(s))
            (insp / f"still_{float(s):07.2f}.ppm").write_bytes(f"P6 {W} {H} 255\n".encode() + img.tobytes())
        print("stills written to", insp)
        return
    workers = int(opts.get("workers", 14))
    parts = OUT / "render_parts"
    parts.mkdir(exist_ok=True)
    bounds = np.linspace(0, n, workers * 2 + 1).astype(int)
    tasks = [(i, int(bounds[i]), int(bounds[i + 1]), parts / f"part{i:03d}.mp4") for i in range(len(bounds) - 1)]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for idx, cnt in pool.map(_render_chunk, tasks):
            print(f"chunk {idx} done ({cnt} frames, {time.time() - t0:.0f}s)", flush=True)
    (parts / "concat.txt").write_text("".join(f"file '{p}'\n" for *_, p in tasks))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(parts / "concat.txt"),
                    "-c", "copy", str(OUT / "video_only.mp4")], check=True)
    print(f"wrote {OUT / 'video_only.mp4'}: {n} frames in {time.time() - t0:.0f}s")


# --------------------------------------------- mux (run under uv: numpy scipy soundfile pedalboard) ---------------------------------------------

def _srt_time(s):
    ms = int(round(s * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_captions(tl, path):
    """One caption per sentence when the Whisper word count matches the display text, else one per cue."""
    import re
    entries = []
    for cue in tl["voice_cues"]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cue["display_text"]) if s.strip()]
        words = cue["words"]
        counts = [len(s.split()) for s in sentences]
        if sum(counts) == len(words) and len(sentences) > 1:
            k = 0
            for s, c in zip(sentences, counts):
                entries.append((cue["start"] + words[k]["start"], cue["start"] + words[k + c - 1]["end"] + 0.25, s))
                k += c
        else:
            entries.append((cue["start"] + words[0]["start"], cue["start"] + words[-1]["end"] + 0.3, cue["display_text"]))
    lines = []
    for i, (a, b, text) in enumerate(entries, 1):
        if i < len(entries):
            b = min(b, entries[i][0] - 0.05)
        lines.append(f"{i}\n{_srt_time(a)} --> {_srt_time(b)}\n{text}\n")
    path.write_text("\n".join(lines))
    return len(entries)


class SfxSynth:
    """Rebuild a clip's sound effects from the game's own per-frame sound log ($0388/$0389/$038B/$038C 'SFX playing'
    bits) using clean samples of each effect recorded in isolation (sfxlib). Each effect starts on the frame the
    game started it and is cut when the game cut it (its bit cleared, or another effect took the channel)."""

    def __init__(self, sr):
        from scipy import signal
        import soundfile as sf
        self.sr, self.signal, self.sf = sr, signal, sf
        self.lib = {k: v for k, v in json.loads((OUT / "sfxlib" / "library.json").read_text()).items() if isinstance(v, dict)}
        self.samples, self.events = {}, {}

    def sample(self, key):
        if key not in self.samples:
            data, rate = self.sf.read(str(OUT / "sfxlib" / f"{key}.wav"), dtype="float32")
            data = data - data[: int(0.002 * rate)].mean(axis=0)
            g = math.gcd(self.sr, int(rate))
            self.samples[key] = self.signal.resample_poly(data, self.sr // g, int(rate) // g, axis=0).astype(np.float32)
        return self.samples[key]

    def clip_events(self, clip):
        if clip in self.events:
            return self.events[clip]
        S = np.load(CLIPS / f"{clip}_snd.npy").astype(np.int32)
        ev = []
        for i in range(1, len(S)):
            rises = {(c, 1 << k) for c in SFX_CONT for k in range(8) if (S[i, c] & ~S[i - 1, c]) & (1 << k)}
            while rises:
                c, b = min(rises)
                key = f"{0x300 + c:04x}_{b:02x}"
                entry = self.lib.get(key)
                covered = {(c, b)}
                if entry:
                    covered |= {(cc, bb) for cc, bb in entry["sets"]} & rises
                rises -= covered
                if not entry or not entry["loud_frames"]:
                    continue
                end = i + 1
                while end < len(S) and S[end, c] & b:
                    end += 1
                for j in range(i + 1, end):               # another effect taking this channel cuts this one
                    if S[j, c] & ~S[j - 1, c] & ~b:
                        end = j
                        break
                natural = entry["loud_frames"][1] + 1
                ran = end - i
                stop = i + (natural if ran >= (entry["flag_frames"][1] if entry["flag_frames"] else 0) else ran + 2)
                ev.append((i, key, stop))
        self.events[clip] = ev
        return ev

    def render(self, clip, f0, f1, fps):
        n = int(round((f1 - f0) / fps * self.sr))
        out = np.zeros((n, 2), np.float32)
        for i, key, stop in self.clip_events(clip):
            if stop <= f0 or i >= f1:
                continue
            smp = self.sample(key)
            length = min(len(smp), int((stop - i) / fps * self.sr))
            seg = smp[:length].copy()
            fl = min(len(seg), int(0.005 * self.sr))
            if fl:
                seg[-fl:] *= np.linspace(1, 0, fl, dtype=np.float32)[:, None]
            d0 = int(round((i - f0) / fps * self.sr))
            s0 = max(0, -d0)
            d0 = max(0, d0)
            cnt = min(len(seg) - s0, n - d0)
            if cnt > 0:
                out[d0:d0 + cnt] += seg[s0:s0 + cnt]
        return out


def cmd_mux(opts):
    import subprocess
    import soundfile as sf
    from scipy import signal
    sys.path.insert(0, str(TOOLS_DIR))
    import mastering
    sr = mastering.SR
    tl = json.loads((OUT / "timeline.json").read_text())
    video = OUT / "video_only.mp4"
    total = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                           "default=noprint_wrappers=1:nokey=1", str(video)]).decode().strip())
    n = int(round(total * sr))

    cache = {}
    def clip_audio(rel):
        if rel not in cache:
            data, rate = sf.read(str(OUT / rel), dtype="float32")
            g = math.gcd(sr, int(rate))
            cache[rel] = signal.resample_poly(data, sr // g, int(rate) // g, axis=0).astype(np.float32)
        return cache[rel]

    synth = SfxSynth(sr)
    game = np.zeros((n, 2), np.float32)
    for seg in tl["game_segments"]:
        if seg["kind"] == "sfx":
            src = synth.render(seg["clip"], seg["f0"], seg["f1"], tl["fps"])
            s0, d0, cnt = 0, int(round(seg["dst_t0"] * sr)), len(src)
        else:
            src = clip_audio(seg["src"])
            s0, d0, cnt = int(round(seg["src_t0"] * sr)), int(round(seg["dst_t0"] * sr)), int(round(seg["dur"] * sr))
        if s0 < 0:
            d0, cnt, s0 = d0 - s0, cnt + s0, 0
        cnt = min(cnt, len(src) - s0, n - d0)
        if cnt <= 0:
            continue
        ts, gs = zip(*seg["env"])
        env = np.interp(np.arange(cnt) / sr, ts, gs).astype(np.float32)
        game[d0:d0 + cnt] += src[s0:s0 + cnt] * env[:, None] * GAME_GAIN
    sf.write(str(OUT / "game.wav"), game, sr, subtype="FLOAT")

    voice = mastering.make_room_tone_48k(n, level_db=-56.0, seed=77)
    for cue in tl["voice_cues"]:
        clip, _ = sf.read(cue["wav"], dtype="float32")
        if clip.ndim == 1:
            clip = np.column_stack([clip, clip])
        s0 = int(round(cue["start"] * sr))
        s1 = min(n, s0 + len(clip))
        voice[s0:s1] += clip[:s1 - s0]
    sf.write(str(OUT / "voice.wav"), np.clip(voice, -0.98, 0.98), sr, subtype="PCM_16")

    premix = game + voice
    tail = int(0.85 * sr)
    premix[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)[:, None]
    # Linear loudness normalization: gain to -14 LUFS, transparent look-ahead peak limiting, re-trim, verify.
    def measure(path):
        out = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true",
                              "-f", "null", "-"], capture_output=True, text=True).stderr
        summ = out[out.rindex("Summary:"):]
        i_val = float(summ.split("I:")[1].split("LUFS")[0])
        tp = float(summ.split("Peak:")[1].split("dBFS")[0])
        return i_val, tp

    def peak_limit(x, ceiling_db):
        from scipy.ndimage import minimum_filter1d, uniform_filter1d
        ceil = 10 ** (ceiling_db / 20)
        need = np.minimum(1.0, ceil / np.maximum(np.abs(x).max(axis=1), 1e-9))
        look = int(0.004 * sr)
        g = minimum_filter1d(need, size=2 * look + 1)
        g = uniform_filter1d(g, size=look)
        rel = int(0.08 * sr)                     # slower recovery after limiting, never above the safe envelope
        g = np.minimum(g, minimum_filter1d(uniform_filter1d(g, size=rel), size=1))
        return (x * g[:, None]).astype(np.float32), float((g < 0.999).mean())

    pre = OUT / "premix_48k.wav"
    sf.write(str(pre), premix, sr, subtype="FLOAT")
    i0, tp0 = measure(pre)
    x = premix * 10 ** ((-14.0 - i0) / 20)
    x, limited = peak_limit(x, -2.0)
    sf.write(str(pre), x, sr, subtype="FLOAT")
    i1, _ = measure(pre)
    x = peak_limit(x * 10 ** ((-14.0 - i1) / 20), -2.0)[0]
    sf.write(str(OUT / "master.wav"), x, sr, subtype="PCM_24")
    i2, tp2 = measure(OUT / "master.wav")
    stats = {"input_i": i0, "input_tp": tp0, "limited_share": round(limited, 5), "master_i": i2, "master_tp": tp2}
    print("loudness:", json.dumps(stats))

    srt = OUT / "captions.srt"
    count = write_captions(tl, srt)
    final = OUT / "kid-icarus-ep2-eight-blind-clears.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(OUT / "master.wav"), "-i", str(srt),
                    "-map", "0:v:0", "-map", "1:a:0", "-map", "2:s:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-ar", "48000", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-movflags", "+faststart",
                    str(final)], check=True)
    print(f"wrote {final} ({final.stat().st_size / 1e6:.1f} MB, {total:.2f}s); {count} captions; loudnorm input {stats.get('input_i')} LUFS")



def _wall_chunk(task):
    """Freeze frames of a chunk of failed attempts of one checkpoint, as the death wall shows them."""
    ckpt, rows = task
    env, model = _load(ckpt)
    emu = env.emulator
    orig = emu.step
    out = []
    try:
        for row in rows:
            last = []

            def keep(buttons=(), n=1):
                for _ in range(n):
                    orig(buttons, 1)
                    last.append(emu.screen())
                    del last[:-3]

            def start():
                last.clear()
                emu.step = keep
            try:
                s = _play(env, model, row["seed"], after_reset=start)
            finally:
                emu.step = orig
            if (s["outcome"], s["climbed"]) != (row["outcome"], row["climbed"]):
                raise RuntimeError(f"{ckpt} seed {row['seed']}: replay {s['outcome']}/{s['climbed']} != scan")
            if s["outcome"] == "hp_death":           # the arms-up death pose, 3 frames after the death is reported
                for _ in range(4):
                    orig((), 1)
                frame = emu.screen()
            elif s["outcome"] == "fell":             # Pit just barely visible above the bottom edge
                frame = last[-2]
            else:                                    # ran out of time: the last moment of the attempt
                frame = last[-1]
            out.append((row, frame))
    finally:
        env.close()
    return out


def cmd_wallcap(opts):
    """Every failed blind attempt in scan.json that Act 2 does not already show, shuffled, as wall frames."""
    import random
    scan = json.loads((OUT / "scan.json").read_text())
    plan = {p["name"]: (p["ckpt"], p["seed"]) for p in json.loads((OUT / "capture_plan.json").read_text())}
    used = {plan[n] for n in [FALL_CLIP] + DEATH_ORDER[: len(ACT2_SCHEDULE) - 1]}
    fails = [r for r in scan if r["outcome"] != "cleared" and (r["ckpt"], r["seed"]) not in used]
    random.Random(int(opts.get("seed", 7))).shuffle(fails)
    by_ckpt = {}
    for k, r in enumerate(fails):
        by_ckpt.setdefault(r["ckpt"], []).append((k, r))
    tasks = []
    for ckpt, items in by_ckpt.items():
        for i in range(0, len(items), 12):
            tasks.append((ckpt, [dict(r, order=k) for k, r in items[i:i + 12]]))
    wall_dir = OUT / "wall"
    wall_dir.mkdir(exist_ok=True)
    frames = np.lib.format.open_memmap(wall_dir / "wall.npy", mode="w+", dtype=np.uint8, shape=(len(fails), 224, 240, 3))
    meta = [None] * len(fails)
    t0 = time.time()
    with ProcessPoolExecutor(int(opts.get("workers", 14)), mp_context=multiprocessing.get_context("spawn")) as pool:
        for chunk in pool.map(_wall_chunk, tasks):
            for row, frame in chunk:
                frames[row["order"]] = frame
                meta[row["order"]] = {k: row[k] for k in ("ckpt", "seed", "outcome", "climbed", "killer")}
    frames.flush()
    (wall_dir / "wall.json").write_text(json.dumps(meta))
    from collections import Counter
    print(f"wall: {len(fails)} failed blind runs (+{len(used)} shown in Act 2) in {time.time() - t0:.0f}s; "
          f"{dict(Counter(m['outcome'] for m in meta))}")

# --------------------------------------------- SFX library (rebuilding each clip's sound effects) ---------------------------------------------

SFX_CONT = (0x88, 0x89, 0x8B, 0x8C)       # per-channel "SFX playing" bytes in page $03: noise, square 1, triangle, multi
SFX_INIT = {0x88: 0x80, 0x89: 0x81, 0x8B: 0x83, 0x8C: 0x84}


def cmd_sfxsurvey(opts):
    """Which SFX bytes/values the filmed clips use (from the per-frame sound-page log)."""
    from collections import Counter
    seen = {c: Counter() for c in SFX_CONT}
    for p in sorted(CLIPS.glob("*_snd.npy")):
        if p.name.startswith("t_"):
            continue
        S = np.load(p)
        for c in SFX_CONT:
            col = S[:, c]
            for i in range(1, len(col)):
                if col[i] and col[i] != col[i - 1]:
                    seen[c][int(col[i])] += 1
    print(json.dumps({f"{0x300 + c:04x}": dict(v) for c, v in seen.items()}))


def _music_stop(mem):
    """Hold the music engine at 'no track' without the pause path (which would also stop SFX)."""
    mem.assign(0x038D, "|u1", 0)
    mem.assign(0x0385, "|u1", 0)


def cmd_sfxlib(opts):
    """Record each SFX in isolation: from a state with the music stopped, raise one init bit and record until it ends."""
    env, _ = _load("071@60")
    emu = env.emulator
    fps = emu.frame_rate()
    env.reset(seed=0)
    mem = emu._data.memory
    pre = []
    for i in range(150):            # stop the music; a pause/unpause pair makes the engine silence all channels
        _music_stop(mem)
        if i in (20, 40):
            mem.assign(0x0380, "|u1", 0x01)
        emu.step((), 1)
        c = emu.audio().astype(np.float32)
        pre.append(float(np.sqrt(((c - c.mean(axis=0)) ** 2).mean())))
    quiet = emu.save()
    lib = {"quiet_ac_last30": round(20 * math.log10(np.mean(pre[-30:]) + 1), 1)}
    LIB = OUT / "sfxlib"
    LIB.mkdir(exist_ok=True)
    for cont, init in SFX_INIT.items():
        for bit in range(8):
            v = 1 << bit
            if init == 0x80 and bit == 0:
                continue                                  # $0380 bit 0 is the pause request
            emu.load(quiet)
            chunks, flags, sets = [], [], set()
            for i in range(300):
                _music_stop(mem)
                if i == 0:
                    mem.assign(0x300 + init, "|u1", v)
                emu.step((), 1)
                chunks.append(emu.audio().astype(np.int16))
                m = emu.memory()[0]
                flags.append(int(m[0x300 + cont]) & v)
                if i < 2:
                    sets |= {(c, int(m[0x300 + c]) & (1 << k)) for c in SFX_CONT for k in range(8) if m[0x300 + c] & (1 << k)}
            fr = [float(np.sqrt(((c - c.mean(axis=0)) ** 2).mean())) for c in (x.astype(np.float32) for x in chunks)]
            active = [i for i, f in enumerate(flags) if f]
            loud = [i for i, x in enumerate(fr) if x > 20]
            key = f"{0x300 + cont:04x}_{v:02x}"
            lib[key] = {"cont": cont, "bit": v, "flag_frames": [active[0], active[-1]] if active else None,
                        "loud_frames": [loud[0], loud[-1]] if loud else None,
                        "sets": sorted([c, b] for c, b in sets)}
            _write_wav(LIB / f"{key}.wav", chunks, fps)
    (LIB / "library.json").write_text(json.dumps(lib, indent=1))
    env.close()
    print(json.dumps(lib))



def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    opts = dict(a.split("=", 1) for a in args[1:] if "=" in a)
    cmd = args[0]
    if cmd == "scan":
        cmd_scan(opts)
    elif cmd == "capture":
        cmd_capture(opts)
    elif cmd == "frames":
        cmd_frames(opts)
    elif cmd == "timeline":
        cmd_timeline(opts)
    elif cmd == "cards":
        cmd_cards(opts)
    elif cmd == "render":
        cmd_render(opts)
    elif cmd == "mux":
        cmd_mux(opts)
    elif cmd == "bed":
        cmd_bed(opts)
    elif cmd == "wallcap":
        cmd_wallcap(opts)
    elif cmd == "sfxsurvey":
        cmd_sfxsurvey(opts)
    elif cmd == "sfxlib":
        cmd_sfxlib(opts)
    else:
        raise SystemExit(f"unknown subcommand {cmd}")


if __name__ == "__main__":
    main()
