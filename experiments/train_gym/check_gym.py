"""Checks the gym's training setup does what was agreed, before anything is trained in it.

Run from the repository root:
    venv/bin/python -m experiments.train_gym.check_gym [quick] [pool=NAME or A+B] [view=two|wide|wide-full] [kinds=all or A,B] [workers=N]

Nothing learns here and no player is made. It uses the pool of proven levels
called "sample", or the one named. Each check prints one line, PASS or FAIL,
and the script ends with how many failed. With "quick" it plays 3 proofs of
each kind and not all of them. Every input is fixed or seeded (seed 0).

What it checks, each with an example that must be caught:

1. The level in the game is the one the proof is of; a proof given the wrong
   seed is refused.
2. Pay, with made-up readings: a floor further along pays 1, skipped floors are
   paid for, going back pays nothing, passing a floor in the air pays nothing,
   the top of the door pays nothing, a point of health costs 1, a fall costs
   the setting `fall` (3 in 027 and 028, 0 since D-039), the door pays the
   bonus; running out of time costs `out_of_time`; the pays of 026, 027 and
   028 are caught (D-039); with end_at_first_hit on, the first hit ends the
   attempt; kills pay per_kill, at most 4 a floor (run C).
3. Pay, in the game: each proof's own buttons, played through the environment,
   are paid exactly 1 for each floor after the first and the door bonus, lose
   no health, and end at the door.
4. Endings: pressing nothing ends on time and costs `out_of_time`; walking off
   an edge ends as a fall and costs `fall`; with end_at_first_hit on, enemies
   and no buttons, the attempt ends as a hit on the choice health first falls.
5. Part-way starts: he is left standing on the floor asked for or a later one,
   still there a second later, at full health; the checker can finish the
   level from there; about half of attempts begin at the true start, and all
   of them when the setting is turned off.
6. Crouch is on: a crouch choice on a thin floor drops him; the same wait
   without crouch does not.
7. The record of seeds: two pools never share a seed; a record in which they
   do is caught; a pool kept for checks or for testing is refused to a
   training run; a training pool may be given to a second run, as every run
   starts as a fresh player, and both are recorded.
8. The view (the settings' one, or view=): the "wide" view sends the same
   shapes as "two", the same far picture, and a near picture centred on the
   same point; one cut 2 pixels off is caught; the "wide-full" view holds the
   "two" view's picture in its middle, pixel for pixel, and is the "wide"
   picture at full detail; one cut 1 pixel off is caught; an unknown view is
   refused.
9. No-fall levels: none of 50 has a way to fall to his death; one with a
   piece of ground taken out, a thin floor in the ground, or a gap in a
   wall is caught.
10. The "map" view: the solid boxes of the map
    lie on what the game draws, best with no shift at all (of 0, 1, 2 and 4
    pixels up, down, left and right); a map moved one box up, down, left or
    right is caught; boxes off the screen show nothing else; the box above a
    floor he stood on is marked "stood here".
11. How fast it runs.

Checks 3 and 5 play many levels, and are shared out among several game
processes, as ready.py does: all the computer's cores unless workers=N says
otherwise (workers=1 plays them in this process, as before 2026-10-16). Each
process opens the same setup, and the results are gathered in the order of
the pool, so the report is the same whatever the number.
"""

import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from experiments.fake_levels import gym_maker, gym_prove, level as levels
from experiments.fake_levels.generate import standing_altitude
from experiments.fake_levels.prove import Climber, altitude
from experiments.train_gym.env import LEAD_IN, GymEnv, frames_of, proven_level
from experiments.train_gym import pool as pools
from experiments.train_gym.pay import DOOR, FELL, HIT, HURT, TIME, Pay, floors_under, order_problems, platform_under
from src import state as states

HERE = Path(__file__).parent
POOLS_FOR_CHECK = Path(__file__).resolve().parent / "pools"
NOTHING, CROUCH, LEFT, RIGHT = (0, 0, 0, 0), (0, 2, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0)   # choices of the 36
failures = []


def report(passed, what):
    print(("PASS  " if passed else "FAIL  ") + what, flush=True)
    if not passed:
        failures.append(what)


def standing(platform, health=7, status=states.PLAYING, stage=0, higher=0):
    """A made-up reading of Pit standing on a platform, or `higher` pixels above it."""
    up = standing_altitude(platform) + higher
    climbed = max(0, up - 200)
    return states.GameState(health=health, x=platform.column * 16 + 4, y=240 - (up - climbed), height=climbed, status=status, stage=stage)


def made_up_readings(settings):
    level = gym_maker.make_level("long-jumps", 0)   # this kind has no floors that touch, so each reading is on one floor only
    floors, door = level.floors, level.platforms[-1]

    def paid(*readings, reached=0):
        pay = Pay(level, settings, readings[0], reached)
        return [pay.after(reading) for reading in readings[1:]], pay

    got, _ = paid(standing(floors[0]), standing(floors[0]), standing(floors[1]), standing(floors[1]))
    report(got == [0, 0, 1], f"standing still pays 0, the next floor pays 1 once he is at rest on it (paid {got})")
    got, _ = paid(standing(floors[1]), standing(floors[4]), standing(floors[4]), reached=1)
    report(got == [0, 3], f"from floor 1 to floor 4 pays 3: skipped floors are paid for (paid {got})")
    got, _ = paid(standing(floors[4]), standing(floors[2]), standing(floors[2]), standing(floors[4]), standing(floors[4]), reached=4)
    report(got == [0, 0, 0, 0], f"going back and coming forward again pays nothing (paid {got})")
    got, _ = paid(standing(floors[0]), standing(floors[3], higher=9), standing(floors[3]), standing(floors[3], higher=-9))
    report(got == [0, 0, 0], f"passing a floor's height in the air pays nothing (paid {got})")
    got, pay = paid(standing(floors[-1]), standing(door), standing(door), reached=len(floors) - 1)
    report(got == [0, 0] and pay.ended is None, f"standing on top of the door pays nothing and ends nothing (paid {got})")
    got, pay = paid(standing(floors[0]), standing(floors[0], health=5), standing(floors[0], health=5))
    report(got == [-2, 0] and pay.health_lost == 2, f"health 7 to 5 costs 2, once (paid {got})")
    got, pay = paid(standing(floors[0]), standing(floors[0], status=states.DYING))
    fall = settings.get("fall", 0.0)
    report(got == [-fall] and pay.ended == FELL, f"a fall costs {fall} and ends the attempt as a fall (paid {got}, ended {pay.ended})")
    got, pay = paid(standing(floors[0], health=2), standing(floors[0], health=0, status=states.DYING))
    report(got == [-2] and pay.ended == HURT, f"health brought to nothing costs the 2 points lost and nothing more (paid {got})")
    got, pay = paid(standing(floors[-1]), standing(floors[-1], stage=1, status=states.OTHER), reached=len(floors) - 1)
    report(got == [settings["door"]] and pay.ended == DOOR, f"the door pays the bonus of {settings['door']} (paid {got})")
    first_hit(level, settings)
    paid_kills(level, settings)


class Uncapped(Pay):
    """A pay that pays every kill, as if the cap were never built: the check below must catch it."""

    def killed(self):
        return self.settings.get("per_kill", 0.0)


def kill_pay(pay_class, level, settings):
    """Kills paid 0.2, at most 4 a floor: five kills on floor 0, a new floor, a kill, back to floor 0, two kills."""
    floors = level.floors
    pay = pay_class(level, dict(settings, per_kill=0.2, kills_paid_per_floor=4), standing(floors[0]))
    got = [pay.killed() for _ in range(5)]
    pay.after(standing(floors[1]))
    pay.after(standing(floors[1]))
    got.append(pay.killed())
    pay.after(standing(floors[0]))
    pay.after(standing(floors[0]))
    got += [pay.killed() for _ in range(4)]
    return got


def paid_kills(level, settings):
    """The setting per_kill (run C, experiment 030), with made-up readings."""
    got = kill_pay(Pay, level, settings)
    report(got == [0.2, 0.2, 0.2, 0.2, 0.0, 0.2, 0.2, 0.2, 0.2, 0.0],
           f"kills pay 0.2, at most 4 a floor; a new floor starts a new count and going back down does not (paid {got})")
    got = kill_pay(Uncapped, level, settings)
    report(got != [0.2, 0.2, 0.2, 0.2, 0.0, 0.2, 0.2, 0.2, 0.2, 0.0], f"a pay with no cap on kills is caught (paid {got})")
    pay = Pay(level, dict(settings, per_kill=0.0), standing(level.floors[0]))
    report(pay.killed() == 0.0, "with per_kill at 0, a kill pays nothing, as before")


class CarriesOn(Pay):
    """A pay that ignores end_at_first_hit, as if the setting were never built: the check below must catch it."""

    def __init__(self, level, settings, reading, reached=0):
        super().__init__(level, dict(settings, end_at_first_hit=False), reading, reached)


def ends_at_first_hit(pay_class, level, settings):
    """With end_at_first_hit on: does the first point of health lost end the attempt as a hit, paid only its cost?"""
    floors = level.floors
    pay = pay_class(level, dict(settings, end_at_first_hit=True), standing(floors[0]))
    got = [pay.after(standing(floors[0])), pay.after(standing(floors[0], health=5))]
    return got == [0, -2] and pay.ended == HIT and pay.health_lost == 2, got, pay.ended


def first_hit(level, settings):
    """The setting end_at_first_hit (experiment 026), with made-up readings."""
    ok, got, ended = ends_at_first_hit(Pay, level, settings)
    report(ok, f"with end_at_first_hit on, health 7 to 5 ends the attempt as a hit and costs 2 (paid {got}, ended {ended})")
    ok, got, ended = ends_at_first_hit(CarriesOn, level, settings)
    report(not ok, f"a pay that carries on after the first hit is caught (paid {got}, ended {ended})")
    floors = level.floors
    pay = Pay(level, dict(settings, end_at_first_hit=True), standing(floors[0], health=2))
    got = pay.after(standing(floors[0], health=0, status=states.DYING))
    report(got == -2 and pay.ended == HURT, f"with it on, a hit that kills still ends as hurt, not hit (paid {got}, ended {pay.ended})")
    pay = Pay(level, dict(settings, end_at_first_hit=True), standing(floors[0]))
    got = pay.after(standing(floors[0], status=states.DYING))
    report(got == -settings.get("fall", 0.0) and pay.ended == FELL,
           f"with it on, a fall at full health still ends as a fall (paid {got}, ended {pay.ended})")
    pay = Pay(level, settings, standing(floors[0]))
    got = pay.out_of_time()
    report(got == -settings.get("out_of_time", 0.0) and pay.ended == TIME, f"running out of time costs {-got} (ended {pay.ended})")
    report(not order_problems(settings), f"a fall's cost is the rest of the level (D-039): {order_problems(settings) or 'no extra cost, hits do not end attempts'}")
    for name, broken in (("027's", dict(settings, fall=3.0, out_of_time=3.0, end_at_first_hit=True)),
                         ("028's", dict(settings, fall=3.0, out_of_time=3.0)), ("026's", dict(settings, end_at_first_hit=True))):
        report(order_problems(broken), f"{name} pay is caught ({order_problems(broken)})")


def play_proof(env, line):
    """Play a proof's buttons through the environment from the true start. Gives (what was paid, how it ended)."""
    env.reset(options={"kind": line["kind"], "seed": line["seed"], "start": 0})
    pressed, every, total = frames_of(line), env.config["frames_per_step"], 0.0
    for frame in range(LEAD_IN, len(pressed), every):
        for buttons in pressed[frame:frame + every]:
            env.emulator.step(buttons)
        _, reward, ended, cut_off, _ = env.judge()
        total += reward
        if ended or cut_off:
            break
    return total, env.pay.ended


def wrong_proofs(env, lines):
    """Play each proof through the environment. Gives a line for each that was not paid as owed."""
    wrong = []
    for line in lines:
        level = proven_level(line)
        total, ended = play_proof(env, line)
        owed = len(level.floors) - 1 + env.config["reward"]["door"]
        if (total, ended, env.pay.health_lost) != (owed, DOOR, 0):
            wrong.append(f"{line['kind']} seed {line['seed']}: paid {total}, owed {owed}, ended {ended}, health lost {env.pay.health_lost}")
    return wrong


def proofs_through_the_environment(env, lines, workers):
    wrong = [line for part in shared_out(env, wrong_proofs, [lines[first:first + PROOFS_A_TASK]
                                                             for first in range(0, len(lines), PROOFS_A_TASK)], workers)
             for line in part]
    report(not wrong, f"{len(lines)} proofs played through the environment: each paid 1 a floor after the first and the door bonus, "
                      f"unhurt, ending at the door" + "".join("\n        " + line for line in wrong[:10]))


def endings(env, lines):
    line = lines[0]
    env.reset(options={"kind": line["kind"], "seed": line["seed"], "start": 0})
    total, cut_off, ended = 0.0, False, False
    while not (ended or cut_off):
        _, reward, ended, cut_off, info = env.step(NOTHING)
        total += reward
    seconds = env.steps * env.config["frames_per_step"] / 60
    owed = -env.config["reward"].get("out_of_time", 0.0)
    report(cut_off and not ended and total == owed and env.pay.ended == TIME,
           f"pressing nothing ends on time, after {seconds:.0f} seconds, and costs {-owed} (paid {total}, ended {env.pay.ended})")
    found = None
    for line in lines[:20]:
        for choice in (LEFT, RIGHT):
            env.reset(options={"kind": line["kind"], "seed": line["seed"], "start": 0})
            total, cut_off, ended = 0.0, False, False
            while not (ended or cut_off):
                _, reward, ended, cut_off, info = env.step(choice)
                total += reward
            if env.pay.ended == FELL and found is None:
                found = (line, total, ended, info["episode_summary"])
    fall = env.config["reward"].get("fall", 0.0)
    report(found is not None and found[2] and found[1] == found[3]["reached"] - fall,
           f"walking off an edge ends the attempt as a fall and costs {fall}" +
           (f" ({found[0]['kind']} seed {found[0]['seed']}: reached floor {found[3]['reached']}, paid {found[1]})" if found else " (no level was found where he falls)"))


def hit_in_game(env, lines):
    """end_at_first_hit in the game (experiment 026): with enemies on and no buttons pressed, find an attempt in which
    an enemy comes to him and he loses health (random buttons nearly always fall first). With the setting on it must end on the very choice where health first falls; played again
    with the setting off, the same choices must carry on past that point."""
    def play(line, on, steps=None):
        env.config["reward"]["end_at_first_hit"] = on
        env.reset(seed=line["seed"], options={"kind": line["kind"], "seed": line["seed"], "start": 0, "enemies": True})
        health, first_drop, ended, cut_off = env.reading.health, None, False, False
        while not (ended or cut_off) and (steps is None or env.steps < steps):
            _, _, ended, cut_off, _ = env.step(NOTHING)
            if first_drop is None and env.reading.health < health:
                first_drop = env.steps
        return first_drop, env.steps, env.pay.ended
    before = env.config["reward"].get("end_at_first_hit", False)
    try:
        for line in lines[:40]:
            first_drop, last, ended = play(line, True)
            if first_drop is None or ended == HURT:
                continue
            report(ended == HIT and last == first_drop,
                   f"with end_at_first_hit on, an attempt with enemies ends as a hit on the choice where health first falls "
                   f"({line['kind']} seed {line['seed']}: health fell at choice {first_drop}, ended {ended} at choice {last})")
            again, last, ended = play(line, False, steps=first_drop + 1)
            report(again == first_drop and ended is None,
                   f"with it off, the same choices lose health at the same choice and carry on (fell at {again}, ended {ended})")
            return
        report(False, "end_at_first_hit in the game: no attempt of 40 standing still lost health without dying")
    finally:
        env.config["reward"]["end_at_first_hit"] = before


def kills_in_game(env, lines):
    """per_kill in the game (run C, experiment 030): with enemies on and seeded random buttons, find an attempt with a
    kill; played again with the same buttons and per_kill at 0.2, each step pays the same plus 0.2 for each paid kill."""
    def play(line, each):
        env.config["reward"]["per_kill"] = each
        random = np.random.default_rng(line["seed"])
        env.reset(seed=line["seed"], options={"kind": line["kind"], "seed": line["seed"], "start": 0, "enemies": True})
        rewards, kill_steps, ended, cut_off = [], [], False, False
        while not (ended or cut_off) and env.steps < 600:
            before = env.kills
            _, reward, ended, cut_off, _ = env.step(random.integers(env.action_space.nvec))
            rewards.append(reward)
            if env.kills > before:
                kill_steps.append(len(rewards) - 1)
        return rewards, kill_steps
    before = env.config["reward"].get("per_kill", 0.0)
    try:
        for line in lines[:60]:
            off, kills = play(line, 0.0)
            if not kills:
                continue
            on, kills_again = play(line, 0.2)
            extra = [round(b - a, 6) for a, b in zip(off, on)]
            paid = [step for step, value in enumerate(extra) if value]
            report(kills_again == kills and len(on) == len(off) and set(paid) <= set(kills) and paid
                   and all(extra[step] == 0.2 for step in paid),
                   f"with per_kill 0.2, the same buttons pay 0.2 more on the choice of a kill and the same elsewhere "
                   f"({line['kind']} seed {line['seed']}: kills at choices {kills}, paid at {paid})")
            return
        report(False, "per_kill in the game: no attempt of 60 with random buttons killed an enemy")
    finally:
        env.config["reward"]["per_kill"] = before


def battle_pay_right(env):
    """In a battle: floors and the door pay nothing, kills pay battle.per_kill with no cap, hits cost as usual."""
    settings = env.pay_settings()
    return (settings["per_platform"] == 0 and settings["door"] == 0 and settings["per_kill"] == env.config["battle"]["per_kill"]
            and settings["kills_paid_per_floor"] >= 10 ** 6
            and settings["per_health_point_lost"] == env.config["reward"]["per_health_point_lost"])


class BattleThatPaysFloors(GymEnv):
    """A battle that keeps the climbing pay, as if battle pay were never built: the check below must catch it."""

    def pay_settings(self):
        return self.config["reward"]


def battles(env, lines):
    """Battles (log run 116): the attempt is a battle when asked; then enemies are on, from the battle sources only, the
    time is battle.seconds, and the pay is kills and hits only. With battle.share at 0, no random number is drawn."""
    line = lines[0]
    saved_battle = env.config.get("battle")
    env.config["battle"] = dict(saved_battle or {}, share=0.0, kinds=[line["kind"]], sources=[13, 20], seconds=45, per_kill=1.0)
    try:
        env.reset(seed=3, options={"kind": line["kind"], "seed": line["seed"], "start": 0, "battle": True})
        steps = 45 * 60 // env.config["frames_per_step"]
        written = [levels._peek(env.emulator, address, env.level.screens) for address in levels.ENEMY_TABLES]
        allowed = {tuple(table[screen] for table in env.world_enemies) for screen in (13, 20)}
        from_sources = all(tuple(column) in allowed for column in zip(*written))
        report(env.battle and env.enemies_on and env.step_limit == steps and from_sources and battle_pay_right(env),
               f"a battle has enemies on, only from its sources, {env.step_limit} choices (45 seconds), and pays kills and hits only "
               f"(pay {dict((k, env.pay.settings[k]) for k in ('per_platform', 'door', 'per_kill'))})")
        report(env.pay.killed() == 1.0 and env.pay.killed() == 1.0, "in a battle each kill pays 1.0, with no cap")
        broken = BattleThatPaysFloors.pay_settings(env)
        report(not (broken["per_platform"] == 0 and broken["door"] == 0), "a battle that pays floors and the door is caught")
        from experiments.train_screen import block_map

        def doors_shown():
            return int((block_map.stage_blocks(env.emulator) == block_map.DOOR).sum())
        env.config["battle"]["door"] = False
        env.reset(seed=3, options={"kind": line["kind"], "seed": line["seed"], "start": 0, "battle": True})
        without = doors_shown()
        env.config["battle"]["door"] = True
        env.reset(seed=3, options={"kind": line["kind"], "seed": line["seed"], "start": 0, "battle": True})
        with_door = doors_shown()
        report(without == 0 and with_door > 0, f"a battle with battle.door false has no exit door in the stage ({without} door boxes; "
                                                f"{with_door} with it true)")
        level = env.level
        broken = sum(1 for screen in gym_maker.to_screens(level) for piece in screen if piece.piece == gym_maker.EXIT_DOOR.piece)
        kept = sum(1 for screen in gym_maker.to_screens(level, door=False) for piece in screen if piece.piece == gym_maker.EXIT_DOOR.piece)
        report(kept == 0 and broken == 1, f"a level made without the door flag still has its door, and is caught ({broken} door pieces, {kept} without)")
        env.reset(seed=3, options={"kind": line["kind"], "seed": line["seed"], "start": 0})
        state = env.np_random.bit_generator.state
        drawn = env._battle({})
        report(not drawn and env.np_random.bit_generator.state == state,
               "with battle.share at 0, an attempt is not a battle and no random number is drawn for it (older runs unchanged)")
        report(battle_pay_right(env) is False and env.pay_settings() == env.config["reward"],
               "an attempt that is not a battle is paid as before")
    finally:
        if saved_battle is None:
            env.config.pop("battle", None)
        else:
            env.config["battle"] = saved_battle


def nose_rooms(env):
    """The nose room (log run 117): what is known of room 34, made-up rooms, getting in, the door held shut, kills."""
    from experiments.fake_levels import nose_room
    env.emulator.load(env.layout)
    report(levels._peek(env.emulator, nose_room.LAYOUT, nose_room.LAYOUT_END - nose_room.LAYOUT) == nose_room.ORIGINAL,
           "room 34's layout in memory is the one nose_room.py describes")
    rooms = {nose_room.made_up(np.random.default_rng(seed)) for seed in range(20)}
    framed = all(all(bytes(piece) in room for piece in nose_room.FRAME) for room in rooms)
    report(len(rooms) >= 18 and framed and all(len(room) <= nose_room.LAYOUT_END - nose_room.LAYOUT for room in rooms),
           f"made-up rooms differ ({len(rooms)} of 20 seeds), fit room 34's place, and keep its walls, door and floor")
    try:
        nose_room.room_bytes(list(nose_room.FRAME) * 2)
        report(False, "a room too long for its place is refused")
    except ValueError:
        report(True, "a room too long for its place is refused")
    saved = env.config.get("nose_room")
    env.config["nose_room"] = dict(share=0.0, seconds=60, per_kill=1.0, cleared=5.0)
    try:
        observation, _ = env.reset(seed=1, options={"nose_room": True})
        raw = states.read(env.emulator)
        report(raw.height == nose_room.HEIGHT_IN_ROOM and len(env._noses(alive=True)) == 8 and raw.health == env.config["reward"]["full_health"],
               "an attempt begins in the room with 8 noses, at full health")
        grid = nose_room.blocks(env.emulator, env.room_layout, False)
        opened = nose_room.blocks(env.emulator, env.room_layout, True)
        from experiments.train_screen import block_map
        report((grid == block_map.SOLID).sum() > 80 and not (grid == block_map.DOOR).any() and (opened == block_map.DOOR).sum() == 1,
               f"the room's map has its walls and ledges ({int((grid == block_map.SOLID).sum())} solid boxes); the shut door is a wall, "
               f"and once open it is a door")
        if "map" in observation:
            report(observation["map"][0].sum() > 20 and not observation["map"][2].any(), "the map view he is sent in the room shows it, door shut")
        def leaves(hold):
            env.reset(seed=1, options={"nose_room": True})
            if not hold:
                env.door_open = True   # the broken version: nothing holds the door
            for _ in range(225):
                _, _, ended, cut_off, _ = env.step(np.array([2, 0, 0, 0]))
                if states.read(env.emulator).height != nose_room.HEIGHT_IN_ROOM:
                    return True
                if ended or cut_off:
                    return False
            return False
        report(not leaves(True), "pressing right for 15 seconds with the noses alive, he does not get out: the door is held shut")
        report(leaves(False), "a room whose door is not held lets him out, and is caught")
        env.reset(seed=1, options={"nose_room": True})
        slot = next(iter(env._noses(alive=True)))
        env.emulator._data.memory.assign(slot + 1, "|u1", 107)   # made up: one nose hit enough to die
        _, reward, _, _, _ = env.step(np.array([0, 0, 0, 0]))
        report(env.kills == 1 and reward >= 1.0 - env.config["reward"]["per_health_point_lost"] * env.pay.health_lost,
               f"a nose turning to 107 counts as a kill and pays 1.0 (kills {env.kills}, paid {reward})")
        env.config["nose_room"]["lowest_health"] = 1
        healths = set()
        for seed in range(30):
            env.reset(seed=seed, options={"nose_room": True})
            healths.add(states.read(env.emulator).health)
        report(healths == set(range(1, 8)), f"with lowest_health 1, rooms begin at every health from 1 to 7 (seen {sorted(healths)})")
        env.config["nose_room"]["lowest_health"] = 7
        healths = {states.read(env.emulator).health for seed in range(5) if env.reset(seed=seed, options={"nose_room": True})}
        report(healths == {7}, f"with lowest_health 7 (the default) every room begins at full health (seen {sorted(healths)})")
        env.reset(seed=1, options={})
        state = env.np_random.bit_generator.state
        report(not env._nose_room({}) and env.np_random.bit_generator.state == state,
               "with nose_room.share at 0, an attempt is not in the room and no random number is drawn for it")
    finally:
        if saved is None:
            env.config.pop("nose_room", None)
        else:
            env.config["nose_room"] = saved


def hearts(env):
    """Hearts (log run 118): their own kind in the enemy list (version 2), green boxes, and per_heart paid when the
    heart count goes up; version 1 unchanged for players saved before; a copy widened from 1 to 2 chooses as before."""
    from experiments.train_screen import enemy_list
    now = {0x700: (107, 10, -20), 0x708: (106, -30, 5), 0x710: (17, 40, 0)}
    two, one = enemy_list.numbers(now, None, 2).reshape(enemy_list.MOST, -1), enemy_list.numbers(now, None, 1).reshape(enemy_list.MOST, -1)
    heart, nose, other = 5 + enemy_list.KINDS_BY_VERSION[2].index(107), 5 + enemy_list.KINDS_BY_VERSION[2].index(106), enemy_list.each(2) - 1
    rows = {round(float(row[1]) * 128): row for row in two if row[0]}
    report(rows[10][heart] == 1 and rows[-30][nose] == 1 and rows[10][other] == 0 and rows[-30][other] == 0 and len(one[0]) == 15,
           "in list version 2 a heart and a flying nose have their own switches, not \"other\"; version 1 is as before (15 numbers each)")
    report(not (one[:, -1].sum() == 2 and two[:, -1].sum() == 2), "a list that still sends hearts as \"other\" is caught by the check above")
    memory = bytearray(0x800)
    for base in range(0x700, 0x800, 8):
        memory[base] = 248
    memory[0x720], memory[0x723], memory[0x721] = 100, 100, 0
    memory[0x700], memory[0x701], memory[0x703] = 60, 107, 60
    memory[0x708], memory[0x709], memory[0x70B] = 60, 106, 160
    picture = enemy_list.with_boxes(np.zeros((224, 240, 3), np.uint8), bytes(memory))
    green = picture[..., 1] > 200
    red = (picture[..., 0] > 200) & (picture[..., 1] < 100)
    report(green[:, :120].any() and not red[:, :120].any() and red[:, 120:].any() and not green[:, 120:].any(),
           "on the videos a heart's box is green and a nose's red")
    env.reset(seed=2)
    before = env._heart_count()
    env.pay.settings = dict(env.pay.settings, per_heart=0.1)
    env.emulator._data.memory.assign(0x14A, "|u1", (before + 1) % 256)
    paid = env._hearts_paid()
    report(abs(paid - 0.1) < 1e-9 and env.hearts == 1, f"the heart count going up pays per_heart once (paid {paid})")
    report(env._hearts_paid() == 0, "the count staying the same pays nothing more")
    env.pay.settings = dict(env.pay.settings, per_heart=0.0)
    env.emulator._data.memory.assign(0x14A, "|u1", (before + 2) % 256)
    report(env._hearts_paid() == 0, "with per_heart at 0 (players before log run 118) a heart pays nothing")
    from experiments.runs import find_run
    try:
        run = find_run("39")
    except Exception:
        run = None
    if run is not None and (run / "model_at_120_minutes.zip").exists():
        import torch
        import gymnasium as gym
        from stable_baselines3 import PPO
        from experiments.train_gym import train
        from experiments.train_gym.map_network import MapExtractor
        from experiments.train_screen.env import FULL_CHOICES, map_spaces

        class Spaces(gym.Env):
            observation_space = gym.spaces.Dict(map_spaces({"enemies": True, "enemy_kinds": 2}))
            action_space = gym.spaces.MultiDiscrete(FULL_CHOICES)
        saved = PPO.load(run / "model_at_120_minutes", device="cpu")
        def made(padded):
            model = PPO("MultiInputPolicy", Spaces(), device="cpu", policy_kwargs={"features_extractor_class": MapExtractor})
            if padded:   # the broken version: the generic widening, new columns at the end
                state = model.policy.state_dict()
                for key, value in saved.policy.state_dict().items():
                    if state[key].shape == value.shape:
                        state[key] = value.clone()
                    else:
                        grown = torch.zeros_like(state[key]); grown[:, :value.shape[1]] = value; state[key] = grown
                model.policy.load_state_dict(state)
            else:
                train.widen(model, saved)
            return model
        def worst(model):
            random = np.random.default_rng(0); most = 0.0
            for _ in range(30):
                seen = {0x700 + 8 * i: (int(random.choice([17, 65, 105, 106, 107, 40])), int(random.integers(-100, 100)),
                                        int(random.integers(-100, 100))) for i in range(int(random.integers(0, 10)))}
                blocks = random.integers(0, 2, (1, 5, 18, 16)).astype(np.uint8); numbers = random.uniform(-1, 1, (1, 6)).astype(np.float32)
                with torch.no_grad():
                    a = saved.policy.get_distribution(saved.policy.obs_to_tensor({"map": blocks, "numbers": numbers, "enemies": enemy_list.numbers(seen, None, 1)[None]})[0]).distribution
                    b = model.policy.get_distribution(model.policy.obs_to_tensor({"map": blocks, "numbers": numbers, "enemies": enemy_list.numbers(seen, None, 2)[None]})[0]).distribution
                most = max(most, max(float((x.probs - y.probs).abs().max()) for x, y in zip(a, b)))
            return most
        good, bad = worst(made(False)), worst(made(True))
        report(good < 1e-5, f"039's copy widened from list 1 to 2 chooses as before (largest difference {good:.1e})")
        report(bad > 1e-3, f"the plain widening, new columns at the end, is caught (differs by up to {bad:.3f})")


def near_enemy_choices():
    """near_enemy.py's reading of a choice (log run 119): pressing right with the enemy to his right is toward it."""
    from experiments.train_gym.near_enemy import classify
    right_at_right, left_at_right = classify((2, 0, 0, 1), 20), classify((1, 0, 1, 0), 20)
    still = classify((0, 0, 0, 0), -20)
    report(right_at_right["toward"] and right_at_right["shoot"] and not right_at_right["away"] and left_at_right["away"]
           and left_at_right["jump"] and still["still"] and not still["toward"],
           "near_enemy reads right-towards-an-enemy-on-the-right as toward, left as away, no sideways press as still")
    swapped = {"toward": classify((2, 0, 0, 0), -20)["toward"]}   # the broken reading: the enemy on the other side
    report(not swapped["toward"], "pressing right with the enemy to his left is not read as toward")


def real_stage(env):
    """Real stage-1 attempts (D-040, log run 120): the game's own stage 1, part-way starts, pay for height."""
    from experiments.train_screen import block_map
    saved = env.config.get("real_stage")
    env.config["real_stage"] = dict(share=0.0, part_way_share=0.5, starts="real-stage1-starts", per_height=1.0,
                                    height_step=48, cleared=5.0, seconds=240, stall_seconds=40)
    try:
        env.emulator.load(env.layout)
        env.plain_step((), LEAD_IN)
        reference = block_map.stage_blocks(env.emulator, "solid")
        env.reset(seed=1, options={"real_stage": True, "part_way": False})
        own = block_map.stage_blocks(env.emulator, "solid")
        report(own.shape == reference.shape and (own == reference).all() and states.read(env.emulator).stage == 0,
               f"a real attempt from the start is the game's own stage 1 ({own.shape[0]} rows of blocks, as the game has them)")
        env.reset(seed=2, options={"real_stage": False})
        made_up = block_map.stage_blocks(env.emulator, "solid")
        report(made_up.shape != reference.shape or not (made_up == reference).all(), "an ordinary attempt is not the real stage")
        if (POOLS_FOR_CHECK / "real-stage1-starts" / "index.json").exists():
            heights = set()
            for seed in range(12):
                env.reset(seed=seed, options={"real_stage": True, "part_way": True})
                heights.add(env.line["seed"])
            report(heights == {700, 1350, 2400} and 1 <= states.read(env.emulator).health <= 7,
                   f"part-way real attempts begin from all three points ({sorted(heights)}), at a health from 1 to 7")
        env.reset(seed=1, options={"real_stage": True, "part_way": False})
        first = states.read(env.emulator)
        def at(up, height=None):
            return states.GameState(health=first.health, x=first.x, y=first.y - up, height=first.height if height is None else height,
                                    status=first.status, stage=first.stage)
        paid = [env._real_height_paid(at(up - 8), at(up)) for up in (8, 47, 48, 60, 96, 100)]
        report(paid == [0, 0, 1, 0, 1, 0], f"real stage pay: 1 for each 48 pixels of new height, once (paid {paid})")
        away = env._real_height_paid(at(100), at(100, height=first.height + 300))
        report(away == 0 and env.away_from is not None, "a jump in the height reading (a doorway) pays nothing and is followed")
        env.away_from = None
        state = env.np_random.bit_generator.state
        report(not env._real_stage({}) and env.np_random.bit_generator.state == state,
               "with real_stage.share at 0 an attempt is not on the real stage and no random number is drawn for it")
        from experiments.train_gym.pay import real_stage_problems
        report(not real_stage_problems({"real_stage": {"share": 0.1}}) and real_stage_problems({"real_stage": {"share": 0.11}})
               and real_stage_problems({"real_stage": {"share": 0.05, "stage": 2}}),
               "R-033: a share of 1 in 10 is allowed; more, or another stage, is caught")
    finally:
        if saved is None:
            env.config.pop("real_stage", None)
        else:
            env.config["real_stage"] = saved


def stage_two(config):
    """Stage 2, where skill is judged (D-040, log run 120): the stage env begins it, and the map reads its own screens."""
    import yaml as _yaml
    from experiments.train_screen import block_map
    from experiments.train_screen.env import ScreenEnv
    screen = _yaml.safe_load((Path(__file__).resolve().parent.parent / "train_screen" / "config.yaml").read_text())
    screen.update(view=dict(config["view"], style="map"), frames_seen=config["frames_seen"], buttons=config["buttons"],
                  frames_per_step=config["frames_per_step"])
    screen["starts"] = dict(screen["starts"], bank="", stage=2)
    env = ScreenEnv(screen)
    env.reset()
    reading = states.read(env.emulator)
    blocks = block_map.stage_blocks(env.emulator, "solid")
    stage_one_list = levels._peek(env.emulator, levels.STAGE_LIST, 2)
    report(reading.stage == 1 and blocks.shape[0] == 14 * 15 and (blocks == block_map.SOLID).sum() > 200,
           f"stage 2 begins (stage byte {reading.stage}) and his map reads its own 14 screens ({blocks.shape[0]} rows)")
    report(int.from_bytes(stage_one_list, "little") != 0x7C34, "reading stage 1's list in its place (the old way) would be caught: the lists differ")
    env.close()


PROOFS_A_TASK = 50   # proofs given to a process at a time
_their_env = None     # in each worker process, its own environment


def _open(config):
    global _their_env
    _their_env = GymEnv(config)


def _do(task):
    work, part = task
    return work(_their_env, part)


def shared_out(env, work, parts, workers):
    """work(env, part) for each part, in several game processes when workers > 1. Gives the results in the parts' order."""
    if workers <= 1 or len(parts) <= 1:
        return [work(env, part) for part in parts]
    with multiprocessing.get_context("spawn").Pool(min(workers, len(parts)), _open, (env.config,)) as processes:
        return processes.map(_do, [(work, part) for part in parts], chunksize=1)


def borrowed_climber(env):
    """The checker's climber, using the environment's game. Only one game may exist in a process."""
    climber = Climber.__new__(Climber)
    climber.emulator, climber.layout, climber.pressed = env.emulator, env.layout, []
    return climber


def part_way_starts_of(env, task):
    """Part-way starts of some levels of one kind. Gives (wrong, fell_back, tried, finished, stopped)."""
    kind, lines = task
    wrong, fell_back, tried, finished, stopped = [], 0, 0, 0, []
    for line in lines:
        level = proven_level(line)
        for start in sorted({1, (len(level.floors) - 1) // 2, len(level.floors) - 2} - {0}):
            env.reset(options={"kind": kind, "seed": line["seed"], "start": start})
            tried += 1
            if env.fell_back:
                fell_back += 1
                continue
            first, reached = env.reading, env.pay.reached
            for _ in range(15):
                env.step(NOTHING)
            still = platform_under(level, env.reading)
            if not (reached >= start and first.health == 7 and still == reached and env.pay.ended is None):
                wrong.append(f"{kind} seed {line['seed']} start {start}: reached {reached}, a second later on {still}, health {first.health}")
                continue
            # Where floors on one row are close, he can be within reach of several, and the reading names the
            # last; he may stand on an earlier one (log run 71). The checker goes on from each he could be on,
            # the reading's own first, and the level counts as finishable if it gets to the door from any.
            climber = borrowed_climber(env)
            here, why = climber.save(), []
            for on in sorted(floors_under(level, env.reading), reverse=True):
                climber.load(here)
                way_on = zip(level.steps[on:], level.platforms[on:], level.platforms[on + 1:])
                made = 0
                for step, platform, onto in way_on:
                    if not gym_prove.take(climber, step, platform, onto):
                        why.append(f"{kind} seed {line['seed']}, begun on floor {reached}, taken as floor {on}: the checker made {made} "
                                   f"steps and could not make the next, from floor {on + made} ({gym_prove.describe(step)})")
                        break
                    made += 1
                else:
                    finished += 1
                    break
            else:
                stopped.extend(why)
    return wrong, fell_back, tried, finished, stopped


def part_way_starts(env, pool, each, workers):
    parts = shared_out(env, part_way_starts_of, [(kind, lines[:each]) for kind, lines in pool.items()], workers)
    wrong, stopped = [line for part in parts for line in part[0]], [line for part in parts for line in part[4]]
    fell_back, tried, finished = (sum(part[place] for part in parts) for place in (1, 2, 3))
    had = tried - fell_back
    report(not wrong, f"{had} part-way starts: he stands on the floor asked for or a later one, at full health, and is still there a second later"
           + "".join("\n        " + line for line in wrong[:10]))
    report(finished == had - len(wrong), f"the checker finished the level from {finished} of those {had - len(wrong)} starts"
           + "".join("\n        " + line for line in stopped[:10]))
    print(f"      ({fell_back} of {tried} part-way starts could not be had, and gave the true start in their place)")


def share_of_true_starts(env):
    env.reset(seed=0)
    true = sum(env.reset()[1] == {} and env.pay.began_at == 0 for _ in range(300))
    report(120 <= true <= 190, f"with half of attempts set to begin at the true start, {true} of 300 did (some levels are too short to have a part-way start)")
    env.config["starts"]["true_start_share"] = 1.0
    true = sum(env.reset()[1] == {} and env.pay.began_at == 0 for _ in range(100))
    env.config["starts"]["true_start_share"] = 0.5
    report(true == 100, f"with part-way starts turned off, {true} of 100 began at the true start")


def crouch(env, pool):
    for kind in ("thin-floors", "everything"):
        for line in pool.get(kind, []):
            level = proven_level(line)
            drops = [index for index, step in enumerate(level.steps) if step.kind == gym_maker.DROP and index > 0]
            if not drops:
                continue
            heights = {}
            for name, choice in (("crouch", CROUCH), ("no crouch", NOTHING)):
                env.reset(options={"kind": kind, "seed": line["seed"], "start": drops[0]})
                if env.fell_back or env.pay.reached != drops[0]:
                    break
                began = altitude(env.reading)
                for held in [choice] * 8 + [NOTHING] * 15:
                    env.step(held)
                heights[name] = altitude(env.reading) - began
            if len(heights) == 2:
                report(heights["crouch"] < 0 and heights["no crouch"] == 0,
                       f"crouch is on: on a thin floor ({kind} seed {line['seed']}, floor {drops[0]}) eight crouch choices moved him "
                       f"{heights['crouch']} pixels, and the same wait without crouch {heights['no crouch']}")
                return
    report(False, "crouch is on: no thin floor with a drop was found in the pool to try it on")


def record_of_seeds():
    ledger = {"pools": []}
    first = pools.take_seeds(ledger, "a", 30, ["flat", "everything"], pools.FOR_CHECKS)
    second = pools.take_seeds(ledger, "b", 100, ["flat"])
    third = pools.take_seeds(ledger, "c", 50, ["flat", "everything"])
    report((first["flat"], second["flat"], third["flat"], third["everything"]) == ([0, 30], [30, 100], [130, 50], [30, 50])
           and not pools.ledger_problems(ledger), "three pools made one after another take seeds that never overlap")
    ledger["pools"].append({"name": "d", "made": "", "for": pools.FOR_TRAINING, "seeds": {"flat": [120, 20]}, "used_by": None})
    report(len(pools.ledger_problems(ledger)) == 1, f"a record in which two pools share a seed is caught ({pools.ledger_problems(ledger)})")
    ledger["pools"].pop()

    pools.take_seeds(ledger, "t", 10, ["flat"], pools.FOR_TESTING)

    def refused(name, run="999-try", record=ledger):
        try:
            pools.claim_for_run(record, name, run)
        except SystemExit:
            return True
        return False
    report(refused("a"), "a pool kept for checks is refused to a training run")
    report(refused("t"), "a pool kept for testing is refused to a training run")
    pool_b = next(pool for pool in ledger["pools"] if pool["name"] == "b")
    report(not refused("b", "998-first") and not refused("b", "999-second") and pool_b["used_by"] == ["998-first", "999-second"],
           f"a training pool is given to a second fresh player, and both runs are written down ({pool_b['used_by']})")
    pool_b["used_by"] = "015-old_style"   # how the record held one run before 2026-10-14
    report(not refused("b", "999-next") and pool_b["used_by"] == ["015-old_style", "999-next"],
           f"a pool written down the old way, with one run's name, keeps that run when another is added ({pool_b['used_by']})")
    report(refused("nobody-made-this"), "a pool nobody made is refused to a training run")
    report(not pools.ledger_problems(pools.read_ledger()), "the real record of seeds, seeds_used.yaml, has no seed in two pools")
    def several_refused(setting):
        try:
            pools.claim_pools(pools.read_ledger(), setting, "999-try")
        except SystemExit:
            return True
        return False
    report(not several_refused("nine-hours") and several_refused("nine-hours+test-1") and several_refused("nine-hours+sample"),
           "a run may name several pools; one with a test pool or a pool kept for checks among them is refused")
    before = pools.LEDGER.read_text()
    real = pools.read_ledger()
    report(not refused("nine-hours", "999-try", real) and refused("test-1", "999-try", real) and pools.LEDGER.read_text() == before,
           "in a copy of the real record, nine-hours is given to a new run and test-1 is refused; the record itself is not changed")


def views(env):
    """The "wide" view: the same shapes as "two", centred on the same point, covering four times the area at half detail."""
    from experiments.train_screen.env import (NEAR_ABOVE, NEAR_SIDE, WIDE_ABOVE, WIDE_SHRINK, WIDE_SIDE, two_views,
                                              wide_views)
    line = env.pool["long-jumps"][0] if "long-jumps" in env.pool else next(iter(env.pool.values()))[0]
    env.reset(options={"kind": line["kind"], "seed": line["seed"], "start": 1})
    frame, x, y = env.emulator.screen(), env.reading.x, env.reading.y
    (old_near, old_far), (new_near, new_far) = two_views(frame, x, y), wide_views(frame, x, y)
    report(old_near.shape == new_near.shape and old_far.shape == new_far.shape and new_near.dtype == np.uint8,
           f"the wide view sends pictures of the same shapes as the two view (near {new_near.shape}, far {new_far.shape})")
    report((old_far == new_far).all(), "the wide view's far picture is the two view's, unchanged")

    def middle_matches(wide):
        """The middle of a wide near picture against the two view's near picture, averaged the same way."""
        top, left = (WIDE_ABOVE - NEAR_ABOVE) // WIDE_SHRINK, (WIDE_SIDE - NEAR_SIDE) // WIDE_SHRINK
        rows, columns = old_near.shape[1] // WIDE_SHRINK, old_near.shape[2] // WIDE_SHRINK
        averaged = old_near.astype(np.float32).reshape(3, rows, WIDE_SHRINK, columns, WIDE_SHRINK).mean(axis=(2, 4)).round()
        return (wide[:, top:top + rows, left:left + columns] == averaged.astype(np.uint8)).all()
    report(middle_matches(new_near), "the middle of the wide near picture is the two view's near picture at half detail: both are centred on Pit")
    report(not middle_matches(wide_views(frame, x + 2, y)[0]), "a wide picture cut 2 pixels to one side of Pit is caught")
    report(not middle_matches(wide_views(frame, x, y + 2)[0]), "a wide picture cut 2 pixels above Pit is caught")
    # The wide-full view: the wide view's area at full detail.
    from experiments.train_screen.env import NEAR_BELOW, WIDE_BELOW, wide_full_views
    full_near, full_far = wide_full_views(frame, x, y)
    report(full_near.shape == (3, WIDE_ABOVE + WIDE_BELOW, 2 * WIDE_SIDE) and (full_far == old_far).all(),
           f"the wide-full view's near picture is {full_near.shape[1]} rows by {full_near.shape[2]} columns of game pixels, "
           "and its far picture is the two view's")

    def holds_the_two_view(near):
        top, left = WIDE_ABOVE - NEAR_ABOVE, WIDE_SIDE - NEAR_SIDE
        return (near[:, top:top + NEAR_ABOVE + NEAR_BELOW, left:left + 2 * NEAR_SIDE] == old_near).all()
    report(holds_the_two_view(full_near), "the middle of the wide-full picture is the two view's near picture, pixel for pixel")
    report(not holds_the_two_view(wide_full_views(frame, x + 1, y)[0]), "a wide-full picture cut 1 pixel to one side of Pit is caught")
    report(not holds_the_two_view(wide_full_views(frame, x, y + 1)[0]), "a wide-full picture cut 1 pixel above Pit is caught")
    shrunk = full_near.astype(np.float32).reshape(3, full_near.shape[1] // WIDE_SHRINK, WIDE_SHRINK,
                                                  full_near.shape[2] // WIDE_SHRINK, WIDE_SHRINK).mean(axis=(2, 4)).round()
    report((shrunk.astype(np.uint8) == new_near).all(), "the wide-full picture at half detail is the wide view's picture")
    observation = env._observe()
    report(all(observation[key].shape == env.observation_space[key].shape for key in observation),
           f"what the environment sends, in the '{env.config['view']['style']}' view, has the shapes it promises")
    try:
        GymEnv(dict(env.config, view={"style": "no-such-view"}))
        report(False, "a view with no such style is refused")
    except SystemExit:
        report(True, "a view with no such style is refused")


def no_fall_levels():
    """The no-fall kind: no level has a bottomless fall pit; broken ones are caught."""
    from dataclasses import replace
    made = [gym_maker.make_level("no-fall", seed) for seed in range(50)]
    deadly = [level.seed for level in made if gym_maker.death_falls(level)]
    report(not deadly, f"50 no-fall levels: none has a way to fall to his death (seeds with one: {deadly})")
    level = made[0]
    ground = [platform for platform in level.floors if platform.row == gym_maker.START_ROW]
    holed = replace(level, platforms=tuple(platform for platform in level.platforms if platform is not ground[-1]))
    report(bool(gym_maker.death_falls(holed)), f"a no-fall level with a piece of ground taken out is caught ({gym_maker.death_falls(holed)})")
    thin = next(floor for floor in gym_maker.FLOORS if floor.thin and floor.width == ground[-1].floor.width) if any(
        floor.thin and floor.width == ground[-1].floor.width for floor in gym_maker.FLOORS) else None
    if thin:
        thinned = replace(level, platforms=tuple(replace(platform, floor=thin) if platform is ground[-1] else platform
                                                 for platform in level.platforms))
        report(bool(gym_maker.death_falls(thinned)), "a no-fall level whose ground has a thin floor in it is caught")
    walls = [piece for piece in level.scenery if piece.floor in gym_maker.WALLS]
    gapped = replace(level, scenery=tuple(piece for piece in level.scenery if piece is not walls[2]))
    report(bool(gym_maker.death_falls(gapped)), "a no-fall level with a gap in a wall is caught")


def map_view(env):
    """The map view's boxes against the game's own picture, at 60 moments of seeded random play."""
    from experiments.train_screen import block_map
    random = np.random.default_rng(0)
    env.reset(seed=0)
    moments = []
    while len(moments) < 60:
        _, _, ended, cut_off, _ = env.step(random.integers(env.action_space.nvec))
        if env.reading.status == states.PLAYING and env.steps % 7 == 0:
            blocks = block_map.stage_blocks(env.emulator)
            moments.append((env.emulator.screen(), env.reading, block_map.layers(blocks, env.stood, env.reading)))
        if ended or cut_off:
            env.reset()

    def drawn(down=0, across=0, rows=0, columns=0):
        """How much of each solid box's square of the picture is drawn (not the black background), on average."""
        shares = []
        for frame, reading, shown in moments:
            up, middle = block_map.feet(reading)
            for row, column in zip(*np.nonzero(shown[0])):
                stage_row = up // block_map.BLOCK + block_map.PIT_ROW - row + rows
                stage_column = (middle // block_map.BLOCK - block_map.PIT_COLUMN + column + columns) % block_map.COLUMNS
                top = reading.height + 240 - (block_map.BLOCK * (stage_row + 1) + block_map.FEET) + down
                left = stage_column * block_map.BLOCK - 8 + across   # the picture leaves out 8 pixels at each side
                if 0 <= top and top + 16 <= frame.shape[0] and 0 <= left and left + 16 <= frame.shape[1]:
                    shares.append((frame[top:top + 16, left:left + 16].astype(int).sum(axis=2) > 40).mean())
        return float(np.mean(shares)), len(shares)
    true, count = drawn()
    shifted = {(down, across): drawn(down, across)[0] for down in (-4, -2, -1, 0, 1, 2, 4) for across in (-4, -2, -1, 0, 1, 2, 4)}
    best = max(shifted, key=shifted.get)
    report(best == (0, 0), f"the map's {count} solid boxes lie on what the game draws ({true:.0%} of each square drawn, on "
                            f"average), best with no shift (best at {best} pixels down and across)")
    moved = {way: drawn(rows=way[0], columns=way[1])[0] for way in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    report(all(share < 0.9 * true for share in moved.values()),
           "a map moved one box up, down, left or right is caught: " + ", ".join(f"{share:.0%}" for share in moved.values()))
    report(all(not (shown[:4] * shown[4]).any() for _, _, shown in moments), "boxes off the screen show nothing but 'off screen'")
    level_line = env.pool["flat"][0] if "flat" in env.pool else next(iter(env.pool.values()))[0]
    env.reset(options={"kind": level_line["kind"], "seed": level_line["seed"], "start": 0})
    for _ in range(10):
        env.step(NOTHING)
    shown = block_map.layers(block_map.stage_blocks(env.emulator), env.stood, env.reading)
    report(shown[3, block_map.PIT_ROW, block_map.PIT_COLUMN] == 1 and shown[0, block_map.PIT_ROW + 1, block_map.PIT_COLUMN] == 1,
           "standing still at a level's start, his own box is marked 'stood here' and the box under it is solid")


def speed(env):
    random = np.random.default_rng(0)
    began, steps = time.time(), 0
    for _ in range(40):
        env.reset()
        ended = cut_off = False
        while not (ended or cut_off) and env.steps < 150:
            _, _, ended, cut_off, _ = env.step(random.integers(env.action_space.nvec))
            steps += 1
    seconds = time.time() - began
    print(f"speed, one game process: 40 attempts of up to 10 seconds of play each, with seeded random buttons, took {seconds:.0f} seconds: "
          f"{steps * env.config['frames_per_step'] / seconds:.0f} frames of play a second, beginning each attempt included")


def main():
    quick = "quick" in sys.argv[1:]
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    config["pool"] = next((word.split("=", 1)[1] for word in sys.argv[1:] if word.startswith("pool=")), config["pool"])
    config["view"]["style"] = next((word.split("=", 1)[1] for word in sys.argv[1:] if word.startswith("view=")), config["view"]["style"])
    workers = int(next((word.split("=", 1)[1] for word in sys.argv[1:] if word.startswith("workers=")), os.cpu_count()))
    wanted = next((word.split("=", 1)[1] for word in sys.argv[1:] if word.startswith("kinds=")), None)
    if wanted:   # kinds=all: every kind the pools hold; or a list, kinds=flat,no-fall
        kinds = pools.kinds_in(config["pool"]) if wanted == "all" else wanted.split(",")
        config["kinds"] = {kind: 1 for kind in kinds}
    print(f"checking with the pool '{config['pool']}' and the '{config['view']['style']}' view, in {workers} game processes")
    began = time.time()
    made_up_readings(config["reward"])
    record_of_seeds()
    no_fall_levels()
    env = GymEnv(config)
    pool = env.pool
    some = next(iter(pool.values()))[0]
    try:
        proven_level(dict(some, seed=some["seed"] + 1))
        report(False, "a proof given the wrong seed is refused")
    except ValueError:
        report(True, "a proof given the wrong seed is refused")
    lines = [line for kind_lines in pool.values() for line in (kind_lines[:3] if quick else kind_lines)]
    views(env)
    proofs_through_the_environment(env, lines, workers)
    endings(env, pool.get("long-jumps") or lines)
    hit_in_game(env, lines)
    kills_in_game(env, lines)
    battles(env, lines)
    nose_rooms(env)
    hearts(env)
    near_enemy_choices()
    real_stage(env)
    part_way_starts(env, pool, 1 if quick else 3, workers)
    share_of_true_starts(env)
    crouch(env, pool)
    map_view(env)
    speed(env)
    env.close()
    stage_two(config)
    print(f"\nchecks took {(time.time() - began) / 60:.1f} minutes")
    print(f"\n{len(failures)} checks failed" if failures else "\nevery check passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
