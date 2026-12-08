"""Checks for src/state.py: deaths (R-012), health, position and height (R-013),
and cleared stages (R-015).

Four pinned replays are played through once and every frame's reading kept:
  first_steps      ordinary play: walking, jumping, shooting; nobody dies.
  climb_and_fall   a search-found climb, then a fall off the bottom of the screen.
  climb_and_hit    a search-found climb that ends with health run out by enemies.
  stage1_clear     a search-found route up stage 1-1, through its exit door and
                   into the next stage.
The middle two were made by experiments/probes/make_death_replays.py and the
last by experiments/make_clear_replay.py. They are search products, tools and
never results (D-003, D-006). All of this is stage 1-1.

These tests need the ROM beside the repository; if it is missing they fail.
"""

import unittest
from dataclasses import replace
from pathlib import Path

from src import replay as replays
from src import state
from src.constants import constant
from src.emulator import Emulator

DATA = Path(__file__).parent / "data"
RUNS = {}
LAST_MEMORY = {}

# Where things happen in stage1_clear, found by reading every frame of it.
DOOR_FRAME = 8003  # the first frame of the exit doorway; 8002 is the last steady reading
CLEAR_FRAME = 8265  # the stage number changes from 0 to 1


def play(name):
    """Every frame of a replay: (frame number, state read, raw scroll byte, buttons held)."""
    replay = replays.load(DATA / f"{name}.replay.json")
    buttons = [held for held, frames in replay["inputs"] for _ in range(frames)]
    frames = []
    with Emulator() as emulator:
        playback = replays.Playback(replay, emulator)
        while not playback.finished:
            playback.advance()
            memory = emulator.memory()
            scroll = memory[0][constant("address_scroll_y")]
            frames.append((emulator.frame, state.from_memory(memory), scroll, buttons[emulator.frame - 1]))
        assert playback.problems == [], playback.problems
        LAST_MEMORY[name] = emulator.memory()
    return frames


def setUpModule():
    for name in ("first_steps", "climb_and_fall", "climb_and_hit", "stage1_clear"):
        RUNS[name] = play(name)


def deaths(frames, died=state.died):
    return [(frame, after) for (_, before, _, _), (frame, after, _, _) in zip(frames, frames[1:]) if died(before, after)]


def clears(frames):
    return [(frame, before, after) for (_, before, _, _), (frame, after, _, _) in zip(frames, frames[1:])
            if state.cleared(before, after)]


def died_by_losing_playing_status(before, after):
    """A plausible but wrong reader: it calls any loss of "playing" status a death."""
    return before.status == state.PLAYING and after.status != state.PLAYING


def at_exit_door(reading):
    """Stage 1-1's exit (KI-58): about 2,633 pixels up, 215 across."""
    return reading.stage == 0 and abs(reading.height - 2633) <= 5 and reading.x == 215


def died_by_health_alone(before, after):
    """A plausible but wrong reader: it only notices health reaching zero."""
    return before.status == state.PLAYING and before.health > 0 and after.health == 0


class TestDeaths(unittest.TestCase):
    def test_fall_is_reported_as_a_death_r012(self):
        found = deaths(RUNS["climb_and_fall"])
        self.assertEqual([frame for frame, _ in found], [3008])
        after = found[0][1]
        self.assertEqual(after.status, state.GONE)
        self.assertGreater(after.health, 0, "a fall ends the life with health left")
        before = RUNS["climb_and_fall"][3008 - 2][1]
        self.assertEqual(before.status, state.PLAYING)
        self.assertLess(before.y, after.y, "he was still falling the frame before")

    def test_health_alone_misses_the_fall_r012(self):
        """The broken example: judging death by health reports nothing here."""
        self.assertEqual(deaths(RUNS["climb_and_fall"], died_by_health_alone), [])
        self.assertEqual(len(deaths(RUNS["climb_and_fall"])), 1)

    def test_hit_is_reported_as_a_death_r012(self):
        found = deaths(RUNS["climb_and_hit"])
        self.assertEqual([frame for frame, _ in found], [4022])
        after = found[0][1]
        self.assertEqual((after.status, after.health), (state.DYING, 0))
        self.assertEqual(RUNS["climb_and_hit"][4022 - 2][1].health, 1)

    def test_no_death_before_the_last_hit_r012(self):
        """The same replay cut off one frame before the last hit reports no death."""
        self.assertEqual(deaths(RUNS["climb_and_hit"][: 4022 - 1]), [])

    def test_dying_then_gone_is_one_death_r012(self):
        statuses = [reading.status for _, reading, _, _ in RUNS["climb_and_hit"]]
        self.assertIn(state.DYING, statuses)
        self.assertEqual(statuses[-1], state.GONE)
        self.assertEqual(len(deaths(RUNS["climb_and_hit"])), 1)

    def test_no_death_in_ordinary_play_r012(self):
        self.assertEqual(deaths(RUNS["first_steps"]), [])

    def test_no_death_before_play_begins_r012(self):
        """On the title screen and menu the status byte is 0 too, and that is not a death."""
        before_play = [item for item in RUNS["first_steps"] if item[0] < 500]
        self.assertTrue(any(reading.status == state.GONE for _, reading, _, _ in before_play))
        self.assertTrue(all(reading.status != state.PLAYING for _, reading, _, _ in before_play))
        self.assertEqual(deaths(before_play), [])

    def test_memory_marked_gone_during_play_is_a_death_r012(self):
        """The broken example for the two tests above: alter a playing moment so the player is gone."""
        playing = next(reading for _, reading, _, _ in RUNS["first_steps"] if reading.status == state.PLAYING)
        self.assertFalse(state.died(playing, playing))
        self.assertTrue(state.died(playing, replace(playing, status=state.GONE)))
        self.assertTrue(state.died(playing, replace(playing, status=state.DYING)))
        self.assertFalse(state.died(replace(playing, status=state.GONE), replace(playing, status=state.GONE)))


class TestReadings(unittest.TestCase):
    HITS = [(1478, 6), (2111, 5), (2944, 4), (3522, 3), (3710, 2), (3837, 1), (4022, 0)]

    def health_changes(self, frames):
        playing = [(frame, reading) for frame, reading, _, _ in frames if reading.status != state.OTHER and frame > 531]
        return [(frame, after.health) for (_, before), (frame, after) in zip(playing, playing[1:])
                if after.health != before.health and frame <= 4022]

    def test_health_follows_the_pinned_hits_r013(self):
        first_playing = next(reading for _, reading, _, _ in RUNS["climb_and_hit"] if reading.status == state.PLAYING)
        self.assertEqual(first_playing.health, 7)
        self.assertEqual(self.health_changes(RUNS["climb_and_hit"]), self.HITS)

    def test_neighbouring_address_gives_other_numbers_r013(self):
        """The broken example: memory shifted by one byte, as if the address were off by one."""
        with Emulator() as emulator:
            for buttons, frames in replays.load(DATA / "first_steps.replay.json")["inputs"][:6]:
                emulator.step(buttons, frames)
            memory = emulator.memory()
        shifted = {start: block[1:] + block[:1] for start, block in memory.items()}
        self.assertEqual(state.from_memory(memory).health, 7)
        self.assertNotEqual(state.from_memory(shifted).health, 7)

    def test_position_follows_the_buttons_r013(self):
        frames = RUNS["first_steps"]
        walking = [(frame, reading) for frame, reading, _, held in frames if held == ["RIGHT"] and 790 <= frame <= 818]
        steps = [after.x - before.x for (_, before), (_, after) in zip(walking, walking[1:])]
        self.assertEqual(set(steps), {1}, "one pixel across for each frame Right is held")
        self.assertEqual(len({reading.y for _, reading in walking}), 1, "and no movement up or down")

        jump = [reading for frame, reading, _, _ in frames if 838 <= frame <= 890]
        self.assertEqual(jump[0].y, jump[-1].y)
        self.assertLess(min(reading.y for reading in jump), jump[0].y - 20, "the jump rises more than 20 pixels")
        self.assertEqual(len({reading.x for reading in jump}), 1, "straight up and down")

    def test_swapped_position_fails_r013(self):
        """The broken example: with across and down swapped, walking right would not move 'across'."""
        walking = [reading for frame, reading, _, held in RUNS["first_steps"] if held == ["RIGHT"] and 790 <= frame <= 818]
        swapped = [replace(reading, x=reading.y, y=reading.x) for reading in walking]
        self.assertNotEqual({after.x - before.x for before, after in zip(swapped, swapped[1:])}, {1})

    def measured_climb(self, frames):
        """Height worked out the slow way: adding up every movement of the scroll position."""
        screen = constant("screen_height_pixels")
        total, previous, out = 0, None, []
        for frame, reading, scroll, _ in frames:
            if reading.status == state.PLAYING:
                total += (previous - scroll) % screen if previous is not None else 0
                previous = scroll
                out.append((frame, reading, total))
        return out

    def test_height_equals_the_measured_climb_r013(self):
        for name in ("climb_and_fall", "climb_and_hit"):
            climb = self.measured_climb(RUNS[name])
            self.assertGreater(len(climb), 2000)
            wrong = [(frame, reading.height, total) for frame, reading, total in climb if reading.height != total]
            self.assertEqual(wrong, [], name)
        self.assertEqual(max(total for _, _, total in self.measured_climb(RUNS["climb_and_fall"])), 489)
        self.assertEqual(max(total for _, _, total in self.measured_climb(RUNS["climb_and_hit"])), 927)

    def test_height_without_the_screen_count_fails_r013(self):
        """The broken example: the scroll position alone stops matching after one full screen."""
        screen = constant("screen_height_pixels")
        climb = self.measured_climb(RUNS["climb_and_fall"])
        naive = [(screen - 1 - scroll) % screen - 1 for _, reading, scroll, _ in RUNS["climb_and_fall"]
                 if reading.status == state.PLAYING]
        agree = [guess == total for guess, (_, _, total) in zip(naive, climb)]
        self.assertTrue(agree[0])
        self.assertFalse(all(agree))

    def test_height_is_zero_through_ordinary_play_r013(self):
        heights = {reading.height for _, reading, _, _ in RUNS["first_steps"] if reading.status == state.PLAYING}
        self.assertEqual(heights, {0})


class TestStageCleared(unittest.TestCase):
    def test_clearing_stage_one_is_reported_r015(self):
        found = clears(RUNS["stage1_clear"])
        self.assertEqual([frame for frame, _, _ in found], [CLEAR_FRAME])
        _, before, after = found[0]
        self.assertEqual((before.stage, after.stage), (0, 1))

    def test_no_clear_before_the_door_r015(self):
        """The broken example: the same replay cut off before the doorway reports no clear."""
        self.assertEqual(clears(RUNS["stage1_clear"][: DOOR_FRAME - 1]), [])

    def test_pit_was_at_the_exit_door_r015(self):
        frames = RUNS["stage1_clear"]
        last_steady = frames[DOOR_FRAME - 2]
        self.assertEqual(last_steady[0], DOOR_FRAME - 1)
        self.assertTrue(at_exit_door(last_steady[1]), last_steady[1].describe())
        self.assertEqual(last_steady[1].status, state.PLAYING)
        self.assertEqual(CLEAR_FRAME - DOOR_FRAME, 262)

    def test_other_moments_are_not_at_the_exit_door_r015(self):
        """The broken example: the door check must not pass anywhere else in the climb or after it."""
        frames = RUNS["stage1_clear"]
        self.assertFalse(at_exit_door(frames[600][1]))
        self.assertFalse(at_exit_door(frames[DOOR_FRAME - 400][1]))
        self.assertFalse(at_exit_door(frames[-1][1]))
        elsewhere = [frame for frame, reading, _, _ in frames if at_exit_door(reading)]
        self.assertGreater(min(elsewhere), DOOR_FRAME - 300, "he is at the door only just before going through")
        self.assertLess(max(elsewhere), DOOR_FRAME)

    def test_nothing_else_is_a_clear_r015(self):
        for name in ("first_steps", "climb_and_fall", "climb_and_hit"):
            self.assertEqual(clears(RUNS[name]), [], name)

    def test_start_up_is_not_a_clear_r015(self):
        """While the game starts, the stage number goes from 255 to 0; that is not a stage cleared."""
        early = RUNS["first_steps"][:10]
        self.assertEqual({reading.stage for _, reading, _, _ in early}, {255, 0})
        self.assertEqual(clears(early), [])

    def test_only_a_rise_of_one_is_a_clear_r015(self):
        """The broken examples: memory altered to other stage numbers."""
        playing = next(reading for _, reading, _, _ in RUNS["first_steps"] if reading.status == state.PLAYING)
        self.assertEqual(playing.stage, 0)
        self.assertTrue(state.cleared(playing, replace(playing, stage=1)))
        self.assertFalse(state.cleared(playing, playing))
        self.assertFalse(state.cleared(playing, replace(playing, stage=2)))
        self.assertFalse(state.cleared(replace(playing, stage=1), playing))

    def test_a_clear_is_not_a_death_r015(self):
        self.assertEqual(deaths(RUNS["stage1_clear"]), [])
        self.assertEqual(clears(RUNS["climb_and_fall"]) + clears(RUNS["climb_and_hit"]), [])

    def test_losing_playing_status_alone_is_not_a_death_r012(self):
        """The broken example: after the door the status stops being "playing" for a while."""
        wrong = deaths(RUNS["stage1_clear"], died_by_losing_playing_status)
        self.assertEqual([frame for frame, _ in wrong], [CLEAR_FRAME + 1])
        self.assertEqual(wrong[0][1].status, state.OTHER)
        self.assertEqual(deaths(RUNS["stage1_clear"]), [])

    def test_health_carries_over_r013(self):
        frames = RUNS["stage1_clear"]
        before = frames[CLEAR_FRAME - 2][1]
        new_stage = next(reading for frame, reading, _, _ in frames
                         if frame > CLEAR_FRAME and reading.status == state.PLAYING)
        self.assertEqual((before.stage, new_stage.stage), (0, 1))
        self.assertEqual(new_stage.health, before.health)
        first_stage = next(reading for _, reading, _, _ in frames if reading.status == state.PLAYING)
        self.assertEqual((new_stage.x, new_stage.y, new_stage.height),
                         (first_stage.x, first_stage.y, first_stage.height),
                         "the new stage begins where the first one did")
        self.assertEqual(new_stage.height, 0)

    def test_stage_number_is_the_games_own_r013(self):
        for name in ("first_steps", "climb_and_fall", "climb_and_hit"):
            playing = {reading.stage for _, reading, _, _ in RUNS[name] if reading.status == state.PLAYING}
            self.assertEqual(playing, {0}, name)
        self.assertEqual(RUNS["stage1_clear"][-1][1].stage, 1)

    def test_neighbouring_address_gives_another_stage_number_r013(self):
        """The broken example: memory shifted by one byte reads the score where the stage number should be."""
        memory = LAST_MEMORY["stage1_clear"]
        shifted = {start: block[1:] + block[:1] for start, block in memory.items()}
        self.assertEqual(state.from_memory(memory).stage, 1)
        self.assertNotEqual(state.from_memory(shifted).stage, 1)

    def test_height_is_not_to_be_trusted_in_the_doorway(self):
        """A known limit, not a rule (KI-60): height jumps about in the doorway, then reads one screen."""
        frames = RUNS["stage1_clear"]
        doorway = [reading.height for frame, reading, _, _ in frames if DOOR_FRAME <= frame < DOOR_FRAME + 8]
        self.assertGreater(max(doorway) - min(doorway), 1000)
        score_screen = {reading.height for frame, reading, _, _ in frames if DOOR_FRAME + 20 <= frame < CLEAR_FRAME}
        self.assertEqual(score_screen, {240})
        climbing = [reading.height for frame, reading, _, _ in frames
                    if reading.status == state.PLAYING and frame < DOOR_FRAME]
        self.assertLessEqual(max(abs(b - a) for a, b in zip(climbing, climbing[1:])), 8, "smooth while climbing")


class TestDeathReplays(unittest.TestCase):
    def test_stage1_clear_verifies_r010(self):
        self.assertEqual(replays.verify(replays.load(DATA / "stage1_clear.replay.json")), [])

    def test_climb_and_fall_verifies_r010(self):
        self.assertEqual(replays.verify(replays.load(DATA / "climb_and_fall.replay.json")), [])

    def test_climb_and_hit_verifies_r010(self):
        self.assertEqual(replays.verify(replays.load(DATA / "climb_and_hit.replay.json")), [])


if __name__ == "__main__":
    unittest.main()
