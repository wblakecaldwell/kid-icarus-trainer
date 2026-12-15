"""What the player is paid in the gym, and how an attempt there ends.

Reward structure for procedural gym training:

- 1 for each platform further along the level's list than he has reached in
  this attempt, skipped ones included;
- a bonus for walking into the exit door;
- 1 off for each point of health lost;
- nothing for height.
- settings `fall` and `out_of_time`, optional terminal penalties tested in experiments 027
  and 028 (made the agent risk-averse to jumping; defaulted back to 0).
- optional kill bonus: `per_kill` each, capped at `kills_paid_per_floor` kills
  between consecutive new floors. Going back down does not reset the cap. Off (0) by default.

With `end_at_first_hit` enabled (tested in experiment 026), the first health point lost
ends the episode immediately. Off by default.

This file knows nothing of the emulator: it is given readings of the game's
state, one after another, and says what each is worth. That is so the checks
can give it made-up readings.
"""

from experiments.fake_levels import level as levels
from experiments.fake_levels.generate import standing_altitude
from experiments.fake_levels.prove import STANDS_LEFT, STANDS_RIGHT, WIDTH, altitude
from src import state as states

DOOR, FELL, HURT, TIME = "door", "fell", "hurt", "time"   # how an attempt ended; HURT is health brought to nothing
HIT = "hit"   # the first health lost, with end_at_first_hit on
CLEARED = "cleared"   # out of the nose room through its door, once every nose is dead (log run 117)
ENDS = (DOOR, FELL, HURT, HIT, CLEARED)   # endings in the game itself; TIME is only the gym's clock


def platform_under(level, reading):
    """Which of the level's floors he is on, as a place in its list, or None. The door is not a floor.

    The same test the checker uses (prove.py): his height is the height of standing
    on that row, and he is within reach of one of its blocks. Where two floors
    touch, he counts as on the later one.
    """
    under = floors_under(level, reading)
    return under[-1] if under else None


def floors_under(level, reading):
    """Every floor he could be on by platform_under's test, in the level's order.

    More than one where floors on one row are close: flat seed 134 has one-block
    floors in columns 7 and 9, and at x 127 he is within reach of both (log run 71).
    """
    if reading.status != states.PLAYING:
        return []
    found = []
    for index, platform in enumerate(level.floors):
        if abs(altitude(reading) - standing_altitude(platform)) > 2:
            continue
        left = platform.column * levels.BLOCK - STANDS_LEFT
        reach = (platform.floor.width - 1) * levels.BLOCK + STANDS_LEFT + STANDS_RIGHT
        if (reading.x - left) % WIDTH <= reach:
            found.append(index)
    return found


def order_problems(settings):
    """D-039, rule R-032: a fall and the clock cost nothing beyond ending the attempt, and a hit does not end it, so
    a fall's cost is the rest of the level. Gives what is wrong."""
    problems = []
    if settings.get("fall", 0.0):
        problems.append(f"a fall costs {settings['fall']}; D-039 has it cost nothing beyond the rest of the level")
    if settings.get("out_of_time", 0.0):
        problems.append(f"running out of time costs {settings['out_of_time']}; D-039 has it cost nothing")
    if settings.get("end_at_first_hit"):
        problems.append("a hit ends the attempt, so a free fall would be the cheap way out (026)")
    return problems


def real_stage_problems(config):
    """Pure Gym invariant: training uses made-up gym levels only (0% real stages).
    Real Stage 1 and Stage 2+ are strictly held-out blind evaluation stages."""
    real = config.get("real_stage", {})
    problems = []
    if real.get("share", 0.0) > 0.0:
        problems.append(f"real_stage.share is {real['share']}: Pure Gym requires 0.0 (no real stages in training)")
    if real.get("stage", 1) != 1 and real.get("share", 0.0) > 0.0:
        problems.append(f"real_stage.stage is {real['stage']}: real stages are strictly held out for evaluation")
    return problems


class Pay:
    """Follows one attempt at one level."""

    def __init__(self, level, settings, reading, reached=0):
        self.level, self.settings = level, settings
        self.reached = self.began_at = reached   # the furthest floor he has stood on, as a place in the level's list
        self.stage, self.before = reading.stage, reading
        self.health_lost = 0
        self.ended = None
        self.kills_paid = 0   # kills paid since he last reached a new floor

    def after(self, reading):
        """What the game's next reading is worth. Sets `ended` when the attempt is over."""
        before, self.before = self.before, reading
        reward = 0.0
        if reading.stage == self.stage + 1:
            self.ended = DOOR
            door_pay = self.settings["door"]
            hp_bonus = float(self.settings.get("door_hp_bonus", 0.0))
            if hp_bonus > 0.0:
                full = max(1, int(self.settings.get("full_health", 7)))
                hp = min(max(int(before.health), 0), full)
                door_pay += hp_bonus * (hp / full)
            no_hit_bonus = float(self.settings.get("door_no_hit_bonus", 0.0))
            if no_hit_bonus > 0.0 and self.health_lost == 0:
                door_pay += no_hit_bonus
            return reward + door_pay
        lost = before.health - reading.health
        if 0 < lost <= self.settings["full_health"]:
            self.health_lost += lost
            reward -= self.settings["per_health_point_lost"] * lost
            if self.settings.get("end_at_first_hit") and not states.died(before, reading):
                self.ended = HIT
                return reward
        if states.died(before, reading):
            self.ended = HURT if reading.health == 0 else FELL
            if self.ended == FELL:
                reward -= self.settings.get("fall", 0.0)
            return reward
        # He stands on a floor when he is on it and his height has not changed since the last reading:
        # passing a floor's height in a jump or a fall does not count.
        if altitude(reading) == altitude(before) and before.status == states.PLAYING:
            here = platform_under(self.level, reading)
            if here is not None and here > self.reached:
                reward += self.settings["per_platform"] * (here - self.reached)
                self.reached = here
                self.kills_paid = 0
        return reward

    def killed(self):
        """An enemy was killed (the score went up). Gives what it pays: per_kill, until the cap for this floor is used."""
        each = self.settings.get("per_kill", 0.0)
        if not each or self.kills_paid >= self.settings.get("kills_paid_per_floor", 4):
            return 0.0
        self.kills_paid += 1
        return each

    def out_of_time(self):
        """Ends the attempt on the clock. Gives what that costs (0 for runs before 027)."""
        self.ended = TIME
        return -self.settings.get("out_of_time", 0.0)
