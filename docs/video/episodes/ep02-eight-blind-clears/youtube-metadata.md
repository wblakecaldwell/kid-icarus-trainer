# YouTube Upload Metadata — Episode 2

## Title: My AI Cleared Kid Icarus Stage 1 Without Ever Seeing It — 8 Blind Clears (Ep. 2)

## Thumbnail / Hero Frame

[screenshots/01_hero_death_swarm.png](screenshots/01_hero_death_swarm.png) (Pit swarmed by four Specknoses over the 24-death wall)

## Description

```text
Episode 2 of training a tiny neural network locally on a MacBook Pro to play NES _Kid Icarus_ with one strict ground rule: *it is never allowed to train on the real game.*

Pit trains exclusively inside procedural fake levels generated directly in NES memory, so every run in this video is a completely blind attempt at real Stage 1—no scripts, no memorization, and no edited inputs.

In Episode 1, Pit kept coming up just short at the top of the tower. This time, he broke through. Here are eight of those blind Stage 1 clears side by side—lined up in the edit so all eight walk through the exit door on the exact same frame—followed by 24 brutal attempts that did not go so well, and finally all 864 failed blind runs from the same pool.

Watch Episode 1:
https://www.youtube.com/watch?v=Jcop0l_52lc

GitHub (code, specs & training logs):
https://github.com/wblakecaldwell/kid-icarus-trainer

Chapters:
0:00 The Pure-Gym Rule & Where Episode 1 Left Off
0:20 Eight Blind Stage 1 Clears, Finishing Together
0:44 Congratulations, Pit!
0:54 The Other 95 Percent: 24 Blind Deaths
1:22 All 864 Failed Blind Runs & What's Next

The Numbers (Pure Gym, 0% Real Stages in Training):
• Footage pool: 906 blind Stage 1 attempts across 6 Pure-Gym checkpoints (seeds 100–250)
• Blind clears in that pool: 42 (4.6%), climbing all ~2,640 px of Stage 1
• Failed blind runs shown on the wall: 864 (647 HP deaths, 189 falls, 28 stalls)
• Best single checkpoint on the standard 100-run benchmark: 4 / 50 blind + 4 / 50 noisy-start clears (8 / 100)
• Highest blind Stage 1 median: 2,102 px (2,682 px p90, 100% side-room survival)
• Real stages seen in training: 0

Next Up in Episode 3:
Pushing deeper into blind Stage 2 (already hitting 2,004 px p90) and turning Stage 1 blind clears from highlights into routine.

#KidIcarus #ReinforcementLearning #AI #NES #MachineLearning #RetroGaming #MacBookPro
```

## Pinned Comment

```text
Every clear and every death in this video is a 100% blind run on real Stage 1—zero real stages in training. Code, specs, and full experiment logs are open source here: https://github.com/wblakecaldwell/kid-icarus-trainer

Missed Episode 1? Watch how the Pure Gym setup works here: https://www.youtube.com/watch?v=Jcop0l_52lc — what should Pit tackle next?
```
