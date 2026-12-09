# YouTube Upload Metadata — Episode 1

## Title: I Trained an AI to Play NES Kid Icarus Without Ever Letting It See the Game (Ep. 1)

## Description

```text
I'm training a tiny 2.4 MB neural network locally on a MacBook Pro to play NES _Kid Icarus_ with one strict ground rule: *it is never allowed to practice on the real game.*

Instead, Pit trains exclusively inside procedural fake levels generated directly in NES memory, then gets dropped completely blind into real Stage 1 and Stage 2 to test genuine reactive skill—never memorization.

On the right half of the screen, you can see everything the AI actually observes: a centered 18x16 tile grid, a green breadcrumb trail of where he has stood, live enemy radar (mirrored as red/white hitbox boxes over the NES screen so you can follow along), and 10 body telemetry readings.

GitHub (code, specs & training logs):
https://github.com/wblakecaldwell/kid-icarus-trainer

Chapters:
0:00 The Pure Gym Rule (0% Real Stages in Training)
0:17 Procedural Ambush Room Drill
0:25 Blind Exam #1: Real Stage 1 (Zero Prior Exposure)
0:45 Screen-Wrap Geometry & Live Radar
1:01 Challenge #1: Mid-Tower Enemy Attrition
1:21 Surviving the Mid-Stage Specknose Door Trap
1:36 High Tower Gauntlet & Narrow Upper Ledges
1:54 Blind Exam #2: Completely Unseen Stage 2
2:35 Episode 1 Baseline Stats & Goals for Episode 2

Episode 1 Baseline Results:
• Held-Out Procedural Gym: 267 / 308 (86.7% with enemies)
• Specknose Ambush Rooms: 40 / 50 (80% cleared, 97–100% Stage 1 escape)
• Blind Real Stage 1 (50-run exam): 1,682 px median • 2,128 px p90 • 2,387 px max
• Blind Real Stage 2 (50-run exam): 1,281 px median • 1,958 px p90 • 2,150 px max

Next Up in Episode 2:
Tougher high-altitude combat endurance and cleaner narrow-ledge recovery above 2,000 pixels to turn deep blind climbs into consistent clears.

#KidIcarus #ReinforcementLearning #AI #NES #MachineLearning #RetroGaming #MacBookPro
```

## Pinned Comment

```text
All code, specs, and experiment logs for this Pure Gym run are open source here: https://github.com/wblakecaldwell/kid-icarus-trainer — what should we test next for Episode 2?
```
