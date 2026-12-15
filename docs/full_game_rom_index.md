# Full-Game ROM & RAM Index (Worlds 1–3 and Fortresses)

Verified read-only emulator and PRG-ROM index covering Worlds 1–3 (`1-1`..`3-3`), Fortresses (`1-4`, `2-4`, `3-4`), and Sky Palace (`4-1`) for NES *Kid Icarus* (USA ROM, Mapper 1, 8 x 16 KB PRG banks). All tile physics, enemy tables, and RAM offsets below were cross-checked between live emulator RAM dumps and PRG code inspection.

---

## 1. Area, Stage, and Global Player RAM Map

| Address | Meaning | Observed Values |
| --- | --- | --- |
| `0x00A0` | Master area selector | `2` = World 1 (Underworld), `3` = Fortress 1-4, `4` = World 2 (Overworld), `5` = Fortress 2-4, `6` = World 3 (Skyworld), `7` = Fortress 3-4, `8` = World 4 (Sky Palace) |
| `0x012F` | World index (0-based) | `0` = World 1, `1` = World 2, `2` = World 3, `3` = World 4 |
| `0x0130` | Stage index within world (0-based) | `0` = X-1, `1` = X-2, `2` = X-3 (`0` inside fortresses; HUD sets `0x0139 = 4` when `0x003A >= 0x10`) |
| `0x003A` | Mode / room sub-state | `0x00` = main stage, `0x01..0x0F` = side-room / transition states, `>= 0x10` (`0x15` active) = fortress mode |
| `0x0046` | Fortress room grid index (`0..63`) | 8x8 room grid coordinate (`row * 8 + col`); all 3 fortresses start at `0x1B` |
| `0x0049..0x004A` | Active screen/room layout pointer | Side rooms in W1/W3 map into Cart RAM (`0x77C5..0x7FF0` in W1); W2 screens point to Bank 2 (`0xB11B..`); Fortress rooms point to Bank 5 (`0x9C06..`) |
| `0x006B` | Boss health | e.g., `100` (`0x64`) in Fortress 1-4 (Twinbellows) |
| `0x006F` | **Pit eggplant-curse flag** | `0` = normal, `1` = eggplant-cursed (shooting disabled; cleared in fortress hospital room type `0x15`) |
| `0x00A6` | Pit current health | Starts at `7` (1 bar); max = `(RAM[0x00AA] + 1) * 8 - 1` |
| `0x00AA` | Pit health containers (0-based) | `0` = 1 bar (max 7 HP) |
| `0x001C`, `0x001D` | Pit signed X/Y velocity | `0x001C` clamps to `[-8, +8]` normally, `[-64, +64]` on slippery ice (`0x48..0x4F`) |
| `0x001E` | Grounded / airborne flags | `0` = grounded; bit 7 (`0x80`) = jumping/airborne, bit 6 (`0x40`) = falling |
| `0x00FC` | Scroll X fine/unused in vertical | `255` in vertical worlds |
| `0x00FD` | Vertical scroll Y (`0..239`) | Wraps at 240 in vertical stages (Worlds 1 & 3); `0` in World 2 |
| `0x00FE` | Horizontal scroll X (`0..255`) | Wraps at 256 in World 2 (Overworld); increments `0x04D1` on wrap |
| `0x04D1` | Screens progressed (1-based) | Vertical screens climbed (W1, W3) or horizontal screens walked (W2) |
| `0x0500..0x05EF` | **Live decoded metatile buffer A** | 15 rows x 16 cols (240 bytes) of active screen/room tile IDs |
| `0x0600..0x06EF` | **Live decoded metatile buffer B** | Second 15x16 screen buffer for scrolling seam (unused/zero in single-screen fortress rooms) |
| `0x005E` | Active nametable/tile buffer high byte | Alternates `5` (`0x0500`) and `6` (`0x0600`) across screen boundaries |
| `0x0720`, `0x0723` | Pit screen Y, screen X | Center hitbox at `(x, y - 4)` |
| `0x0721` | Pit life/play status | `0x80` (128) playing in stages, `0x81` (129) playing in fortresses, `0xC0` (192) dying, `0x00` gone |
| `0x0728` | Pit invincibility / hit-flash timer | Non-zero prevents contact damage and eggplant curse |
| `0x0750..0x0757` | Stage item pickup slot | `0x0751 == 0x81` (129) active; `0x0752`: `0` = Harp, `1` = Health Chalice |
| `0x0700..0x07FF` | Object / enemy table | 32 slots x 8 bytes (`+0`: Y, `+1`: kind, `+2`: state/dir, `+3`: X, `+7`: live HP). `0x0720` = Pit, `0x0728` = iframes. |

---

## 2. Universal Metatile Physics & Special Tile IDs (All 4 Environments)

The engine samples 7 tiles around Pit into `0x04D3..0x04D9` (feet left/right, torso left/right, upper sides, head) from the live buffers `0x0500`/`0x0600` and classifies every metatile ID universally in Bank 7 (`0xCD24`, `0xCF66`, `0xD058`, `0xD106`, `0xD185`, `0xD1EF`, `0xD21C`, `0xD244`) plus area-specific door/special hooks (Bank 2 `0x9426`, `0xA8D8`, `0xAB5B`; Bank 3 `0xB58D`; Bank 5 `0x98E0`):

| Tile ID Range | Universal Physics Class | Exact Hardware Behavior & Seen IDs |
| --- | --- | --- |
| `0x00..0x1F` | Empty / Passable Decor | Non-colliding air, pillars, bushes, clouds, statues (`0x00..0x16`). |
| `0x20..0x2F` | **Doors & Portals** | Checked by `tile & 0xF0 == 0x20` (Bank 7 `0xCD24`). Stage exits/side doors: `0x24`, `0x25`, `0x27`, `0x29` (under solid top `0x50`). Fortress side doors: `0x2A` (under `0x50`). **Fortress upward ceiling doors / ladders**: `0x2E`, `0x2F` (require pressing standalone `UP` at `y & 0xF8 == 0x20`, Bank 5 `0x98E0..0x992D`). |
| `0x30..0x37` | **Hazards (Lava / Thorns / Spikes)** | Checked by `tile & 0xF8 == 0x30` (Bank 7 `0xCF6F`). Deals 1 HP damage every 32 frames (`RAM[0x14] & 0x1F == 0`). Seen: `0x30..0x32` (W1 lava, W2 thorns/lava, Fortress lava), `0x33` (W3 thorns/hazards). |
| `0x38..0x3F` | **Hot Springs (Healing Water)** | Checked by `tile & 0xF8 == 0x38` (Bank 7 `0xCF6B`). Heals +1 HP every 32 frames up to max HP. Seen: `0x38` in Fortresses 1-4..3-4 (rooms with healing springs). |
| `0x40..0x47` | **Thin Floors / Clouds** | One-way standable (`>= 0x40`); jump up through and crouch-drop (`DOWN`) through (`< 0x50`). Seen: `0x40` (W1, Fortresses), `0x40..0x42` (W3 clouds). |
| `0x48..0x4F` | **Slippery Ice (Thin Floor)** | Checked by `tile & 0xF8 == 0x48` (Bank 7 `0xD106`). One-way standable + crouch-droppable, with low-friction ice momentum (`0xD08B`, velocity range `[-64, +64]`). Seen: `0x48` (W1), `0x48..0x4C` (W2), `0x48..0x49` (Fortresses). |
| `0x50..0x67` | **Solid Walls & Floors** | Full 4-way solid collision; blocks movement, jumps, and crouch-drops. Start door `0x51/0x52` is non-interactive solid in stages. Seen: `0x50..0x62` across all 4 environments (`0x50` door top sits above `0x20..0x2A`). |
| `0x68..0x69` | **Fortress Downward Floor Doors** | Checked in Bank 5 `0x98FC..0x9908` (`$04D3 == 0x69` or `$04D4 == 0x68`). Pressing `DOWN` enters the room below. |
| `0x6E` | **Crumbling / Breakable Floor (W2)** | Checked in Bank 2 `0xA8D8`. When Pit stands grounded on `0x6E`, both tiles clear to `0x00` and spawn falling debris. |
| `0x6F` | **Special Solid / Spawner Block** | Checked in Bank 2 `0xA678` (W2) and Bank 5 `0x833B` (Fortresses). Solid block tied to enemy/item spawns. |
| `0x70..0xFF` | **Fortress Semi-Solid Ledge / Bridge** | Seen: `0x70` (228 occurrences across Fortress 1-4..3-4 templates, pieces `0x06`/`0x07`). Standable from above (`>= 0x40`), NOT crouch-droppable (`>= 0x50`), but passable horizontally (`0xD18F`, `0xD1C3`) and jumpable up through from below (`0xD247`). |

---

## 3. World & Fortress RAM/ROM Layout Offsets

| Environment | PRG Bank | Scroll Mode & Wrap | Stage/Room List | Piece Table | Enemy Tables | Damage / HP Table |
| --- | --- | --- | --- | --- | --- | --- |
| **World 1** (`1-1`..`1-3`, 12/14/20 screens) | Bank 2 | Vertical up (`0x00FD`, `0x04D1`), **wraps horizontally** | `0x7BF0` (Cart RAM; `1-1` at `0x7C1A`) | `0x7C7C` (Cart RAM) | 4 ptr tables: `0x7CD0, 0x7D05, 0x7D3A, 0x7D6F` (`1-1`..`1-3` contiguous: `0x7CD6, 0x7D0B, 0x7D40, 0x7D75`, 46 screens `0..45`) | `DMG = 0x7E40`, `HP = 0x7E20` (`dmg - 0x20`, Cart RAM) |
| **World 2** (`2-1`..`2-3`, 27/30/30 screens) | Bank 2 | Horizontal right (`0x00FE`, `0x04D1`), **no horizontal wrap** | `0xBB04` (Bank 2 ROM) | `0xBBE2` (Bank 2 ROM) | 2 ptr tables: `0xBC3F, 0xBCF9` (Bank 2 ROM) | `DMG = 0xBEB4`, `HP = 0xBE96` (`dmg - 0x1E`, Bank 2 ROM) |
| **World 3** (`3-1`..`3-3`, 11/14/16 screens) | Bank 3 | Vertical up (`0x00FD`, `0x04D1`), **wraps horizontally** | `0x772B` (Cart RAM; `3-1` at `0x7755`, `3-2` at `0x776D`, `3-3` at `0x778B`) | `0x77AD` (Cart RAM) | 4 ptr tables: `0x77E1, 0x781B, 0x7855, 0x788F` (`3-1`..`3-3` contiguous: `0x77E7, 0x7821, 0x785B, 0x7895`, 41 screens `0..40`) | `DMG = 0x7959`, `HP = 0x7939` (`dmg - 0x20`, Cart RAM) |
| **Fortresses** (`1-4`, `2-4`, `3-4`, 30/50/64 active rooms on 8x8 grid) | Bank 5 | Single-screen 12x16 rooms (`0x0046`), **no horizontal wrap** | `0x7027` (42 room templates in Bank 5); 8x8 map grid at `0x70AF` (2 bytes/room: template/type + door mask) | `0x707B` (Cart RAM ptrs -> Bank 5) | `0x7130..0x716F` (1 byte per room on 8x8 grid; `0x60..0x62` = Eggplant Wizards, `0xF0` = Boss room) | `DMG = 0x7243`, `HP = 0x7221` (`dmg - 0x22`, Cart RAM; reloaded per fortress) |

### Fortress 8x8 Grid Landmarks (Verified in RAM)
- **Fortress 1-4** (`A0=3`): start `0x1B`, active rooms `30`, hospital (`type=0x15`) at `0x16`, boss (`en=0xF0`) at `0x36`.
- **Fortress 2-4** (`A0=5`): start `0x1B`, active rooms `50`, hospitals at `0x17`, `0x30`, boss at `0x2D`.
- **Fortress 3-4** (`A0=7`): start `0x1B`, active rooms `64`, hospitals at `0x0B`, `0x2E`, boss at `0x06`.

---

## 4. Enemy Families, HP/Damage Tables, and Universal Behavior Traits

Each active object slot (`0x0700..0x07F8`, step 8) encodes its family as `fam = (RAM[base + 1] >> 3) & 0x0F` (`0..15`), while `kind = RAM[base + 1] == 107` (`0x6B`) denotes a dropped Heart pickup. Live HP is stored at `RAM[base + 7]` when initial `HP > 1`.

### 4.1 Per-World HP & Contact Damage Tables (`fam = 0..15`)

| Env | Table | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **W1** | HP (`0x7E20`) | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 2 | 1 | 4 | 2 | 10 | 8 | 10 | 2 | 0 |
| **W1** | DMG (`0x7E40`) | 1 | 2 | 1 | 1 | 2 | 1 | 1 | 2 | 1 | 4 | 1 | 10 | 8 | 2 | 2 | 0 |
| **W2** | HP (`0xBE96`) | 1 | 2 | 1 | 1 | 2 | 3 | 1 | 0 | 2 | 10 | 2 | 1 | 1 | 10 | 1 | 1 |
| **W2** | DMG (`0xBEB4`) | 1 | 2 | 1 | 1 | 3 | 1 | 1 | 0 | 1 | 3 | 1 | 1 | 1 | 2 | 1 | 255 |
| **W3** | HP (`0x7939`) | 1 | 1 | 1 | 1 | 1 | 2 | 2 | 6 | 3 | 4 | 4 | 10 | 10 | 10 | 1 | 0 |
| **W3** | DMG (`0x7959`) | 1 | 2 | 1 | 2 | 2 | 2 | 2 | 0 | 2 | 4 | 3 | 3 | 3 | 2 | 1 | 0 |
| **F1-4** | HP (`0x7221`) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 6 | 1 | 2 | 1 | 1 | 10 | 1 | 1 |
| **F1-4** | DMG (`0x7243`) | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 2 | 1 | 1 | 2 | 1 | 1 |
| **F2-4** | HP (`0x7221`) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 8 | 2 | 3 | 1 | 1 | 10 | 1 | 1 |
| **F2-4** | DMG (`0x7243`) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 2 | 1 | 1 | 2 | 1 | 1 |
| **F3-4** | HP (`0x7221`) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 4 | 10 | 3 | 4 | 1 | 1 | 10 | 1 | 1 |
| **F3-4** | DMG (`0x7243`) | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 2 | 3 | 2 | 3 | 1 | 1 | 2 | 1 | 1 |

### 4.2 Universal Behavior Trait Classification by World & Family

Each active hostile entity maps to 5 binary universal behavior traits used in `obs_version=5`:
`[flying_wall_phasing, ground_crawler, summoner_spawner, projectile_hazard, curse_or_special]`:

| Family (`kind >> 3`) | World 1 (Underworld) | World 2 (Overworld) | World 3 (Skyworld) | Fortresses (1-4..3-4) |
| --- | --- | --- | --- | --- |
| `0` | Projectile / effect (`proj`) | Projectile / fire (`proj`) | Projectile / lightning (`proj`) | Thrown eggplant / projectile (`proj`, `curse` when eggplant in slots `0x78`/`0x98`) |
| `1` | Reapette / flying attacker (`fly`) | Flying projectile/hazard (`fly`, `proj`) | Flying attacker / Daphne (`fly`) | Flying orb / skull (`fly`) |
| `2` | Shemum / blue snake (`ground`) | Ground crawler / Monolith/Snake (`ground`) | Ground crawler / Snowman/Crawler (`ground`) | Ground crawler / Totem/Slime (`ground`) |
| `3` | Mcgoo / lava/floor shooter (`ground`, `proj`) | Ground shooter / Octos (`ground`, `proj`) | Ground crawler / shooter (`ground`, `proj`) | Flying / hopping orb (`fly`) |
| `4` | — | Flying swooper / Monoeye-W2 (`fly`) | — | Fortress flying/phasing orb (`fly`) |
| `5` | Nettler / wall-crawler (`ground`) | Ground/hopper (`ground`) | — | Fortress turret/shooter (`ground`, `proj`) |
| `6` | Monoeye / flying wave (`fly`) | Flying wave / Mick (`fly`) | Flying wave / Zuree (`fly`) | Fortress wall-phasing flier (`fly`) |
| `7` | Komayto / ground/wall patrol (`ground`) | Ground patrol (`ground`) | Heavy ground / patrol (`ground`) | Fortress ground walker / guardian (`ground`) |
| `8` | Red Flier / swooper (`fly`) | Flying swooper (`fly`) | Sky flier / swooper (`fly`) | Fortress heavy flier/knight (`fly`) |
| `9` | Heavy special (`special`) | Heavy ground / Erinus (`ground`, `special`) | Heavy special (`special`) | Fortress mini-flyer (`fly`) |
| `10` | Blue Flier / fast swooper (`fly`) | Fast flying swooper (`fly`) | Fast sky swooper (`fly`) | Fortress fast flier (`fly`) |
| `11` | Heavy / mini-boss (`special`) | — | Flying sky guardian / Roc (`fly`, `special`) | Fortress heavy special (`special`) |
| `12` | Heavy / mini-boss (`special`) | — | Flying shooter / Cherub-foe (`fly`, `proj`) | Fortress special (`special`) |
| `13` | **Reaper** (`ground`, `summoner`, `special`; Specknose `kind=105/106` in side rooms: `fly`) | **Reaper / Heavy** (`ground`, `summoner`, `special`) | **Reaper** (`ground`, `summoner`, `special`) | **Eggplant Wizard** (`ground`, `summoner`, `curse`) |
| `14` | **Reapette** (`fly`, summoned by Reaper) | Enemy shot / crawler (`ground`, `proj`) | **Reapette** (`fly`, summoned by Reaper) | Fortress projectile / minion (`fly`, `proj`) |
| `15` | Stage special / Pluton (`ground`, `special`) | Special / Pluton (`special`) | Stage special (`ground`, `special`) | Fortress Boss / special (`special`) |

Notes:
- In side rooms (`in_room=True`), `kind=105/106` (Specknoses, `fam=13`) are flying wall-phasing enemies (`fly=1`, `ground=0`, `summoner=0`).
- In Fortresses (`RAM[0x003A] >= 0x10`), `fam=13` (`kind=0x68..0x6F`) is the **Eggplant Wizard** (`ground=1, summoner=1, curse=1`), and active thrown eggplants occupy slots `0x0778` and `0x0798` (`proj=1, fly=1, curse=1`) and set `RAM[0x006F] = 1` on hit.
- World 1 enemy tables span 46 valid screens (`0..45`): `1-1` (`0..11`), `1-2` (`12..25`), `1-3` (`26..45`). Active non-empty screens span families `{2, 3, 5, 8, 10, 13}`.
