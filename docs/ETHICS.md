# Rules this project operates under

These are constraints on the code, not aspirations. Where a rule has a
mechanical consequence, that consequence is named.

## Training

**The agent is trained in our own simulator (`src/regatta_rl/sim/`, Phase 1),
never by playing thousands of online races.** Reinforcement learning needs
millions of steps; taking those from the live game would mean hammering
someone else's servers for our own benefit. The simulator makes the sample
cost ours to pay.

A direct consequence: the simulator is a guess until it is calibrated. Its
polar diagram is hand-written and wrong, and Phase 4 fixes it from a modest
amount of recorded gameplay (HUD speed vs true wind angle). That is the only
thing real gameplay data is used for.

## Interaction with the real game

**Pixels in, inputs out.** The only two channels are:

- reading: screenshots of one browser page, via Playwright;
- writing: key presses and clicks sent to that same page, via Playwright.

Explicitly **not** done, anywhere in this repo: reading or replaying the
game's network traffic, WebSocket messages or HTTP API; inspecting or
calling its JavaScript; reading its memory or files; decompiling anything.
Every action has a keyboard shortcut in the game, so `configs/controls.yaml`
binds keys only. If a click is ever needed, it is stored as a normalised
viewport coordinate rather than a DOM selector — a selector would be reading
the game's internals, a coordinate is what a human's hand has.

No global screen capture and no global keyboard/mouse control: the agent can
only see and touch the one page it opened. If that window is not focused,
nothing happens.

## The site's bot check, and where pictures of the game come from

The game's site sits behind a bot check (Cloudflare, "Verify you are
human"), and a Playwright-controlled browser does not pass it: on
2026-11-30 the capture tool (`perception/capture.py`) recorded nothing but
the verification page. **This project does not get past it.** Making an
automated browser look like a person's is exactly the evasion ruled out
below, and the check is a clear statement of what the site wants.

So, for Phases 3 and 4, pictures of the game come from **the player's own
screen recordings** (the Mac's recorder, the game window only), turned into
frames by `perception/video.py`. That is a human taking their own
screenshots, which is all those phases ever needed.

**Open question for Phase 5.** The live loop was designed around one
Playwright page, and that page cannot be opened. Any alternative (for
example capturing the player's own browser window) touches the rules on
global capture and input. It is decided only after reading the Terms of
Use, and written down here before any code is written.

## Other players in the recordings

A recording of a public race shows other players' names: in the
leaderboard, and in the 3D view (labels above boats, chat messages), where
they can appear anywhere. Recordings stay on the player's machine (`data/`
is git-ignored). **Whole frames never leave it.** What may go to an outside
service (for example a labelling tool) is crops of the instruments and the
course map (`configs/screen.yaml`), which show no names; or frames from
tutorial and practice sessions, with no one else in them.

## Where it is allowed to play

Tutorial/training section, single-player and practice modes, or private
races on my own account. **Never** ranked races, championships, or public
races against other people. Beating a human who did not consent to racing a
bot is the thing this project is not for.

## Default is advice, not control

Live mode is **advisor** by default: the suggested action is drawn on the
screenshot and shown in a separate window, and no input is sent. Autopilot
requires an explicit CLI flag, and when it is on there is a kill-switch
hotkey (`kill_switch` in `configs/controls.yaml`) and a visible on-screen
indicator. A viewer of the recorded session can always tell whether the
agent was driving.

## No evasion

Nothing in this repo is designed to make the agent look human or to evade
bot detection — no randomised "human-like" delays, no jitter added for
camouflage, no spoofed user agents. The control rate is whatever the control
loop honestly needs, and it is logged. If a timing value exists, it is there
for stability, and the commit that added it says so.

## Terms of Use

**Gate on Phase 5:** before the first live-input session, read Virtual
Regatta's [Terms of Use](https://www.virtualregatta.com/en/tou/) and confirm
that the rules above are consistent with them. If they are not, the rules
here lose. Phases 0-4 touch the game only as a human player taking their own
screenshots.
