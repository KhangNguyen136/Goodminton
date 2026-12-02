# Recordings, games and matches

Status: built Dec 2, 2026 (API, page, cv `match-render`). Not yet tried end to end on a real long recording through the page.

## What the user wants

- **Input:** one long video, for example a 2-hour club session. It holds many games and maybe several camera setups. It can be uploaded or added from a YouTube link.
- **Games:** find the games, then let the user fix the list: include or exclude a game, change its times, add a game by hand.
- **Matches:** a match is a group of games. The user can leave any game out.
- **Statistics:** the user picks which statistics to compute and show, per match: score, heatmap, smash speed, movement, winning shot, rally length, and cutting the pauses between rallies.
- **Output, per match:**
  - one video of the included games, with the original sound, the chosen statistics drawn on it, and a chapter per game;
  - the match statistics.
- **YouTube:** the user uploads the video in YouTube Studio. The app gives the title and a description with chapters, then takes the YouTube link back. It can then delete its own copies of the video to save space. There is no API upload: Google keeps videos from unaudited apps private.
- **Heavy jobs:** processing, and finding setups, courts or games, are confirmed first, with a time estimate. Any job can be cancelled.
- **Old matches (made before this layout):** stay as they are, in their own list, with the old view.

## Decisions

- **One flow for every new video.**
  - Every upload or link becomes a **recording**.
  - Only the ingest runs automatically: it reads the video and is cheap.
  - A recording of 20 minutes or less (`LONG_S = 1200`) gets one game covering the whole video, and one match holding that game. The user sets the window and the court in that game, as before.
  - A longer recording shows "Find the games in this video" with a time estimate. Nothing heavy starts without a confirm.
  - The user can switch either way: run "Find games" on a short video, or add games by hand on a long one.
- **One output video per match**, with a chapter per included game.
- **Compute is the same full pipeline whatever statistics are chosen.**
  - Every statistic needs the rallies, and the rallies need the shuttle, the heavy part.
  - The selection decides what is drawn in the video and shown in the stats.
- **Player totals across the games of a match are only kept for named players.** Players change ends between games, so "near" in game 1 is "far" in game 2. Totals per player therefore need the players tagged with names in each game. Otherwise the stats are shown per game and per side only.

## Folder layout (api/data)

```
<rid>/                       a recording: a top-level folder like an old match
  meta.json                  {"id", "kind": "recording", "number", "filename", "url"?, "created"}
  video.<ext>, source.json, video.json, frames.parquet     (download + ingest, as now)
  status.json, job.log       recording jobs: ingest, find-setups, split-games
  setups.json, setup_<k>.jpg, setups/<k>/{court_guess.json, calibration.json}   (as now)
  games.json, game_<n>.jpg, games_scan.parquet   cv split-games output (proposals only)
  recording.json             the user's list: {"next_n", "next_m", "games": [...], "matches": [...]}
  games/<n>/                 run folder of game n (every cv stage runs here, as for an old match)
    meta.json                {"id": "<rid>.g<n>", "kind": "game", "recording", "n", "filename",
                              "window_changed": <time of the last change to start/end/type>}
    video.<ext>              hard link to the recording's video (copy if linking fails)
    source.json, video.json, frames.parquet   copied from the recording
    match.json               window {start_s, end_s, match_type, trim_* ...} (as now)
    calibration.json         copied from its setup when that setup's court is checked
    render.json              what to draw (the match's selection, see below); does not make results stale
    status.json, job.log, players.parquet, ..., stats.json, overlay.mp4, overlay_times.json, heatmap.png
  matches/<m>/               output of match m ("m1", "m2", ...)
    status.json, job.log
    match.mp4                the included games joined, original sound, statistics drawn
    match_times.json         {"games": [{"n", "offset_s", "duration_s", "spans": overlay spans of that game}]}
    match_stats.json         see below
    youtube.json             {"title", "description", "chapters": [{"t", "label"}]}
```

Old matches are top-level folders whose meta.json has no `kind`. They keep working as now.

## Ids

- A recording or old match: its folder name (`[0-9a-z]+`).
- A game: `<rid>.g<n>`, for example `3f9c0a1b2c4d.g2`. Every existing `/api/matches/{id}/...` endpoint accepts a game id and works on `games/<n>/`: window, calibration, roster, process, video-options, rallies/winner, undo, frame, video, files, labels.
  - `DELETE /api/matches/{game id}` is refused (409): remove the game through the recording instead.
- A match of a recording: `m<k>` inside the recording. Its job and status id is `<rid>.m<k>`.
- `folder(id)` resolves all three. It accepts only `^[0-9a-z]+(\.(g|m)[0-9]+)?$`.

## recording.json

```json
{"next_n": 4, "next_m": 2,
 "games": [{"n": 1, "start_s": 11.0, "end_s": 241.0, "setup": 1, "match_type": "doubles",
            "include": true, "label": "", "source": "split" | "manual" | "whole",
            "people": 4, "same_players_as_previous": false, "suggested_match": 1}],
 "matches": [{"id": "m1", "name": "Match 1", "games": [1, 2],
              "stats": {"score": true, "rally_length": true, "winning_shots": true,
                        "smash_speed": true, "movement": true, "heatmap": true,
                        "markers": true, "trim_gaps": false, "trim_before_s": 1.0, "trim_after_s": 1.0},
              "youtube_url": null, "local_deleted": false, "created": 0.0}]}
```

- **Game numbers** are never reused: `next_n` only grows.
- **`markers`** covers the player circles, the shuttle trail and the minimap.
- **A game is "processed"** when its stats.json exists.
- **A game is "stale"** when it is processed and its stats.json is older than any of: its calibration.json, its roster.json, or `meta.window_changed`.
- **After a successful split-games**, games are rebuilt from games.json:
  - Existing games that are processed are kept, and so are manual ones.
  - The other games with source "split" are replaced by the new proposals.
  - A proposal overlapping a kept game by more than half of its own length is dropped.
  - Matches lose game numbers that no longer exist.
  - One match is suggested per distinct `match` value of games.json (same players), only when the recording has no matches yet.
- **After a setup's court is checked**, its calibration.json is copied into every game of that setup that has none.

## Jobs

- **Steps:** a Job has a target id, a name, the video seconds it covers (for estimates) and steps. A step is CLI args, optionally with its own target id; that target's status is set to running, then done or failed, around the step.
- **Status:** the fields are `state` (`idle`, `queued`, `running`, `done`, `failed` or `cancelled`), `job`, `updated`, `started`, `finished`, and `step` (for example "2/4: game 3").
- **Cancel:** `POST /api/jobs/{id}/cancel`. A queued job is dropped and set to cancelled. A running job has its process tree killed (process group on macOS/Linux, `taskkill /T /F` on Windows) and is set to cancelled. Returns 404 when there is nothing to cancel.
- **Callbacks:** a successful job can run a callback in the API process. Ingest uses it to make the single game of a short recording; split-games uses it to rebuild the game list; a setup calibration uses it to copy the court into games.
- **Estimates:** `GET /api/estimate?kind=K&seconds=S` returns `{"seconds", "basis": "measured" | "default", "runs"}`.
  - Measured rates (wall seconds per video second, median of the last 10 successful runs per kind) are kept in `api/data/rates.json`.
  - The kinds are `process`, `find-setups`, `split-games` and `match-render`.
  - Defaults: process 12, find-setups 0.15, split-games 0.3, match-render 0.5.

## API (new)

| Method and path | What |
|---|---|
| `POST /api/recordings` (multipart `video`) | new recording; queues ingest; `{"id"}` |
| `POST /api/recordings/youtube` `{url}` | new recording from a link; queues download + ingest |
| `GET /api/recordings` | `[{id, number, filename, created, status, duration_s, long, games, matches}]` (counts) |
| `GET /api/recordings/{rid}` | meta, status, video, `long`, `setups` (as `/api/matches/{rid}/setups`, or null), `games` (each: recording.json fields plus `id`, `status`, `calibrated`, `processed`, `stale`, `window`, `roster` named players), `skipped`, `matches` (summaries) |
| `POST /api/recordings/{rid}/games` `{start_s, end_s, setup?, match_type}` | add a game by hand |
| `POST /api/recordings/{rid}/games/{n}` `{include?, start_s?, end_s?, match_type?, label?}` | edit a game; a time or type change rewrites its window and marks it changed |
| `DELETE /api/recordings/{rid}/games/{n}` | remove a game and its folder (409 while running) |
| `POST /api/recordings/{rid}/matches` `{name?, games, stats?}` | new match |
| `POST /api/recordings/{rid}/matches/{m}` `{name?, games?, stats?}` | edit a match |
| `DELETE /api/recordings/{rid}/matches/{m}` | remove a match and its outputs |
| `GET /api/recordings/{rid}/matches/{m}` | `{id, name, games: [game summaries], stats, status, files, match_stats, youtube, match_times, youtube_url, local_deleted}` |
| `GET /api/recordings/{rid}/matches/{m}/estimate` | `{games_to_process: [n], process_s, render_s, total_s, basis}` |
| `POST /api/recordings/{rid}/matches/{m}/process` | process the included games that are not processed or are stale, then match-render. 409 if an included game has no court |
| `POST /api/recordings/{rid}/matches/{m}/render` | match-render only |
| `GET /api/recordings/{rid}/matches/{m}/files/{name}` | match.mp4, match_stats.json, youtube.json, match_times.json |
| `POST /api/recordings/{rid}/matches/{m}/youtube` `{url, delete_local}` | keep the link; delete_local removes match.mp4 and the included games' overlay.mp4 and smashes.mp4 |
| `POST /api/jobs/{id}/cancel` | cancel (any id) |
| `GET /api/estimate?kind=&seconds=` | estimate |

The existing `/api/matches/{rid}/find-setups`, `/setups`, `/setups/{k}/...`, `/split-games`, `/games/{n}/thumb`, `/frame` and `/video` work on a recording unchanged. `GET /api/matches` lists only old matches (no `kind`).

**Before a match is processed**, the API writes the match's `stats` into each included game's render.json and its trim options into match.json.
- A game with no court checked makes the process call fail with 409: "check the court of game n first".
- A game window edit through `/api/matches/{game id}/window` does not run detect-court when the game already has a calibration.

## cv (new)

- **Overlay:** reads `render.json` when it exists. Each key switches its part of the drawing:
  - `score`: the panel score;
  - `rally_length`: the touch counter;
  - `smash_speed`: speed labels and smash lines;
  - `winning_shots`: winning shot labels;
  - `movement`: distance moved in the panel;
  - `markers`: player circles, shuttle trail, minimap;
  - `trim_*` overrides match.json.

  `overlay.json` records the options used, so a render can be reused when they have not changed.
- **`cli match-render RECORDING_DIR --match m1`:**
  - For each included game, in order: reuse `overlay.mp4` when it was drawn with this match's options, else draw it again.
  - Add the original sound for exactly the overlay's time spans, with ffmpeg run as a separate program (as `overlay.to_h264` already does; needed for match-render). Span times are shifted by the file's start time, and a span whose video and audio lengths differ by more than 0.05 s (variable frame rate) has its audio stretched to match.
  - When `heatmap` is chosen, append a 4 s card with that game's heatmap.
  - Join the games into `match.mp4` (same encoder settings, so the streams are copied, not re-encoded).
  - Write `match_times.json`, `match_stats.json` and `youtube.json`.
- **match_stats.json:**

  ```json
  {"match": {"id", "name"}, "selected": {...},
   "games": [{"n", "label", "start_s", "end_s", "score": {"near", "far"}, "winner_side",
              "rallies", "longest_rally", "players": {...stats.json players or tagged_players}}],
   "players": {"<name>": {"games", "distance_m", "winning_shots", "winning_smashes", "smashes",
                           "fastest_smash_kmh_est", "games_won"}},
   "totals": {"rallies", "longest_rally": {"n", "touches"}}}
  ```

  `players` holds only players named in roster.json. It is empty when no one is named.
- **youtube.json:**
  - The title is "<recording title> - <match name>".
  - The description lists the chapters ("0:00 Game 1 (21-15)"), the score of each game and the players' main numbers.
  - YouTube shows chapters only when there are 3 or more and each lasts at least 10 s. The page says so.

## Page

- **Sidebar:** recordings, then "Older matches", folded.
- **Recording view:** a Games tab and a Matches tab.
- **Game view:** the current match view, reached through the game id, with a breadcrumb back to the recording.
- **Confirm dialogs** with the estimate before every heavy job. **Cancel** in every progress banner.
