# lunar-film-trace/1

One real test episode of the frozen proposal study (`research/results/proposal/study`), re-run exactly as it was
tested and replayed tick by tick by `research/lunar/film_traces.py`. `index.json` lists the traces, the map and
seed selection rules and the study provenance (`traces[]`: id, file, controller, label, seed, setting, map_index,
side, team, metrics, test_row_match).

- Grid: `terrain[y][x]` is 0 free, 1 hazard, 2 POI, 3 lander; `y` grows downward. Positions are `[x, y]`; a cell
  is the index `y*side + x`. Heading `h` faces `directions[h]` = `[dx, dy]` (0 north/up, 1 east, 2 south, 3 west).
  Actions: 0 turn left, 1 turn right, 2 forward, 3 send.
- Top level: schema, id, controller, label, seed (null for hand rules), setting, suite, map_index, map_sha256
  (SHA-256 of the map's uint8 bytes), side, horizon, team, peer (rover-to-rover radio on), auto_send, blackout
  (received maps hidden from the actor; radio unchanged), terrain, lander, targets (cells counted by coverage),
  start {pos, heading}, initial_seen[r] (cells rover r sees at t = 0), directions, end {pos, heading}, metrics
  (the 13 replayed metrics), test_row (the study's CSV row), test_row_match (all recorded final metrics equal it
  exactly), frames.
- `frames[k]` is tick t = k + 1: pos and heading before acting; actions; links {lander[r], peers [[i, j]]} at the
  start of the tick; sends [{from, to_lander, to (rover indices), useful (carried a target cell the lander or a
  receiving rover lacked)}]; received[r] (cells newly added to rover r's map from packets); delivered (target cells
  newly reaching the lander); relayed (delivered cells that no uploading rover saw itself); moved[r] (forward
  succeeded); seen[r] (cells newly seen after moving); coverage, relay_cells and sends_total after the tick.
- Cell lists are deltas. Rover r's map is the lander and start cells plus initial_seen[r] and every earlier
  seen[r] and received[r] (hazards included); coverage is the running count of delivered cells / targets.
- Within a tick: every send carries the sender's map as it was at the start of the tick and is merged at the end
  of the send phase (one hop per tick); then rovers turn or move (no move into a hazard, the lander or a cell
  occupied at the start of the tick; two rovers claiming one cell both stay); then each rover senses. The episode
  ends at full coverage or at the horizon.
