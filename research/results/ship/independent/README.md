# Independent release checks

The independent analysis reproduced the release and historical teams' mean raw deliveries, coverage, communication metrics and tenth percentiles on all three confirmation suites. It joined each CSV row to its terrain hash, checked dispatch using only the public lander coordinates, rebuilt both denominators from the terrain, and reproduced all 15 paired 97.5% intervals from the per-map differences. Deterministic teams contributed one trajectory per map. The historical team's two action draws were averaged within map.

| Additional replay | Historical cells / POIs | Release cells / POIs |
|---|---:|---:|
| Nominal map 37 | 2,540 / 143 | 3,251 / 185 |
| Dense map 17 | 1,292 / 100 | 2,681 / 182 |

The four archived traces are independent of the public demonstration on nominal map zero. The Python geometry and packet ledger reconstructed every movement, arbitration, fresh lander cell and POI count over 2,048 ticks and matched each ledger's archived team, draw and final counts. The released motor allocates role parameters using the public lander location, fixed region geometry and rover identity. Its shared-radio decision uses the receiver's local packet/contact features and the requester's one bit. With 36 unseen hazards and 25 unseen POIs changed, 24 paired launch ticks produced identical local features, motor actions, bits and grants. [Numerical and physical receipts](confirmed.json)

The live demo passed in a fresh, isolated headless Firefox profile on Windows. The test checked both map canvases, both delivery counters, the playback rate selector, play/pause, replay, scrubbing and a generated terrain. Returning to a typed seed reproduced its map and final counters. The archived first-map HTML also played and scrubbed with networking disabled, and displayed 3,063 cells / 179 POIs for the historical team and 3,356 / 200 for the release. [Browser receipt](browser_receipt.json)

Run `python -m results.ship.independent.check` from the research directory to regenerate the numerical checks and four physical traces.
