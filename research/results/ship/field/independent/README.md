# Independent field checks

From `research`, run `python -m results.ship.field.independent.check` after the field study has written its decision. The check reads the locked roster, paired raw CSVs and original map grids.

- The promotion decision is reconstructed from integer counts on every nominal and dense map. The denominator for terrain is the number of walkable cells minus the lander and three launch cells. The science denominator is the map's discovery count. The check compares the resulting paired bootstrap bounds with the recorded bounds.
- The two panels run separately on nominal map 37 and dense map 17. A Python replay reconstructs motion, line of sight, the private map available to each rover, every radio allocation, transmitted packets, and unique receipts at each tick. It also reconstructs the selected private hazard gate when the motor uses one. The four compressed traces retain the primitive actions and full terrain for inspection.
- A separate paired test changes hazards and discoveries outside sensor range while preserving the initial rover observations. It requires identical private inputs, motor actions and one-bit radio decisions over the first 24 ticks.

A promoted demonstration can be regenerated with `python -m lunar.adaptive_mission --archive-demo` and verified with `python -m lunar.adaptive_mission --verify-demo`. Launch `python -m lunar.adaptive_mission --serve` to compare the two teams on a chosen seed at 8%, 15% or 25% hazards. The archived comparison is nominal map zero.
