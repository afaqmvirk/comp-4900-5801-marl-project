# Image sources and material prompt

## Opening photographs

| Local file | Source | Credit |
| --- | --- | --- |
| `public/images/tycho.png` | [Tycho crater oblique view](https://science.nasa.gov/resource/tycho-crater-oblique-view/) | NASA/Goddard/Arizona State University |
| `public/images/apollo-terrain.jpg` | [AS17-145-22162](https://images.nasa.gov/details/as17-145-22162) | NASA/JSC, Apollo 17 |
| `public/images/cadre-rovers.jpg` | [PIA26346: CADRE rovers and hardware in a JPL clean room](https://www.jpl.nasa.gov/images/pia26346-cadre-rovers-hardware-in-jpl-clean-room/) | NASA/JPL-Caltech |

The CADRE photograph shows hardware on Earth. The film does not present it as
a photograph of robots operating on the Moon. Photographs use slow crops and
dissolves. The CADRE image is resized to 2400 by 1350 for web delivery.

## Generated regolith

Saved asset: `public/images/regolith.png`.
Generated with the built-in `image_gen` tool, opaque background, 20 October 2026.
It is a visual game material, not a measured lunar surface dataset.
The original generated file remains in the Codex generated-images directory;
the project consumes the copy in this repository.

Complete prompt:

> Create one square, perfectly top-down, orthographic seamless tileable PBR base-colour texture asset for a realistic lunar rover video game. This is a MATERIAL TEXTURE, not a landscape picture. Cover the entire image edge to edge with neutral grey lunar regolith: extremely fine dry powder and irregular granular grit, sparse tiny angular grey basalt fragments and shallow scattered micro-impact dimples. Restrained, natural variation at several scales, photographic detail, subtle small stones. Surface covers about 2 metres square. Neutral diffuse even lighting, no cast shadows, no directional light gradient, no specular reflections, no baked ambient occlusion, no horizon, no sky, no objects, no rovers, no text, no grid, no footprints, no large rocks, no large craters. Very fine dust should dominate, not pebbles. Seamless edges matching horizontally and vertically. Grayscale, absolutely no brown or beige tint. High resolution texture, physically plausible lunar soil. Save as a single opaque square image.

## Models, fonts, and diagrams

The identical four-wheel rover models, stationary lander, camera choreography,
lighting, procedural relief, solar-cell texture, and diagrams are original
Three.js/SVG code. They are explanatory models, not NASA engineering assets.
Physical surface relief is decorative and does not alter the discrete movement
rules. CMU Sans Serif is bundled locally; see `public/fonts/OFL.txt`.
