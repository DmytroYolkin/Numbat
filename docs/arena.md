# Arena build and survey

Use this worksheet for the initial build and the demo-room rebuild. The target dimensions and station identifiers come from [the arena config](../config/arena.yaml). The first survey will supply the as-built drawing and the measured poses.

## Build checks

| Item | Design target | As built | Deviation or observation |
|---|---|---|---|
| Arena inner dimensions | 400 × 400 cm | TBD | TBD |
| Outer and inner wall height | Approximately 30 cm | TBD | TBD |
| Inner walls | 1–2 | TBD | TBD |
| Narrowest corridor | At least 80 cm | TBD | TBD |
| Free floor directly in front of every station | At least 100 cm | TBD | TBD |
| Sorting boxes | 4 open boxes along one wall, 8 cm high | TBD | TBD |
| Home station | Near the entrance, with a tag and a docking mark | TBD | TBD |
| Floor and lighting | Matte single-colour floor, indoor light, no direct sunlight | TBD | TBD |

## Survey

1. Draw the entrance, outer walls, inner-wall endpoints, and corridor openings on the floor plan. Mark a repeatable physical origin and axis directions on the drawing. Record each wall length, wall height and corridor width in centimetres, with actual minus drawing values for deviations.
2. Mark home and the four sorting stations. Place each tag at base-camera height facing its approach space. Record the tag family, printed edge size and centre height in metres. Include the tag ID and clear space for each station.
3. Mark each station's docking reference on the floor and label ten AMCL reference marks 1–10. Mark heading arrows to preserve orientation after a rebuild.
4. Record the origin and axis relationship between the physical survey and the saved map when it becomes available. Enter poses in the `map` frame using metres for position and degrees for yaw. Keep unmeasured values marked `TBD`.
5. Photograph the whole arena and every station. Include a scale or measurement where a photo supports a dimension. Link the dimensioned drawing and photos in the [issue report](../reports/11-build-arena-stations-apriltags-and-floor-marks.md).

| Station | Tag ID | Station pose x / y / yaw (m / m / °) | Docking pose x / y / yaw (m / m / °) | Clear floor (cm) |
|---|---|---|---|---|
| home | TBD | TBD | TBD | TBD |
| box_1 | TBD | TBD | TBD | TBD |
| box_2 | TBD | TBD | TBD | TBD |
| box_3 | TBD | TBD | TBD | TBD |
| box_4 | TBD | TBD | TBD | TBD |

| Floor mark | x (m) | y (m) | yaw (°) |
|---|---|---|---|
| 1 | TBD | TBD | TBD |
| 2 | TBD | TBD | TBD |
| 3 | TBD | TBD | TBD |
| 4 | TBD | TBD | TBD |
| 5 | TBD | TBD | TBD |
| 6 | TBD | TBD | TBD |
| 7 | TBD | TBD | TBD |
| 8 | TBD | TBD | TBD |
| 9 | TBD | TBD | TBD |
| 10 | TBD | TBD | TBD |

After entering the measured values, run `python -m numbat_config --tbd` to validate the configuration and check for outstanding survey fields.
