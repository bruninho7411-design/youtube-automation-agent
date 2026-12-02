# Dra. Vanessa — what went wrong in round 1 and what the profile now enforces

| Round-1 choice | Why it read as "filter" / "cut too much" | Round-2 rule (profile `clients/dra-vanessa-natural`) |
|---|---|---|
| HLG -> SDR with `tonemap=mobius`, `npl=1000` | darkened mid-tones (face luma 121 vs ~136-176 in faithful conversions) and flattened skin contrast | `npl=203` (HLG reference white = SDR 100 %), `hable`, `desat=0`; nothing else |
| `colorbalance` + `eq=contrast=1.03` "gentle grade" | any grade on a dermatologist's skin reads as retouching | no grade at all |
| slow push (zoom 1.00 -> 1.03) on every talk clip | per-frame rescale + recompression softens fine texture | no zoom |
| x264 crf 11 intermediates + crf 17 final | two lossy generations; skin micro-texture lost | FFV1 lossless intermediates, single x264 crf 14 `-tune film` |
| 52 s from 5:22, 23 clips, pauses shaped to 0.34 s | speech chopped; gestures and pauses gone | speech kept whole; only dead time and one filler gap removed; <=180 s for Reels |
| montage of 0.7 s handheld shots | read as hectic, not "organized" | action cuts only in organizing sequences; fixed-camera clean states progress calmly (0.75-1.1 s) |

Measured on the same source frames (Laplacian variance of the face region, relative to a direct faithful conversion of the
source frame): rejected edit 0.6x, round-2 edit ~1.0x. See the delivery report for the exact numbers of each video.

## Round 2, after the reference arrived (Duda, reel Dekg7Tkt679)
The reference is *not* stop-motion: a fixed top-down camera, each product shown and placed in real time while she talks, jump cuts only
between items (19 shots in 2:24, median 4.5 s, one 48 s shot), no added sound effects, natural colour. Round-2 v1 still used frozen
"clean-state" holds and 0.7 s action shots with clicks; they were replaced by real-time placements (1-5 s each) cut only at the waits,
and the clicks were removed. Title rebuilt in the reference's style (serif cream-butter, italic last line, sparkles, word-by-word).
