# Editing footage where the picture is the story (placing objects, product moments)

Transcript and silence cannot find "the shoe lands". `pve/actions.py` + `pve/assemble.py` add what was missing:

1. **Look first.** Contact sheets every 2 s find the structure (talking, handheld placing, fixed-camera shelf). Then 0.5 s sheets, then
   10 fps strips around each event, then 30 fps strips (`actions.strip`) around the candidate contact frame.
2. **Numbers propose, eyes decide.** `actions.motion_energy/activity/settle_time` proposed contact times; checking 10 events at 30 fps showed the
   heuristic was 1-3 frames off in about half of them and my first visual estimates from 0.1 s sheets were 0.1-0.15 s *late*. Contact times in the
   timeline come from the 30 fps strips.
3. **Cuts:** action cut = enter the clip just before the object arrives, leave after it lands and the hand starts to leave; consecutive shots on the same
   shelf accumulate, so the shelf appears to fill by itself (match cut). `kind: "hold"` freezes one frame for a stop-motion state change.
4. **Sound:** natural contact sounds are measured first (`natural: true` when the source already has a transient >8 dB over the room); effects are added
   only where the room is silent (version A) or everywhere (version B), aligned by the *transient* of each effect file (`peak_s`), not its start.
5. **HDR:** an iPhone HLG clip is tone-mapped (zscale + mobius, desat 0) to BT.709 per piece; resizing happens in the same pass.
6. **Pieces:** each clip is rendered alone (seek, decode only what is needed), then joined; this keeps memory flat on a 5-minute 4K source.
