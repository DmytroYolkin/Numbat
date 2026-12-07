# #148 — Extract RGB-D pairs from record_frames bags with bounded timestamp skew

| Field | Value |
|---|---|
| Issue | #148 |
| PR | See linked pull request |
| Date | 2026-12-07 |
| Status | Fix verified against the real robot bag |

## Result

`record_frames.sh` selects colour/depth pairs with a documented 20 ms maximum skew and preserves both source stamps. Before this change the extractor CLI subscribed to the default `/camera/…` bag topic names, and extraction with explicit API topic names still rejected every pair in the real capture because it required exact stamps.

The CLI now accepts the recorded topic names and a pairing tolerance from 0 to 20 ms. Exact matches remain the default. Tolerant mode consumes each image once in chronological order, discards images without a partner within tolerance and retains the original depth stamp and skew in each manifest entry. Existing equal-size, same-optical-frame and minimum-colour-spacing checks remain in effect. Operators must still independently establish physical depth registration.

| Trial | Result |
|---|---|
| Original API against the 9-set #135 stationary MCAP with actual topic names | 0 exact pairs, extraction failed |
| ROS Jazzy dev container, perception tests | 19 passed, including out-of-tolerance discard, strict-mode preservation, original stamps and existing exact-match extraction |
| Updated CLI against the same MCAP, explicit capture topics and 20 ms tolerance | 9 frames, 0 unpaired images, colour spacing min 1.000109 s and p50 1.004039 s, max pair skew 18.668 ms |

Validation command, with the bag and output paths set locally:

```bash
numbat-dataset extract BAG OUTPUT --session pilot-stationary --lighting "indoor lab, unmeasured" \
  --depth-is-aligned --color-topic /capture/color/image_raw --depth-topic /capture/depth/image_raw \
  --max-pair-skew-ms 20
```

Evidence: DaBai DC1 in the LIMO Jazzy lab image, camera-only capture at a 15 FPS driver setting and at most 1 Hz pair recording. The Jetson was previously observed in 15 W mode in this session. The hardware evidence, previews and extracted pilot frames are in the local ignored `robot-captures/2026-12-07_11-31-39-pilot-yolo-stationary/evidence` folder. This was an extraction diagnostic for #135 and does not qualify the bag for training.

## Decision and follow-up

Apply the existing recorder tolerance only when requested, preserving real timestamps instead of rewriting depth stamps to equal RGB. #135 still must validate physical alignment, storage and the driving capture.
