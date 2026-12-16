# AssetIQ Decisions

## D001. Judge the inspection report first

Accepted for the first experiment. Results pending.

Pérez-Zarate et al. showed that vehicle damage can be tracked across a walk-around video. AssetIQ asks what that tracking does for the person who has to verify the inspection. Does it save time while preserving the quality of the final report?

We will run one damage detector and save its predictions. A simple box-overlap matcher and ByteTrack will receive those same predictions.
This lets us see whether the way we link sightings changes what appears in the draft report. Changing the detector at the same time would make that comparison harder to interpret.

If the detector misses a visible defect throughout a clip, we will inspect capture quality and detection first. If the detector finds the defect but the tracker repeatedly gives it a new ID, we will test whether comparing the appearance of the two sightings helps.

### References

- [Pérez-Zarate et al., Vehicle damage detection with transformer-based multi-object tracking](https://doi.org/10.1016/j.engappai.2026.114725)
- [Zhang et al., ByteTrack](https://arxiv.org/abs/2110.06864)

## D002. Use SORT as the tracking baseline

Accepted for the first experiment. Results pending.

We will compare SORT and ByteTrack using the same detector predictions. SORT replaces the overlap-only matcher proposed in D001. Its motion prediction gives us a baseline for linking sightings when an object shifts between frames.

MOT17 provides labeled trajectories for checking that our tracker preserves identities and that our evaluation handles crowded scenes.
Vehicle walk-arounds will tell us whether either tracker produces fewer duplicate findings and makes an inspection report easier to verify.

### References

- [Bewley et al., Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763)
- [MOT17 benchmark archive](https://motchallenge.net/data/MOT17/)