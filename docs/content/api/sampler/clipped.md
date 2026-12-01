---
status: draft
---

# Clipped Sampler

Clips the samples of another sampler to a lower and an upper limit for each input, such as the effort limits of the joints of a serial chain. The MPPI planner computes the optimal input as a weighted average of the samples, so the optimal input stays within the limits as well, and the costs are computed for the inputs that the model applies.

/// backends

::: faran.samplers.clipped.basic.NumPyClippedSampler
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - decorating

::: faran.samplers.clipped.accelerated.JaxClippedSampler
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - decorating

///
