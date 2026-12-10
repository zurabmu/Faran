---
status: draft
---

# Composability

A component of Faran can be combined with any other component whose types fit, because no component depends on the **state representation** or the **data layout** of another component.

## Decoupled Components

Every component in Faran is designed to depend as little as possible on other components. For example, a cost function does not assume a particular state representation. Instead, extractors or other components are passed to the cost function, and the passed components retrieve the information from which the cost is computed. Structural subtyping could serve the same purpose, but with so many components and possible combinations, passing explicit components that connect other components is clearer.

The library is still statically typed, so that incompatible components cause type errors. For example, a state estimator for the unicycle model used directly with a bicycle model for motion prediction is a type error, because the unicycle estimator does not estimate all of the state that the bicycle model needs for the prediction.
