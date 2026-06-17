# Ablations

The paper separates two questions:

1. Whether the guidance field improves enhancement training.
2. Which GuideNet components make the degradation response stable.

The configuration files in `configs/ablations/` provide common variants:

- `dagf_no_cayley.yaml`: remove Cayley-orthogonal query constraint.
- `dagf_linear_queries.yaml`: replace query cosine projection with a linear output projection.
- `dagf_q32.yaml`: increase guidance channels to 32.
- `dagf_no_worstk_attention.yaml`: disable Worst-k fusion in the attention score head.

Use them as reference configs or copy the changed fields into `configs/dagf_vitl16.yaml`.

