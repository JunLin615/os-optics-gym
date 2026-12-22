# Red beam relay

This original Gym evaluation family uses a 635 nm Gaussian alignment laser
and two ideal lenses. A fixed −40 mm lens at 30 mm expands the beam. Move the
+40 mm lens along the 95–110 mm rail to bring the beam radius at the 163 mm
screen to at most 0.017 mm. The parent starts at 110 mm. This is a separate
optical layout from the green single-lens training design. Neither family uses
a catalog part or an entrant design.

The [native Project](project.json) uses `opensci.project` 2.0. Its SHA-256 is
`45bec01d5b0a5c3fe35c8d763c47ac7a1701d5647ff7d211163995b328133f56`.
Keep the [MIT notice](LICENSE) with copies and mark variants as derivatives.
All descendants remain in the evaluation family.

The [local OS simulations](readings.json) give a radius of about 0.17566 mm
at 110 mm and 0.00964 mm at 100 mm. Only 100 and 101 mm meet the local target.
Applying the 105 mm setting from the green example misses it. Ideal lenses
omit aberrations. These observations establish neither manufacturing
performance nor official Arena results.

From the root with the same [pinned developer inputs](../../tools/native-requirements.txt)
and [comparison rules](../focus/README.md), run the following optional check.

```sh
uv run --no-project --python 3.12 --with-requirements tools/native-requirements.txt python -m tools.verify_native --family red-relay
```
