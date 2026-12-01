# TODO

- [x] Validated orientation against a real WMS orthophoto in Barcelona. `tests/test_wms_orientation_integration.py` automatically aligns yaw 0 and yaw 90 renders with a north-up reference and verifies north/east directions.

- [x] Added a regression test: roll tilts and laterally shifts the optical axis; yaw keeps the optical axis nadir and rotates the image. See `tests/test_camera_orientation.py`.
