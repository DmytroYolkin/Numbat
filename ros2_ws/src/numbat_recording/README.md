# numbat_recording

Mock-first gamepad recording specialization of `numbat_arm_driver` (#57).
See [`vla/recording/README.md`](../../../vla/recording/README.md) for controls,
timing semantics, staged data schema, offline export and tests.

Run this **instead of** the standalone arm driver; never run two serial owners.
The default is mock. No base command publisher, hardware auto-enable or guard bypass.
