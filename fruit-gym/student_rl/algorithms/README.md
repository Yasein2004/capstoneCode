# Algorithm plug-ins

Copy `random_agent.py` to a new module and replace its sampling behavior with the
student's checkpoint loading and inference code. Every module must export
`create_agent(observation_space, action_space, seed, checkpoint=None)`. The
returned object must implement `reset()` and `act(observation, deterministic)`.

The evaluator owns rollout verification only. Training, updates, replay storage,
framework conversions, and checkpoint serialization stay in student code.

