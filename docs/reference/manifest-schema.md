# Manifest Schema Reference

The on-disk manifest is `manifest.json`. YAML is shown here for readability.

## Top Level

```yaml
format: policy_package
version: "1.1"
policy: {}
model: {}
hardware: {}
```

Fields:

| Field                 | Type           | Description                               |
| --------------------- | -------------- | ----------------------------------------- |
| `format`              | string         | Manifest format, usually `policy_package` |
| `version`             | string         | Manifest schema version                   |
| `policy`              | object         | Policy identity and source metadata       |
| `model`               | object         | Artifacts and inference pipeline          |
| `hardware`            | object         | Expected robot and camera metadata        |

## Policy

```yaml
policy:
  name: pi05
  source:
    repo_id: physical-ai/example
    class_path: physicalai.policies.pi05.Pi05
```

## Model

```yaml
model:
  n_obs_steps: 1
  artifacts:
    openvino: model.xml
  runner:
    type: action_chunking
    chunk_size: 50
  observation_history:
    n_obs_steps: 3
    stride: 2
  preprocessors:
    - type: normalize
      artifact: stats.safetensors
  postprocessors:
    - type: denormalize
      artifact: stats.safetensors
  callbacks:
    - type: rldx1_vtc
      video_length: 4
      video_stride: 2
```

Fields:

| Field            | Type                  | Description                                                           |
| ---------------- | --------------------- | --------------------------------------------------------------------- |
| `n_obs_steps`    | integer               | Expected observation count (metadata only; does not activate history) |
| `artifacts`      | mapping               | Logical artifact name to file path                                    |
| `runner`         | `ComponentSpec`       | Inference runner                                                      |
| `observation_history` | object or null    | Optional image/state collection settings                              |
| `preprocessors`  | list[`ComponentSpec`] | Preprocessing pipeline                                                |
| `postprocessors` | list[`ComponentSpec`] | Postprocessing pipeline                                               |
| `callbacks`      | list[`ComponentSpec`] | Inference lifecycle callbacks                                         |

## Observation History

```yaml
version: "1.1"
model:
  observation_history:
    n_obs_steps: 3
    stride: 2
  preprocessors:
    - type: stack_observation_history
```

For manifest version 1.1+, `InferenceModel.observation_history` exposes these settings and `PolicySource` uses them automatically. Declare the history formatter before policy preprocessing; callbacks must accept frame tuples, and remote inference does not support them.

## Hardware

```yaml
hardware:
  robots:
    - name: main
      type: SO101
      state:
        shape: [6]
        dtype: float32
        order: [shoulder, elbow, wrist, gripper, lift, rotate]
      action:
        shape: [6]
        dtype: float32
  cameras:
    - name: wrist
      shape: [3, 224, 224]
      dtype: uint8
```

Robot and camera specs are metadata only. The runtime config still selects the concrete hardware classes.
