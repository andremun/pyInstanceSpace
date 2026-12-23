# Build and Explore

Run the pipeline, inspect stages and apply a fitted model

Use the metadata and options from [Getting Started](getting-started.html). A build fits preprocessing, projection, classifiers, and footprints. Exploration applies those fitted results to new instances.

## Build a Complete Model

```python
space = InstanceSpace(metadata, options)
model = space.build()
```

The built-in order is PREPROCESSING → PRELIM → SIFTED → PILOT, followed by PYTHIA and CLOISTER, then TRACE. The stage runner enforces dependencies and invalidates downstream artifacts when a prerequisite is rerun.

## Inspect a Projection

Use a fresh instance to stop at PILOT:

```python
from instancespace.stages.pilot import PilotStage

staged = InstanceSpace(metadata, options)
outputs = staged.run_until_stage(PilotStage)
print(outputs["z"])
```

`run_stage(StageClass, **arguments)` runs a stage whose prerequisites are available. `run_until_stage` runs prerequisites as well. Input overrides are named stage inputs, not arbitrary JSON option keys. `run_stage` returns a typed stage record, while `run_until_stage` returns a dictionary. A partial pipeline has stage outputs. A complete model is available only when its required stages have finished.

## Observe Stages

```python
observed = InstanceSpace(metadata, options)
for step in observed.run_iter():
    print(step)
model = observed.model
```

Consume the iterator completely to finalize the model. An interrupted run does not expose a completed model. Progress reporters provide another way to integrate stage notifications with an application. See the [InstanceSpace API](api/instancespace/instance_space.html#InstanceSpace).

## Read the Log

Each log message starts with the stage in brackets, as in the MATLAB toolkit: `[PRELIM]`, `[SIFTED]`, `[PILOT]`, `[CLOISTER]`, `[PYTHIA]` and `[TRACE]`. `[BUILD]` and `[EXPLORE]` mark the overall run, `[FILTER]` the instance filter and `[OUTPUT]` the file exports. Messages use MATLAB's wording where both toolkits report the same event.

The package logs through [Loguru](https://loguru.readthedocs.io/), whose default output adds a timestamp, a level and a source location. To print only the messages, as MATLAB does, configure Loguru in your application:

```python
import sys

from loguru import logger

logger.remove()
logger.add(sys.stdout, format="{message}", level="INFO")
```

Use `level="DEBUG"` with `general.verbose=True` for the detailed progress messages. The package does not change the Loguru configuration of your application.

## Explore New Data

```python
result = space.explore(new_metadata, dataset_id="validation")
print(result.z)
print(result.selection0)
```

The returned `ExploreResult` contains projected coordinates, predictions, selections, optional observed-outcome metrics and footprint membership. `selection0` is the abstaining selection and `selection1` includes the saved training fallback. Python's selector indices are zero-based. The value `-1` indicates no selected algorithm.

`explore_stage_iter(new_metadata)` exposes intermediate prediction stages. New outcome labels are used for evaluation only, not to choose recommendations.

## Save and Resume

```python
space.save("analysis.checkpoint")
restored = InstanceSpace.load("analysis.checkpoint")
result = restored.explore(new_metadata)
```

An InstanceSpace checkpoint preserves runner state for resuming and exploration. A standalone `Model.save` stores fitted results. These persistence interfaces serve different purposes. Only load files from a trusted producer. Optional HMAC authentication is supported by the save/load APIs.

## Repeat an Analysis

Keep the metadata, complete options, package version, and dependency versions with the results. Use explicit seeds for comparisons. A fixed seed does not guarantee identical numerical results across environments or MATLAB and Python.

Keep training and evaluation data separate. Do not choose thresholds or search budgets solely to improve scores on the evaluation set. For implementation comparisons, match performance rules, retained columns, projection, footprint settings, parameter units, and evaluation protocol.

Call `close()` on each `InstanceSpace` after its final operation to release its executor.

## See Also

[InstanceSpace](instance-space.html) · [Model](model.html) · [Outputs](outputs.html)
