# Models and Training Loops: Handwritten Theory

## 1. Raw tensors already contain the learning mechanism

Part 02 used text-shaped tensors to expose extra axes. Return to two sensor measurements—engine
load and ambient temperature—and one made-up fuel-use target so ownership is the only new problem.
Give each measurement a learned influence, add the contributions, then add a baseline offset.
This straight weighted prediction is **linear regression**; a **parameter** is one adjustable
influence or offset. The compact line below writes that same recipe with arrays.

A linear regression can be written directly:

```text
prediction = X @ W + b
```

All 96 rows share two feature weights and one bias: **three parameters**.
For the noiseless rule, load 0.5 and temperature 0 give fuel 1.3;
temperature 0.4 instead gives 1.04. These pencil examples explain the
two contributions, not physical fuel units or selected noisy rows.

If `W` and `b` require gradients, autograd can train them. This proves that `nn.Module` is not a
different mathematical method.

The complaint is ownership. With loose tensors, you must remember:

- which tensors are parameters;
- which tensors move to the device;
- which tensors must be saved;
- which function defines the forward contract.

**Complaint:** a correct calculation is still easy to misplace. A parameter
forgotten in the update list cannot learn; one forgotten in the save list cannot
survive the next process. Organization is therefore observable behavior, not
just a preference for tidy classes.

## 2. A module gives state a home

Think of `nn.Module` as a labeled equipment case. It contains the adjustable parts and the route
data follows through them.

![The same engine-load and temperature guesser gets registered parameters and a reusable home.](../../images/03-parameters-need-a-home.png)

`nn.Linear` stores:

```text
weight  (target, feature)
bias    (target,)
```

The familiar written equation often uses `W(feature, target)`. PyTorch's stored weight is
transposed relative to that notation. The mathematics is unchanged.

The `forward` method should describe prediction. It should not hide the loss or optimizer because
those are experiment responsibilities, not properties of the learned function.

**Complaint:** a valid forward pass does not prove the loss contract is valid.

## 3. Prediction and target shapes must agree deliberately

For scalar regression:

```text
prediction  (example, 1)
target      (example, 1)
loss        scalar
```

A target shaped `(example,)` may broadcast against `(example, 1)` and produce a larger comparison
than intended. The code can run and still optimize the wrong quantity.

The notebook checks shape equality before training. That is a stronger habit than waiting for a
runtime error because broadcasting errors often do not raise one.

Two correct predictions `[[1],[2]]` against `[[1],[2]]` have MSE zero.
Flattening only the targets to `[1,2]` creates four misses: 0, -1, 1, 0.
Their squared mean is 0.5. Nothing about that scalar warns you that you
asked an all-against-all question rather than a paired one.

## 4. The optimizer owns update policy and update state

The visible loop is:

```text
optimizer.zero_grad()
prediction = model(X)
loss = loss_function(prediction, y)
loss.backward()
optimizer.step()
```

Each line has one responsibility:

- clear stale responsibility;
- predict with current parameters;
- compress error into a scalar;
- fill parameter gradient buffers;
- update parameters according to optimizer policy.

An optimizer may carry momentum or adaptive averages. Those values are not part of the model's
forward function, but they matter if training must resume exactly.

Parameters persist between calls. Predictions are activations for the
current rows. Gradients are feedback written beside parameters. Update
memory, when present, belongs to the optimizer. Resetting one of these
doesn't automatically reset the others.

For this parity experiment, ordinary SGD has neither momentum nor adaptive
memory. It performs the same subtraction as the raw implementation. Adam and
AdamW add their own process state in later chapters; a model's equipment case
does not silently contain that worker's memory.

## 5. Equivalence is a measurable claim

The notebook trains a raw-tensor implementation and an `nn.Module` implementation under the same
initial values, data, loss, learning rate, and update count.

It then compares:

- weights after accounting for storage transpose;
- biases;
- predictions;
- optimization histories.

The asserted tolerance turns "these are the same" into a falsifiable statement. If the comparison
fails, the likely cause is not the framework. It is a changed initial value, update count, shape,
or gradient-clearing rule.

Both models start at zero and receive exactly 180 updates. The module's
separately inspected first step counts toward that budget. Each history entry
records loss before its update, and the notebook compares the complete histories
numerically before plotting them. A final low loss alone would miss an unfair
extra step or a different path.

**Complaint:** an in-memory model cannot cross a notebook boundary.

## 6. State and configuration cross the fresh-kernel boundary

`state_dict()` contains learned tensors. It does not explain the model class or every experiment
choice.

Part 03 therefore writes:

- a weight state file;
- a configuration file containing reconstruction facts.

Part 04 reloads both from a fresh kernel. That handoff proves the artifact is usable rather than
merely present on disk.

The files still rely on the declared model class and sensor-column order.
They are not a self-describing executable program. The notebook finds its
artifact directory even when an editor launches the kernel at repository root,
so a working-directory accident does not quietly create a different handoff.

**Complaint:** choosing a learning rate needs a comparison, not a hopeful
single run. The nearby drill resets two trial models to the same zeros, gives
them the same ten updates, and changes only their rate. It leaves the saved
handoff model untouched. Those training losses demonstrate a local effect,
not a rate selected on unseen data.

## 7. The LLM bridge

Transformer classes are larger `nn.Module` trees. Their forward contracts contain more axes and
may return several named outputs. The same principles hold:

- parameters live in modules;
- loss stays tied to the task;
- optimizers own update state;
- shape contracts are checked before long training runs;
- state must be reconstructable outside the original process.

## Practical failure modes

- Hiding the loss inside `forward`.
- Allowing target broadcasting by accident.
- Forgetting to clear gradients.
- Comparing two implementations with different seeds or update counts.
- Saving weights without architecture or configuration facts.
- Calling a weight-only file resumable training state.

**Durable summary:** `nn.Module` does not replace tensor math; it makes parameter ownership,
forward behavior, movement, and persistence explicit.


Next, [Data, Checkpoints, and Hyperparameters](../../04-data-checkpoints-and-hyperparameters/04-data-checkpoints-and-hyperparameters.ipynb)
reloads the fuel model in a fresh process. The complaint is no longer how to compute a prediction:
it is how to deliver each row once and save more than weights. Matching the next update after an
interruption is a separate check, not something a saved bundle proves by itself.
