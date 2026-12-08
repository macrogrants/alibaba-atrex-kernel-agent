{task}

Read the frozen contract in ../contract. Edit only the candidate workspace. Run GPU work on the task backend. Do not access gateway credentials.

Run these commands from the candidate workspace. They use the current task. If `aka` is unavailable, use `{python} -m aka` in its place.

- `aka results` shows baseline and candidate measurements, published candidates and the current frontier.
- `aka events [--after SEQ]` reads task events and parent feedback after a sequence number.
- `aka case --list` lists predefined cases when the contract provides `case.json`. Run one with `aka case --case-id ID --source SOURCE --mode MODE`. Use an exact ID, `baseline` or `candidate`, and `measure` (latency), `profile` (Nsight Compute) or `sass` (disassembly).
- `aka execution [--input REMOTE=LOCAL] [--output PATH] [--env KEY=VALUE] -- COMMAND ARG...` runs a custom experiment on a fresh workspace snapshot. Group dependent commands in one call.
  For `torch.cuda` timing (including ROCm), use `from aka.bench import measure` and `measure(fn, args).median_us` in your script. Match the contract's `warmup`, `repeat` and `calls_per_graph`. Resolve the current stream inside `fn` on each launch, check replay correctness and preserve `PYTHONPATH` in shell wrappers.
  Retrieve a case or custom experiment by its `execution_id` with `aka execution --execution-id ID`. Download an output with `aka execution --artifact SHA256 --save PATH`.
- `aka measure` runs full acceptance on the committed candidate. Recover an existing evaluation with `aka measure --evaluation-id ID`.
- `aka submit-candidate --evaluation-id ID` publishes the candidate using the `id` from a passing full `aka measure` evaluation.

Keep research notes in scratch/. After publishing, continue optimizing in the same workspace. The parent decides which candidate to adopt.
