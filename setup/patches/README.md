# Register of changes to the baseline repositories

**Principle**: a publication-grade comparison must not use a modified implementation of a
method. Only two classes of change are permitted here, and each must be registered
individually and stated in the paper's reproduction notes:

1. **Path patches** -- a hard-coded path from the author's own machine, without which the
   code cannot run, and which affects no numerical behaviour.
2. **Environment adaptations** -- loading flags on framework binaries and the like (see
   the exec-stack section of `setup/envs.md`).

Anything touching the model, the loss, the hyperparameters or the data-construction logic
is **outside** what is acceptable; such a situation calls for changing the environment or
the way the code is invoked, not the code.

## Register

### ROLL-datapath.patch

Line 19 of `baselines/ROLL/data_loader.py` hard-codes the author's local path:

```python
mat = sio.loadmat('/home/sunyuan/MVC/datasets/' + dataset + '.mat')
```

It is changed to read the environment variable `ROLL_DATA_DIR`, falling back to the
repository's own `./datasets`. Only where the data file is looked for changes; nothing
about how it is processed once read.

To apply: `cd baselines/ROLL && patch -p1 < ../../setup/patches/ROLL-datapath.patch`
(`setup/clone_all.sh` and `prepare_roll_data.py` both apply it, idempotently)

### CANDY data-path override (adapter layer; no repository file changed)

`data_path` in `baselines/CANDY/config/Scene15.yaml` hard-codes the author's local path
`/mount/ruiming/multiview`. This is the second such path after ROLL's
`/home/sunyuan/MVC/datasets`, the difference being that the earlier one is in **code**
(and needs a patch) while this one is in **configuration** -- and since the adapter
assembles args itself anyway, overriding `args.data_path` is enough and no repository
file is touched.

The override points at the repository's `data/multiview` symlink (created by
`setup/link_repo_data.sh`, pointing at the shared canonical data). Only where the data
file is looked for changes; nothing about how it is processed once read.

**Hard-coded author paths are a common obstacle to reproduction and are worth naming in
the paper's reproduction notes.**

### ROLL's missing runtime variable `i` (adapter layer; no repository file changed)

`main()` in `test_roll.py` contains `NetSeed = NetSeed_list[i]`, but `i` is defined only
inside the `for i in range(5)` loop under `if __name__ == '__main__':`. Calling `main()`
directly raises `NameError: name 'i' is not defined`.

The adapter injects `test_roll.i = 0` (that is, NetSeed=1111) before the call. This
**supplies a missing runtime variable** and changes no logic and no hyperparameter. Using
0 gives every cell the same network initialisation seed, so differences between cells come
entirely from the degradation.

This is the third class of pitfall in calling a script as a module; the first two are
module-level argparse (SURE/CAMERA/ROLL) and the ordering dependency between chdir and
sys.path. All three are documented in the relevant adapter's module docstring.

### CAMERA's missing numpy import (invocation layer; no repository file changed)

`net.py` at CAMERA commit `4b0293b` calls `np.sqrt` in `VecToPic.__call__` but imports
only torch. `configure.py` selects the convolutional network `NetCov` (`cov=True`) for
NoisyMNIST, and `NetCov` uses `VecToPic`. The repository's own NoisyMNIST command therefore
stops before training with `NameError: name 'np' is not defined`. Found on 2026-11-21 when
NoisyMNIST was added.

The name is supplied without editing the file:

- The adapter (`harness/family_camera.py`) binds `net.np = numpy` after importing the
  repository's modules.
- The reproduction check runs `run_clustering.py` through
  `analysis/wrappers/camera_numpy.py`, which binds the same name and then runs the script
  unchanged.

`np` has no other use in `net.py`. On datasets that do not use `NetCov` (Scene15,
LandUse21, Reuters, CUB) the binding is never read.
