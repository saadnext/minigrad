# minigrad

Single-header autograd tape and small MLP in C, inspired by Andrej Karpathy's `micrograd`.

Built mostly for fun and to explore how reverse-mode autograd, dynamic tapes, activations (including max-shifted softmax), and low-level memory/buffer management work in C without hiding things behind big frameworks.

## Usage

Include `minigrad.h` and define `MNG_IMPLEMENTATION` in one C file:

```c
#define MNG_IMPLEMENTATION
#include "minigrad.h"
```

Compile with `-lm`:

```sh
gcc main.c -o main -lm
```

## Examples

Runnable examples live in `examples/`:

* `examples/xor.c` — Trains a `{2 -> 7 -> 1}` MLP on the XOR truth table using `tanh` activations and SGD.
* `examples/sqrt.c` — Approximates $\sqrt{x}$ across $x \in [0, 99]$ with a `{1 -> 16 -> 16 -> 1}` MLP using mini-batch shuffling and RMSProp-style running squared-gradient scaling.

Build and run an example from the repository root:

```sh
gcc -std=c11 -O3 examples/xor.c -o examples/xor -lm
./examples/xor

gcc -std=c11 -O3 examples/sqrt.c -o examples/sqrt -lm
./examples/sqrt
```

## Notes

* Single-header (`minigrad.h`) with a simple `Tape` + `Mlp` setup.
* Work in progress / exploratory code—APIs and internals may change as I keep tinkering and testing things out.