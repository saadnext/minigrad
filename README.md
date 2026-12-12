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

## Notes

* Single-header (`minigrad.h`) with a simple `Tape` + `Mlp` setup.
* Work in progress / exploratory code—APIs and internals may change as I keep tinkering and testing things out.