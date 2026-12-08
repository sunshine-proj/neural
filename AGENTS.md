# Instructions for AI coding agents

This repository teaches how neural networks work. Each network is implemented
from scratch, usually twice (C and Python), and is meant to be read.

**The main requirement: code must be clean and easy for a human to read.**
When readability and cleverness or speed conflict, choose readability.

## Repository layout

| Path | Content |
| --- | --- |
| `<network>/` | One network: C source, Python source, math guide (HTML) |
| `common/` | Code shared by several networks, such as time-series loading |
| `results/` | Parameters and predictions written by the programs, not committed |
| `data/` | Data files shared by all networks |

## Function comment blocks

Every function and method has a comment block with a brief description, its
purpose, and an explanation of each parameter. Describe the return value when
there is one. Update the block whenever the function changes.

C, placed directly above the function:

```c
/*
 * Brief description in one line.
 *
 * Purpose: why the function exists and where it is used.
 *
 * Parameters:
 *   values - what it is, its units or size, and any constraints
 *   count  - number of elements in values
 *
 * Returns: what the result means.
 */
```

Python, as a docstring:

```python
def function(values, count):
    """
    Brief description in one line.

    Purpose: why the function exists and where it is used.

    Args:
        values: what it is, its shape and any constraints.
        count: number of elements in values.

    Returns:
        What the result means.
    """
```

Omit the parameter section only when there are no parameters (`self` does not
count).

## Coding practices

- Use descriptive names. Short names are fine for standard mathematical
  symbols (`W`, `b`, `h_t`) and loop indices.
- Keep functions short, with one responsibility each.
- Name constants instead of repeating literal numbers.
- Do not duplicate code between networks; move shared logic to `common/`.
- Validate external input (files, command-line arguments) and fail with a
  message that says what is wrong and where.
- Comments explain why, not what the next line obviously does.
- Keep changes focused. Do not reformat or rewrite unrelated code.

### C

- C99, 4-space indent, lines up to 80 columns.
- No compiler warnings with `-Wall -Wextra`.
- `static` for everything not shared between files.
- Check every allocation and file operation; free what you allocate.

### Python

- Follow PEP 8.
- Dependencies stay minimal: NumPy, plus PyTorch only where already used.

## Consistency between languages

The C and Python versions of a network offer the same command-line options and
the same behaviour. Change both, or say clearly why only one changed.

## Verifying changes

- Compile every C file you touched, using the command in its header comment.
- Run every program you touched, both with its defaults and with `--data`.
- After changing gradient code, run `--grad-check` where it exists.
- Do not commit build outputs, model files or `__pycache__`.
