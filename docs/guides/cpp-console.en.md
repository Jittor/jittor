# Run Jittor inside C++

[Contents](index.en.md) · [中文](cpp-console.md)

If your application is C++ and the model is Python, create a `jittor::Console` to host a Python interpreter in the same process. This program sends a 2 × 3 C++ array to Jittor, squares its elements and reads the result back into C++. For Python applications calling C++ operators see [Torch extensions](../compatibility/cpp-extensions.en.md).

## Build and run

Use Linux, g++, Python development headers and a shared Python library. Run this block in the environment containing Jittor. It creates `square.cc` and `square` in the current directory.

```bash
cat > square.cc <<'CPP'
#include <bindings/pyjt/pyjt_console.h>
#include <iostream>

int main() {
    jittor::Console console;
    jittor::array<int, 2> x({2, 3}, {1, 2, 3, 4, 5, 6});
    console.set_array("x", x);
    console.run("y = x ** 2");
    auto y = console.get_array<int, 2>("y");
    std::cout << y(1, 2) << std::endl;
    return y(1, 2) == 36 ? 0 : 1;
}
CPP
g++ square.cc $(python -m jittor_utils.config --include-flags --libs-flags --cxx-flags) -o square
./square
```

Expect `36`. The name passed to `set_array` becomes a Python variable. The element type and rank in `get_array<int, 2>` must match the result. Use `set` and `get` for scalars, strings and standard containers. Reuse the console and load the model outside the inference loop.

For a missing `Python.h`, check the Python development package. For `Python dynamic library not found`, check that the interpreter provides a shared library. The current interpreter supplies the compiler flags, so rebuild when switching environments.
