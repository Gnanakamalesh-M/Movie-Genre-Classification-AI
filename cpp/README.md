# C++ inference
Requires C++17, CMake and nlohmann/json (for example: `vcpkg install nlohmann-json`).

```bash
cmake -S . -B build
cmake --build build --config Release
./build/movie_genre ../models/model.json "A detective investigates a mysterious murder."
```
