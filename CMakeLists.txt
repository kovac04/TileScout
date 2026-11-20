cmake_minimum_required(VERSION 3.18)
project(TileScout LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_native MODULE
    src/tilescout/costmodel/cpp/bindings.cpp
    src/tilescout/costmodel/cpp/roofline.cpp
)
target_compile_features(_native PRIVATE cxx_std_17)

install(TARGETS _native
    LIBRARY DESTINATION tilescout/costmodel
    RUNTIME DESTINATION tilescout/costmodel
)
