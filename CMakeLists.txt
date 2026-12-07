cmake_minimum_required(VERSION 3.18)
project(TileScout LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG QUIET)

set(NATIVE_SOURCES
    src/tilescout/costmodel/cpp/bindings.cpp
    src/tilescout/costmodel/cpp/roofline.cpp
)
if(pybind11_FOUND)
    pybind11_add_module(_native MODULE ${NATIVE_SOURCES})
elseif(TILESCOUT_PYBIND11_INCLUDE)
    Python_add_library(_native MODULE WITH_SOABI ${NATIVE_SOURCES})
    target_include_directories(_native PRIVATE "${TILESCOUT_PYBIND11_INCLUDE}")
else()
    message(FATAL_ERROR "Install pybind11 or pass -DTILESCOUT_PYBIND11_INCLUDE=...")
endif()
target_compile_features(_native PRIVATE cxx_std_17)

install(TARGETS _native
    LIBRARY DESTINATION tilescout/costmodel
    RUNTIME DESTINATION tilescout/costmodel
)
