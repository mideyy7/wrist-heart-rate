cmake_minimum_required(VERSION 3.22)
project(whr_dsp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(whr INTERFACE)
target_include_directories(whr INTERFACE include)
target_compile_options(whr INTERFACE -Wall -Wextra)

if(NOT ANDROID)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_dsp python/bind.cpp)
  target_link_libraries(_dsp PRIVATE whr)
  set_target_properties(_dsp PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                        ${CMAKE_CURRENT_SOURCE_DIR}/../model/whr)
endif()
