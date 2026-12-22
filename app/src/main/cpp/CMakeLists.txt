cmake_minimum_required(VERSION 3.22)
project(wristheart CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../../dsp ${CMAKE_BINARY_DIR}/dsp)
add_library(wristheart SHARED jni.cpp)
target_link_libraries(wristheart PRIVATE whr)
target_link_options(wristheart PRIVATE -Wl,-z,max-page-size=16384)
