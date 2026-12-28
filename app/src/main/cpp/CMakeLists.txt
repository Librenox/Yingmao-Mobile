cmake_minimum_required(VERSION 3.22.1)
project(kotikmur CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Наш форк llama.cpp с поддержкой архитектуры Mur (GLA + GQA + PLE)
add_subdirectory(llama.cpp)

add_library(llama_bridge SHARED llama_bridge.cpp)
target_link_libraries(llama_bridge PRIVATE llama log)
target_compile_options(llama_bridge PRIVATE -O3 -fexceptions -frtti)
