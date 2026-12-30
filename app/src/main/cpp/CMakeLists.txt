cmake_minimum_required(VERSION 3.22.1)
project(kotikmur CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Наш движок Yingmao («Теневой кот») — формат .mur (MurPack), NEON-ядра на arm64
add_library(mur_bridge SHARED mur_bridge.cpp)
target_include_directories(mur_bridge PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/yingmao)
target_link_libraries(mur_bridge PRIVATE log)
target_compile_options(mur_bridge PRIVATE -O3 -fexceptions -frtti -fvisibility=hidden)
