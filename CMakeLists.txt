cmake_minimum_required(VERSION 3.20)
project(agentopt VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -Wpedantic)

add_library(agentopt STATIC
    src/agentopt/runner.cpp
    src/agentopt/task_registry.cpp
    src/agentopt/dpc4_plugin.cpp
)
target_include_directories(agentopt PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(agentopt PUBLIC Threads::Threads)

add_executable(agentopt_cli src/cli/main.cpp)
target_link_libraries(agentopt_cli PRIVATE agentopt)

enable_testing()
add_executable(agentopt_tests tests/test_framework.cpp)
target_link_libraries(agentopt_tests PRIVATE agentopt)
add_test(NAME agentopt_tests COMMAND agentopt_tests)
