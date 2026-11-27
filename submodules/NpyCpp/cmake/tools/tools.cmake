include_guard(GLOBAL)

# ==============================================================================
# Developer Tooling Dispatcher
# ==============================================================================
include(launchers.cmake)
include(clang_tidy.cmake)
include(iwyu.cmake)
include(graphviz.cmake)

if (LANGUAGES_USE_CUDA)
    include(cuda.cmake)
endif()
