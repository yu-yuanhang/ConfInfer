execute_process(
    COMMAND bash "${CMAKE_CURRENT_LIST_DIR}/../../CI-TA/scripts/project_root.sh"
        "${CONFINFER_PROJECT_ROOT}" "${CMAKE_CURRENT_SOURCE_DIR}"
    RESULT_VARIABLE _root_status
    OUTPUT_VARIABLE CONFINFER_REPO_ROOT
    ERROR_VARIABLE _root_error
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _root_status EQUAL 0)
    if(CONFINFER_USE_BUILDROOT_AARCH64 OR ENABLE_TEE_BRIDGE EQUAL 1)
        message(FATAL_ERROR "${_root_error} Use -DCONFINFER_PROJECT_ROOT=/path/to/project.")
    endif()
    get_filename_component(CONFINFER_REPO_ROOT
        "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
endif()

get_filename_component(_project_identity "${CONFINFER_REPO_ROOT}" REALPATH)
if(DEFINED CONFINFER_CONFIGURED_PROJECT_ROOT AND
   NOT CONFINFER_CONFIGURED_PROJECT_ROOT STREQUAL _project_identity)
    message(FATAL_ERROR "This build directory belongs to ${CONFINFER_CONFIGURED_PROJECT_ROOT}. Use a new build directory for ${CONFINFER_REPO_ROOT}.")
endif()
# Also detect old caches created before the project identity was recorded.
if(CONFINFER_USE_BUILDROOT_AARCH64 AND
   CONFINFER_BUILDROOT_HOST_DIR MATCHES "/out-br/host/?$")
    get_filename_component(_toolchain_project
        "${CONFINFER_BUILDROOT_HOST_DIR}/../.." REALPATH)
    if(NOT _toolchain_project STREQUAL _project_identity)
        message(FATAL_ERROR "Cached Buildroot paths belong to ${_toolchain_project}. Use a new build directory for ${CONFINFER_REPO_ROOT}.")
    endif()
endif()
set(CONFINFER_CONFIGURED_PROJECT_ROOT "${_project_identity}" CACHE INTERNAL
    "Project owning this build directory")
