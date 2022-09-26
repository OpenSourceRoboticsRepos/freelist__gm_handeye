cmake_minimum_required(VERSION 2.8.3)
project(gm_handeye)

add_compile_options(-std=c++14)
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_CURRENT_LIST_DIR}/cmake")

#####################################
# USE THIS IF G2O INSTALLED LOCALLY #
#####################################
#set(G2O_ROOT "PATH_TO_G20_ROOT")

find_package(G2O REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
#find_package(Ceres REQUIRED)
find_package(Boost REQUIRED filesystem program_options)
find_package(yaml-cpp REQUIRED)

message(STATUS "INCLUDE_DIR : " ${G2O_INCLUDE_DIR})

include_directories(
	include
  ${G2O_INCLUDE_DIR}
  ${EIGEN3_INCLUDE_DIRS}
	${Boost_INCLUDE_DIRS}
	${OpenCV_INCLUDE_DIRS}
#  ${CERES_INCLUDE_DIRS}
	${YAML_CPP_INCLUDE_DIR}
)

link_directories(${G2O_LIBRARY_DIRS})

###########
## Build ##
###########

add_library(st_handeye_graph
  src/st_handeye_graph.cpp
)
target_link_libraries(st_handeye_graph
  ${Boost_LIBRARIES}
  ${OpenCV_LIBRARIES}
#  ${CERES_LIBRARIES}
  ${G2O_TYPES_DATA}
  ${G2O_CORE_LIBRARY}
  ${G2O_STUFF_LIBRARY}
  ${G2O_SOLVER_PCG}
  ${G2O_SOLVER_CSPARSE}
  ${G2O_SOLVER_CHOLMOD}
  ${G2O_TYPES_SLAM3D}
  ${G2O_TYPES_SLAM3D_ADDONS}
)

add_executable(detection_writer
src/detector_points.cpp
src/utils.cpp
)
target_link_libraries(detection_writer
st_handeye_graph
${YAML_CPP_LIBRARIES}
)
add_dependencies(detection_writer
st_handeye_graph
)

add_executable(multiview_optimized
src/test_multiview_optimized.cpp
src/utils.cpp
)
target_link_libraries(multiview_optimized
st_handeye_graph
${YAML_CPP_LIBRARIES}
)
add_dependencies(multiview_optimized
st_handeye_graph
)
