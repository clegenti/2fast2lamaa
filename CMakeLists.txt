cmake_minimum_required(VERSION 3.8)
project(ffastllamaa)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_subdirectory(external_lib)

# Add C++ 17 support
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -mavx -mbmi2 -mfma -mavx2")

# Set release mode
set(CMAKE_BUILD_TYPE Release)

find_package(ament_cmake REQUIRED)

find_package(Eigen3 REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(Ceres 2.2 REQUIRED)
find_package(message_filters REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(OpenCV REQUIRED)


find_package(rosidl_default_generators REQUIRED)


if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()


rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/QueryDistField.srv"
  "msg/SubmapInfo.msg"
  DEPENDENCIES std_msgs
)


add_library(lice STATIC
  src/lib/lidar_odometry.cpp
  src/lib/state.cpp
  src/lib/map_distance_field.cpp
  src/lib/submap_manager.cpp
  src/lib/imu_window_estimator.cpp
)

target_link_libraries(lice
  PUBLIC
    Eigen3::Eigen
    Ceres::ceres
)

target_include_directories(lice
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/external_lib>
    $<INSTALL_INTERFACE:include>
)

# Wheel encoder + gyroscope odometry, and its slip-aware window (kept out of lice: only the
# wheel-gyro executables use it)
add_library(wheel_gyro STATIC
  src/lib/wheel_gyro_odometry.cpp
  src/lib/wheel_gyro_slip_window.cpp
)

target_link_libraries(wheel_gyro
  PUBLIC
    Eigen3::Eigen
    Ceres::ceres
)

target_include_directories(wheel_gyro
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/external_lib>
    $<INSTALL_INTERFACE:include>
)

add_executable(lidar_scan_odometry src/lidar_odometry_node.cpp)
add_executable(gp_map src/gp_map_node.cpp)

add_executable(map_cleaner src/map_cleaning.cpp)

add_executable(lidar_2d_conversion src/2d_lidar_conversion_node.cpp)

add_executable(pose_graph src/pose_graph_node.cpp)

add_executable(wheel_gyro_odometry src/wheel_gyro_odometry_node.cpp)

# Offline run of the wheel-gyro odometry from the bags (no ROS node)
add_executable(wheel_gyro_offline src/tools/wheel_gyro_offline.cpp)

rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")

target_link_libraries(lidar_scan_odometry
  lice
  rclcpp::rclcpp
  rosbag2_cpp::rosbag2_cpp
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${visualization_msgs_TARGETS}
  ${std_msgs_TARGETS}
  message_filters::message_filters
  tf2::tf2
  tf2_ros::tf2_ros
)

target_link_libraries(gp_map
  "${cpp_typesupport_target}"
  lice
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${std_msgs_TARGETS}
  message_filters::message_filters
  tf2::tf2
  tf2_ros::tf2_ros
)

target_link_libraries(pose_graph
  "${cpp_typesupport_target}"
  lice
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${std_msgs_TARGETS}
  message_filters::message_filters
  tf2::tf2
  tf2_ros::tf2_ros
  ${OpenCV_LIBS}
)

target_link_libraries(map_cleaner
  Eigen3::Eigen
  Ceres::ceres
  lice
)

target_link_libraries(lidar_2d_conversion
  Eigen3::Eigen
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
)

target_link_libraries(wheel_gyro_odometry
  lice
  wheel_gyro
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  tf2::tf2
  tf2_ros::tf2_ros
)


target_link_libraries(wheel_gyro_offline
  wheel_gyro
  rclcpp::rclcpp
  rosbag2_cpp::rosbag2_cpp
  ${sensor_msgs_TARGETS}
)

ament_export_dependencies(rosidl_default_runtime)

include_directories(
  include
  external_lib
)

# Enable openMP
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp")

install(
    DIRECTORY include/ external_lib/
    DESTINATION include
    )

install(TARGETS
  lice wheel_gyro
  lidar_scan_odometry gp_map map_cleaner lidar_2d_conversion pose_graph wheel_gyro_odometry wheel_gyro_offline
  DESTINATION lib/${PROJECT_NAME})





install(DIRECTORY launch DESTINATION share/${PROJECT_NAME}/)
install(DIRECTORY cfg DESTINATION share/${PROJECT_NAME}/)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME}/)


ament_package()
