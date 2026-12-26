idf_component_register(SRCS "main.cpp" "dot.S" INCLUDE_DIRS "." PRIV_REQUIRES esp_driver_uart esp_timer esp_psram esp_rom esp_partition spi_flash)
if(NOT CMAKE_BUILD_EARLY_EXPANSION)
    target_add_binary_data(${COMPONENT_LIB} "$ENV{SUBSPACE_ASSETS}/front.bin" BINARY)
endif()
