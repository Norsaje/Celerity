#include "server/Gateway.h"
#include <iostream>
#include <thread>

using namespace celerity::server;

Gateway::Gateway(size_t dim, size_t nlist, size_t m, size_t cacheCapacity)
    : searchEngine_(dim, nlist, m), ingestor_(dim), cache_(cacheCapacity) {}

void Gateway::run(unsigned short port) {
    std::cout << "Celerity gateway started on port " << port << std::endl;
    std::cout << "No HTTP server implemented in this stub." << std::endl;
    // In a real implementation, this would start an HTTP server and handle requests.
    // Here we just keep the process alive.
    std::this_thread::sleep_for(std::chrono::hours(24));
}