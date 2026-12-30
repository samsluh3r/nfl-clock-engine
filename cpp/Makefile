CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -shared -fPIC -Wall -Wextra -Wno-unused-parameter
LDFLAGS := -fopenmp -lm

TARGET := libclock_solver.so
Q2_TARGET := libq2_ep_solver.so
FRONTIER_TARGET := libfrontier_solver.so
CORE_HDR := clock_solver_core.hpp

.PHONY: all clean

all: $(TARGET) $(Q2_TARGET) $(FRONTIER_TARGET)

$(TARGET): clock_solver.cpp $(CORE_HDR)
	$(CXX) $(CXXFLAGS) -o $@ clock_solver.cpp $(LDFLAGS)

$(Q2_TARGET): q2_ep_solver.cpp
	$(CXX) $(CXXFLAGS) -o $@ q2_ep_solver.cpp $(LDFLAGS)

$(FRONTIER_TARGET): frontier_solver.cpp $(CORE_HDR) frontier_batch16f.hpp
	$(CXX) $(CXXFLAGS) -o $@ frontier_solver.cpp $(LDFLAGS)

clean:
	rm -f $(TARGET) $(Q2_TARGET) $(FRONTIER_TARGET)
