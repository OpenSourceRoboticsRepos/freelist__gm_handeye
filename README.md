# README #

This is the official repository for the paper *A Graph-based Optimization Framework for Hand-Eye Calibration With Multi-Camera Robot Setups*.

## Prerequisites

- G2O (Tag [20160426](https://github.com/RainerKuemmerle/g2o/releases/tag/20160424_git))
- OpenCV4
- yaml-cpp
- Eigen3
- Boost
- Python3

## How to build

```
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
```

## How to reproduce the results

```
cd scripts
python3 evaluation.py
```

## Contact information

- Daniele Evangelista [daniele.evangelista@unipd.it](mailto:daniele.evangelista@unipd.it)
- Emilio Olivastri [emilio.olivastri@phd.unipd.it](mailto:emilio.olivastri@phd.unipd.it)
