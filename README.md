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

## Cite Us

if you find this implementation and/or research helpful, please consider to cite:
```
@INPROCEEDINGS{eoamp_ICRA2023,
  author={Evangelista, Daniele and Olivastri, Emilio and Allegro, Davide and Menegatti, Emanuele and Pretto, Alberto},
  booktitle={2023 International Conference on Robotics and Automation (ICRA)},
  title={A Graph-based Optimization Framework for Hand-Eye Calibration for Multi-Camera Setups},
  year={2023}
}
```

## License
Distributed under the BSD 2 License. See '''LICENSE''' for more information.
