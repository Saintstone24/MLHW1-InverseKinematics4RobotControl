# Robot Control - Controlling a robot through machine learning models 

## Introduction 

The following repository contains the research work and the scripts produced for the first homework of the Machine Learning course (academic year 2025/26) held by professor Luca Iocchi at Sapienza University of Rome, mainly for the course of Artificial Intelligence and Robotics (AIRO or, officially, MARR). The detailed contents of the work can be read from the report itself

## Repository structure 

``` 
.
├── README.md
├── report.pdf
├── report/
│   ├── images
│   └── src
├── src/
│   ├── datasets
│   ├── forward-kinematics
│   ├── knn
│   ├── mixture-of-experts
│   ├── neural-networks
│   ├── random-forests
│   ├── svr
│   └── utils
└── diagrams/
    ├── forward-kinematics
    ├── knn
    ├── mixture-of-experts
    ├── neural-networks
    ├── random-forests
    └── svr
```

Aside from the `report` subdirectory, the structure of the other two main subdirectories is symmetric:
- The `src` directory contains a subfolder for every method tested, plus the datasets and the shared utilities (data loading, plotting, profiler) in `utils`
- For each model used, the `diagrams` folder contains a folder with the generated diagrams for the model
