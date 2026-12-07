# thermofluids-research-template

Template repository for MSc and PhD research projects in scientific modelling and thermo-fluids simulation using Python.

## Directory Structure

This template provides a standardized organization for research projects:

```
.
├── data/         Input datasets (raw and processed)
├── docs/         Technical documentation and manuscripts
├── examples/     Minimal executable usage examples
├── main/         Entry-point scripts for complete workflows
├── references/   Bibliographic material (BibTeX, PDFs)
├── results/      Simulation outputs and figures
├── src/          Source code (models, solvers, utilities)
└── tests/        Automated tests
```

These top-level directories are mandatory and must not be renamed. 
The purpose of eachtop-level directory must not be altered.    
Subdirectories may be added where appropriate (in particular un
### Directory Purposes

- **data/** - Store all input data, both raw and processed versions
- **docs/** - Keep technical documentation, papers, and design documents
- **examples/** - Provide simple, runnable examples demonstrating usage
- **main/** - Contains main entry-point scripts that execute complete workflows
- **references/** - Store bibliographic references and related literature
- **results/** - Output directory for simulation results and generated figures
    **results/validation/** - Results comparing numerical simulations with experimental data, used for model validation
- **src/** - Core source code including models, solvers, and utilities
- **tests/** - Automated tests for validating code functionality

Each directory contains its own README.md with more detailed information about its purpose and organization.

## Getting Started

1. Clone this template repository
2. Review the directory structure and adapt to your specific project needs
3. Begin adding your research code, data, and documentation in the appropriate directories
4. Maintain clear documentation and version control throughout your research project
