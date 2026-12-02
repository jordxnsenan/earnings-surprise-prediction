# Running the Project in Google Colab

I tested this procedure using the 2026.07 CPU runtime with Python 3.12.13. The project currently requires Python 3.11 or 3.12.

## Environment Setup

Create a new Colab notebook. Under Runtime > Change runtime type, select a CPU runtime using Python 3.12 (for me, this was Runtime Version 2026.07).

Verify the Python version:

```python
import sys
import platform

print(sys.version)
print(platform.platform())

assert sys.version_info[:2] == (3, 12)
```

Clone the repository:

```python
!git clone https://github.com/jordxnsenan/earnings-surprise-prediction.git

%cd /content/earnings-surprise-prediction
```

If using the submission ZIP upload it to Colab and extract its contents into `/content/earnings-surprise-prediction` instead of cloning the repository.

## Dependency Installation

I used a separate virtual environment to avoid dependency conflicts with Colab's existing packages. Colab's `ensurepip` command failed during my initial verification so I created the virtual environment without pip and installed pip separately.

```python
!python -m venv --without-pip /content/project-venv
!python -m pip --python /content/project-venv install pip
```

Install the project using the reference dependency constraints:

```python
! /content/project-venv/bin/python -m pip install -c constraints.txt -e ".[dev]"
! /content/project-venv/bin/python -m pip check
! /content/project-venv/bin/python -m pytest -q
```

The test suite should report 243 passing tests.

## Notebook Kernel Configuration

During verification I encountered a kernel initialization error when launching Jupyter from the isolated environment. I resolved this by using a standard IPython kernel launcher that skips Colab's inherited IPython configuration files.

Register the kernel:

```python
! /content/project-venv/bin/python -m ipykernel install \
    --user \
    --name earnings-surprise-colab \
    --display-name "Earnings Surprise (Colab)"
```

Configure the isolated launcher:

```python
import json
import subprocess

from pathlib import Path

PROJECT_PYTHON = "/content/project-venv/bin/python"
KERNEL_NAME = "earnings-surprise-colab"

verification_dir = Path("/content/colab-verification")
verification_dir.mkdir(parents=True, exist_ok=True)

launcher_path = verification_dir / "launch_kernel.py"

launcher_path.write_text(
    """
from ipykernel.kernelapp import IPKernelApp

app = IPKernelApp.instance()
app.load_config_file = lambda *args, **kwargs: None

app.initialize()
app.start()
""".strip(),
    encoding="utf-8",
)

result = subprocess.run(
    [
        PROJECT_PYTHON,
        "-c",
        (
            "from jupyter_client.kernelspec import KernelSpecManager; "
            f"print(KernelSpecManager().get_kernel_spec('{KERNEL_NAME}').resource_dir)"
        ),
    ],
    capture_output=True,
    text=True,
    check=True,
)

kernel_path = Path(result.stdout.strip()) / "kernel.json"

kernel_config = json.loads(
    kernel_path.read_text(encoding="utf-8")
)

kernel_config["argv"] = [
    PROJECT_PYTHON,
    str(launcher_path),
    "-f",
    "{connection_file}",
]

ipython_dir = verification_dir / "ipython_clean"
ipython_dir.mkdir(exist_ok=True)

kernel_config["env"] = {
    "IPYTHONDIR": str(ipython_dir),
    "PYTHONNOUSERSITE": "1",
}

kernel_path.write_text(
    json.dumps(kernel_config, indent=2),
    encoding="utf-8",
)

print("Isolated kernel configured.")
```

This configuration only affects the registered kernel in the temporary Colab environment.

## Execute the Final Submission Notebooks

The notebooks default to reference mode which displays the results associated with the final report.

```python
PROJECT_ROOT = Path("/content/earnings-surprise-prediction")

output_dir = verification_dir / "reference"
output_dir.mkdir(parents=True, exist_ok=True)

notebooks = sorted(
    (PROJECT_ROOT / "notebooks_consolidated").glob("*.ipynb")
)

assert len(notebooks) == 3

for notebook in notebooks:
    print(f"\nExecuting {notebook.name}", flush=True)

    result = subprocess.run(
        [
            PROJECT_PYTHON,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            f"--ExecutePreprocessor.kernel_name={KERNEL_NAME}",
            "--ExecutePreprocessor.timeout=600",
            f"--output-dir={output_dir}",
            str(notebook),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )

    print(result.stdout)
    print(result.stderr)

    result.check_returncode()

    print(f"PASS: {notebook.name}")
```

The executed copies are saved under `/content/colab-verification/reference/`. This preserves the submitted notebooks and their original outputs.

## Regenerating the Experiments

The full workflow can be reproduced by executing temporary notebook copies with `REPRODUCE = True` in numerical order.

For the longer experiments I recommend executing the modules individually using the command sequences in the main README as this makes it easier to monitor progress and resume from an unfinished experiment.

Create a separate reproduction directory and define the following helper:

```python
RUN_DIR = PROJECT_ROOT / "results/runs/final_submission"
RUN_DIR.mkdir(parents=True, exist_ok=True)

def run_experiment(module: str, *arguments: str) -> None:
    """executes an experiment with visible progress"""

    print(f"\nRunning {module}", flush=True)

    with subprocess.Popen(
        [
            PROJECT_PYTHON,
            "-u",
            "-m",
            module,
            *arguments,
        ],
        cwd=RUN_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as process:

        for line in process.stdout:
            print(line, end="", flush=True)

        if process.wait() != 0:
            raise RuntimeError(
                f"Experiment failed: {module}"
            )

    print(f"PASS: {module}")
```

For example, begin with the dataset preparation stage:

```python
run_experiment("earnings_surprise.data.download")
run_experiment("earnings_surprise.data.inspect")
run_experiment("earnings_surprise.data.audit_snapshots")
run_experiment("earnings_surprise.data.events")
run_experiment("earnings_surprise.data.samples")
run_experiment("earnings_surprise.features")
run_experiment("earnings_surprise.evaluation.splits")
```

Continue with the clustering, outlier detection, classification, benchmarking, hyperparameter tuning and feature ablation modules in the order documented in the main README.

Modules accepting command-line arguments can be called as follows:

```python
run_experiment(
    "earnings_surprise.evaluation.benchmarking.benchmark_other_classifiers",
    "--model",
    "random_forest",
)
```

All generated artifacts are written under `results/runs/final_submission/`.

The Random Forest benchmarks and hyperparameter searches are among the more computationally expensive stages. Computational measurements vary across hardware, and small numerical differences in classification results may occur across platforms.

The original reference results should remain unchanged.