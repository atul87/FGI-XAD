# Run from the project root. Python 3.11 is intentional: it is the supported
# research runtime for this repository, not the system-default interpreter.
if (Get-Command uv -ErrorAction SilentlyContinue) {
    # --seed supplies pip too; standard uv environments intentionally omit it.
    & uv venv --python 3.11 --seed --allow-existing .venv
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.11 -m venv .venv
} else {
    throw "Python 3.11 (or uv with Python 3.11) was not found. Install it, then rerun this script."
}
if ($LASTEXITCODE -ne 0) { throw "Unable to create the Python 3.11 virtual environment." }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pytest -q
