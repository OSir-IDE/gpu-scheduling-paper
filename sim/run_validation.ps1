# Runs the validation campaign on 9 processes (another experiment uses the rest of the machine).
$env:POOL = '9'
python sim/run_validation.py
Remove-Item Env:POOL
