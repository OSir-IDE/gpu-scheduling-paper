# Runs the 24-hour autoscaling experiment on the traffic of three other models, one after the other.
# Gemma-3-12B has about 4 million requests per day, so it runs on fewer processes to stay within memory.
python sim/run_autoscale_24h.py deepseek_r1
python sim/run_autoscale_24h.py qwen3_32b
$env:POOL = '6'
python sim/run_autoscale_24h.py gemma3_12b
Remove-Item Env:POOL
Write-Output "ALL MODELS DONE"
