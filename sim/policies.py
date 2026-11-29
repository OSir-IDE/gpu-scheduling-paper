POLICIES = {
  "Vecchio baseline: FIFO + batching statico (batch 16)": dict(policy="static", max_seqs=16, token_budget=10**9),
  "Baseline moderno: FCFS + continuous batching": dict(policy="fcfs", token_budget=2048, routing="count"),
  "Workload-aware: shortest-prompt-first + aging (tuned)": dict(policy="spf", token_budget=2048, routing="count"),
  "Workload-aware con predizione perfetta dell'output": dict(policy="sjf_oracle", token_budget=2048, routing="count"),
}
SHORT = ["Statico (FIFO)", "Continuous FCFS", "Workload-aware SPF", "SPF oracle"]
