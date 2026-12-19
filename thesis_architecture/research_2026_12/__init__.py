"""Research library and runners of the autonomous research program (2026-12-19 onward).

Shared modules (W3-0, see Kontext/2026-12-19_autonome_forschung/02_research_plan.md, protocol P3-P11):

- ``ro_db``           read-only access to archived SQLite databases (P11)
- ``fingerprint``     run manifests and resume refusal on configuration changes (P11)
- ``rng_streams``     separate seeded streams for start, noise, planner and solver (P3, P4)
- ``horizons``        cumulative-distance horizons and realized length per round (P6)
- ``belief_metrics``  belief normalization, KL/Hellinger, uncertainty proxy, joint information gain (P7)
- ``recovery``        sustained-recovery survival endpoint with right-censoring (RQ1 primary endpoint)
- ``stats``           shape-clustered bootstrap, per-shape Wilcoxon, Holm, Wilson (plan section 5)
"""
