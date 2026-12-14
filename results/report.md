# Run 20261208-124240-sample500

Model `google/gemma-4-26b-a4b-it`, 3,000 tasks, conditions `none`, `bm25-512`, `bm25-1024`, `bm25-2048`, `bm25-4096`, `unranked-512`, `unranked-1024`, `unranked-2048`, `unranked-4096`, `draco-512`, `draco-1024`, `draco-2048`, `draco-4096`. A condition is a method at a retrieval budget in tokens. Per task: [scores.csv](scores.csv); answers: [examples.md](examples.md).

## Scores

| Condition | Dataset | Tasks | Failed | Exact match | Edit similarity | Identifier match | Identifier F1 |
|---|---|---|---|---|---|---|---|
| none | repoeval-line | 500 | 0 | 0.260 | 0.484 | 0.334 | 0.402 |
| none | repoeval-api | 500 | 1 | 0.280 | 0.556 | 0.308 | 0.563 |
| none | lca-inproject | 500 | 2 | 0.194 | 0.448 | 0.232 | 0.435 |
| none | lca-inproject-large | 500 | 1 | 0.202 | 0.455 | 0.256 | 0.454 |
| none | lca-inproject-huge | 500 | 2 | 0.192 | 0.476 | 0.254 | 0.480 |
| none | recceval | 500 | 0 | 0.078 | 0.422 | 0.132 | 0.291 |
| bm25-512 | repoeval-line | 500 | 0 | 0.378 | 0.582 | 0.452 | 0.500 |
| bm25-512 | repoeval-api | 500 | 0 | 0.330 | 0.612 | 0.384 | 0.631 |
| bm25-512 | lca-inproject | 500 | 2 | 0.398 | 0.587 | 0.430 | 0.572 |
| bm25-512 | lca-inproject-large | 500 | 3 | 0.332 | 0.559 | 0.380 | 0.542 |
| bm25-512 | lca-inproject-huge | 500 | 4 | 0.344 | 0.573 | 0.402 | 0.568 |
| bm25-512 | recceval | 500 | 0 | 0.230 | 0.543 | 0.302 | 0.453 |
| bm25-1024 | repoeval-line | 500 | 0 | 0.388 | 0.591 | 0.464 | 0.506 |
| bm25-1024 | repoeval-api | 500 | 2 | 0.370 | 0.621 | 0.416 | 0.639 |
| bm25-1024 | lca-inproject | 500 | 1 | 0.436 | 0.605 | 0.468 | 0.594 |
| bm25-1024 | lca-inproject-large | 500 | 2 | 0.360 | 0.573 | 0.408 | 0.565 |
| bm25-1024 | lca-inproject-huge | 500 | 2 | 0.354 | 0.589 | 0.414 | 0.589 |
| bm25-1024 | recceval | 500 | 0 | 0.276 | 0.573 | 0.354 | 0.495 |
| bm25-2048 | repoeval-line | 500 | 0 | 0.402 | 0.604 | 0.478 | 0.524 |
| bm25-2048 | repoeval-api | 500 | 0 | 0.368 | 0.618 | 0.414 | 0.641 |
| bm25-2048 | lca-inproject | 500 | 2 | 0.462 | 0.631 | 0.490 | 0.620 |
| bm25-2048 | lca-inproject-large | 500 | 1 | 0.388 | 0.595 | 0.442 | 0.597 |
| bm25-2048 | lca-inproject-huge | 500 | 3 | 0.370 | 0.599 | 0.438 | 0.602 |
| bm25-2048 | recceval | 500 | 0 | 0.362 | 0.624 | 0.440 | 0.567 |
| bm25-4096 | repoeval-line | 500 | 0 | 0.406 | 0.599 | 0.484 | 0.523 |
| bm25-4096 | repoeval-api | 500 | 0 | 0.362 | 0.622 | 0.418 | 0.645 |
| bm25-4096 | lca-inproject | 500 | 1 | 0.466 | 0.631 | 0.492 | 0.623 |
| bm25-4096 | lca-inproject-large | 500 | 1 | 0.400 | 0.606 | 0.456 | 0.609 |
| bm25-4096 | lca-inproject-huge | 500 | 2 | 0.370 | 0.596 | 0.428 | 0.594 |
| bm25-4096 | recceval | 500 | 0 | 0.388 | 0.651 | 0.468 | 0.600 |
| unranked-512 | repoeval-line | 500 | 0 | 0.250 | 0.470 | 0.322 | 0.390 |
| unranked-512 | repoeval-api | 500 | 2 | 0.256 | 0.537 | 0.290 | 0.532 |
| unranked-512 | lca-inproject | 500 | 3 | 0.214 | 0.458 | 0.254 | 0.440 |
| unranked-512 | lca-inproject-large | 500 | 2 | 0.192 | 0.446 | 0.246 | 0.446 |
| unranked-512 | lca-inproject-huge | 500 | 2 | 0.192 | 0.464 | 0.252 | 0.466 |
| unranked-512 | recceval | 500 | 0 | 0.106 | 0.439 | 0.162 | 0.317 |
| unranked-1024 | repoeval-line | 500 | 0 | 0.252 | 0.474 | 0.322 | 0.402 |
| unranked-1024 | repoeval-api | 500 | 0 | 0.250 | 0.520 | 0.288 | 0.531 |
| unranked-1024 | lca-inproject | 500 | 2 | 0.206 | 0.448 | 0.238 | 0.426 |
| unranked-1024 | lca-inproject-large | 500 | 1 | 0.178 | 0.434 | 0.238 | 0.436 |
| unranked-1024 | lca-inproject-huge | 500 | 2 | 0.180 | 0.453 | 0.248 | 0.455 |
| unranked-1024 | recceval | 500 | 0 | 0.118 | 0.448 | 0.178 | 0.336 |
| unranked-2048 | repoeval-line | 500 | 0 | 0.250 | 0.468 | 0.326 | 0.398 |
| unranked-2048 | repoeval-api | 500 | 0 | 0.244 | 0.519 | 0.282 | 0.537 |
| unranked-2048 | lca-inproject | 500 | 1 | 0.216 | 0.458 | 0.256 | 0.444 |
| unranked-2048 | lca-inproject-large | 500 | 3 | 0.180 | 0.431 | 0.228 | 0.436 |
| unranked-2048 | lca-inproject-huge | 500 | 2 | 0.192 | 0.465 | 0.262 | 0.469 |
| unranked-2048 | recceval | 500 | 0 | 0.138 | 0.479 | 0.204 | 0.363 |
| unranked-4096 | repoeval-line | 500 | 0 | 0.256 | 0.469 | 0.332 | 0.393 |
| unranked-4096 | repoeval-api | 500 | 0 | 0.234 | 0.516 | 0.270 | 0.524 |
| unranked-4096 | lca-inproject | 500 | 1 | 0.246 | 0.489 | 0.294 | 0.472 |
| unranked-4096 | lca-inproject-large | 500 | 0 | 0.186 | 0.433 | 0.238 | 0.429 |
| unranked-4096 | lca-inproject-huge | 500 | 0 | 0.182 | 0.454 | 0.252 | 0.451 |
| unranked-4096 | recceval | 500 | 0 | 0.194 | 0.520 | 0.268 | 0.435 |
| draco-512 | repoeval-line | 500 | 0 | 0.272 | 0.489 | 0.352 | 0.410 |
| draco-512 | repoeval-api | 500 | 0 | 0.274 | 0.550 | 0.312 | 0.559 |
| draco-512 | lca-inproject | 500 | 0 | 0.220 | 0.468 | 0.260 | 0.456 |
| draco-512 | lca-inproject-large | 500 | 2 | 0.194 | 0.447 | 0.254 | 0.449 |
| draco-512 | lca-inproject-huge | 500 | 0 | 0.194 | 0.478 | 0.256 | 0.474 |
| draco-512 | recceval | 500 | 0 | 0.244 | 0.537 | 0.322 | 0.468 |
| draco-1024 | repoeval-line | 500 | 0 | 0.278 | 0.492 | 0.346 | 0.408 |
| draco-1024 | repoeval-api | 500 | 10 | 0.274 | 0.536 | 0.300 | 0.545 |
| draco-1024 | lca-inproject | 500 | 1 | 0.218 | 0.466 | 0.262 | 0.461 |
| draco-1024 | lca-inproject-large | 500 | 1 | 0.190 | 0.451 | 0.246 | 0.450 |
| draco-1024 | lca-inproject-huge | 500 | 1 | 0.192 | 0.465 | 0.252 | 0.459 |
| draco-1024 | recceval | 500 | 0 | 0.322 | 0.589 | 0.406 | 0.548 |
| draco-2048 | repoeval-line | 500 | 0 | 0.278 | 0.491 | 0.352 | 0.409 |
| draco-2048 | repoeval-api | 500 | 10 | 0.276 | 0.548 | 0.306 | 0.556 |
| draco-2048 | lca-inproject | 500 | 0 | 0.226 | 0.474 | 0.272 | 0.456 |
| draco-2048 | lca-inproject-large | 500 | 0 | 0.202 | 0.458 | 0.262 | 0.460 |
| draco-2048 | lca-inproject-huge | 500 | 0 | 0.186 | 0.469 | 0.256 | 0.463 |
| draco-2048 | recceval | 500 | 0 | 0.370 | 0.627 | 0.458 | 0.595 |
| draco-4096 | repoeval-line | 500 | 0 | 0.280 | 0.494 | 0.352 | 0.414 |
| draco-4096 | repoeval-api | 500 | 10 | 0.276 | 0.543 | 0.306 | 0.554 |
| draco-4096 | lca-inproject | 500 | 0 | 0.254 | 0.499 | 0.306 | 0.492 |
| draco-4096 | lca-inproject-large | 500 | 0 | 0.202 | 0.457 | 0.270 | 0.463 |
| draco-4096 | lca-inproject-huge | 500 | 1 | 0.186 | 0.467 | 0.252 | 0.459 |
| draco-4096 | recceval | 500 | 0 | 0.386 | 0.641 | 0.472 | 0.607 |

## Relevance of the retrieved code

Identifier coverage: of the reference's names missing from the prefix, the share the retrieved code shows, averaged over the tasks with such names. Line hits: the share of tasks whose retrieved code contains the first reference line.

| Condition | Dataset | Tasks with names to add | Identifier coverage | Line hits |
|---|---|---|---|---|
| bm25-512 | repoeval-line | 243 | 0.337 | 0.234 |
| bm25-512 | repoeval-api | 247 | 0.285 | 0.138 |
| bm25-512 | lca-inproject | 282 | 0.425 | 0.278 |
| bm25-512 | lca-inproject-large | 252 | 0.402 | 0.294 |
| bm25-512 | lca-inproject-huge | 259 | 0.324 | 0.192 |
| bm25-512 | recceval | 465 | 0.326 | 0.092 |
| bm25-1024 | repoeval-line | 243 | 0.442 | 0.282 |
| bm25-1024 | repoeval-api | 247 | 0.383 | 0.190 |
| bm25-1024 | lca-inproject | 282 | 0.516 | 0.308 |
| bm25-1024 | lca-inproject-large | 252 | 0.503 | 0.340 |
| bm25-1024 | lca-inproject-huge | 259 | 0.439 | 0.236 |
| bm25-1024 | recceval | 465 | 0.465 | 0.114 |
| bm25-2048 | repoeval-line | 243 | 0.525 | 0.318 |
| bm25-2048 | repoeval-api | 247 | 0.496 | 0.230 |
| bm25-2048 | lca-inproject | 282 | 0.582 | 0.342 |
| bm25-2048 | lca-inproject-large | 252 | 0.579 | 0.366 |
| bm25-2048 | lca-inproject-huge | 259 | 0.515 | 0.282 |
| bm25-2048 | recceval | 465 | 0.632 | 0.124 |
| bm25-4096 | repoeval-line | 243 | 0.597 | 0.340 |
| bm25-4096 | repoeval-api | 247 | 0.592 | 0.246 |
| bm25-4096 | lca-inproject | 282 | 0.659 | 0.354 |
| bm25-4096 | lca-inproject-large | 252 | 0.654 | 0.392 |
| bm25-4096 | lca-inproject-huge | 259 | 0.591 | 0.304 |
| bm25-4096 | recceval | 465 | 0.737 | 0.138 |
| unranked-512 | repoeval-line | 243 | 0.085 | 0.010 |
| unranked-512 | repoeval-api | 247 | 0.040 | 0.000 |
| unranked-512 | lca-inproject | 282 | 0.084 | 0.020 |
| unranked-512 | lca-inproject-large | 252 | 0.047 | 0.004 |
| unranked-512 | lca-inproject-huge | 259 | 0.092 | 0.004 |
| unranked-512 | recceval | 465 | 0.086 | 0.002 |
| unranked-1024 | repoeval-line | 243 | 0.145 | 0.012 |
| unranked-1024 | repoeval-api | 247 | 0.088 | 0.000 |
| unranked-1024 | lca-inproject | 282 | 0.167 | 0.026 |
| unranked-1024 | lca-inproject-large | 252 | 0.132 | 0.008 |
| unranked-1024 | lca-inproject-huge | 259 | 0.131 | 0.008 |
| unranked-1024 | recceval | 465 | 0.186 | 0.006 |
| unranked-2048 | repoeval-line | 243 | 0.217 | 0.032 |
| unranked-2048 | repoeval-api | 247 | 0.149 | 0.000 |
| unranked-2048 | lca-inproject | 282 | 0.265 | 0.046 |
| unranked-2048 | lca-inproject-large | 252 | 0.201 | 0.012 |
| unranked-2048 | lca-inproject-huge | 259 | 0.189 | 0.016 |
| unranked-2048 | recceval | 465 | 0.302 | 0.016 |
| unranked-4096 | repoeval-line | 243 | 0.311 | 0.050 |
| unranked-4096 | repoeval-api | 247 | 0.238 | 0.006 |
| unranked-4096 | lca-inproject | 282 | 0.419 | 0.086 |
| unranked-4096 | lca-inproject-large | 252 | 0.337 | 0.040 |
| unranked-4096 | lca-inproject-huge | 259 | 0.271 | 0.022 |
| unranked-4096 | recceval | 465 | 0.456 | 0.022 |
| draco-512 | repoeval-line | 243 | 0.078 | 0.016 |
| draco-512 | repoeval-api | 247 | 0.123 | 0.004 |
| draco-512 | lca-inproject | 282 | 0.118 | 0.004 |
| draco-512 | lca-inproject-large | 252 | 0.134 | 0.000 |
| draco-512 | lca-inproject-huge | 259 | 0.081 | 0.000 |
| draco-512 | recceval | 465 | 0.406 | 0.004 |
| draco-1024 | repoeval-line | 243 | 0.115 | 0.020 |
| draco-1024 | repoeval-api | 247 | 0.198 | 0.016 |
| draco-1024 | lca-inproject | 282 | 0.192 | 0.004 |
| draco-1024 | lca-inproject-large | 252 | 0.185 | 0.002 |
| draco-1024 | lca-inproject-huge | 259 | 0.104 | 0.000 |
| draco-1024 | recceval | 465 | 0.565 | 0.006 |
| draco-2048 | repoeval-line | 243 | 0.152 | 0.026 |
| draco-2048 | repoeval-api | 247 | 0.248 | 0.024 |
| draco-2048 | lca-inproject | 282 | 0.262 | 0.008 |
| draco-2048 | lca-inproject-large | 252 | 0.240 | 0.004 |
| draco-2048 | lca-inproject-huge | 259 | 0.144 | 0.006 |
| draco-2048 | recceval | 465 | 0.676 | 0.010 |
| draco-4096 | repoeval-line | 243 | 0.187 | 0.026 |
| draco-4096 | repoeval-api | 247 | 0.293 | 0.028 |
| draco-4096 | lca-inproject | 282 | 0.340 | 0.024 |
| draco-4096 | lca-inproject-large | 252 | 0.334 | 0.020 |
| draco-4096 | lca-inproject-huge | 259 | 0.186 | 0.012 |
| draco-4096 | recceval | 465 | 0.746 | 0.012 |

## Answers by coverage

Tasks · exact match · identifier match, for the tasks whose retrieved code showed none, part or all of the names to add.

| Condition | Dataset | None shown | Partial shown | Full shown |
|---|---|---|---|---|
| bm25-512 | repoeval-line | 150 · 0.100 · 0.127 | 19 · 0.053 · 0.053 | 74 · 0.527 · 0.581 |
| bm25-512 | repoeval-api | 166 · 0.078 · 0.108 | 21 · 0.000 · 0.000 | 60 · 0.517 · 0.683 |
| bm25-512 | lca-inproject | 155 · 0.103 · 0.110 | 13 · 0.000 · 0.077 | 114 · 0.711 · 0.728 |
| bm25-512 | lca-inproject-large | 144 · 0.049 · 0.062 | 12 · 0.000 · 0.000 | 96 · 0.562 · 0.594 |
| bm25-512 | lca-inproject-huge | 167 · 0.108 · 0.126 | 15 · 0.067 · 0.067 | 77 · 0.636 · 0.740 |
| bm25-512 | recceval | 300 · 0.067 · 0.100 | 26 · 0.077 · 0.115 | 139 · 0.561 · 0.683 |
| bm25-1024 | repoeval-line | 123 · 0.114 · 0.146 | 22 · 0.045 · 0.045 | 98 · 0.480 · 0.531 |
| bm25-1024 | repoeval-api | 137 · 0.109 · 0.124 | 28 · 0.036 · 0.036 | 82 · 0.512 · 0.634 |
| bm25-1024 | lca-inproject | 127 · 0.102 · 0.102 | 19 · 0.053 · 0.105 | 136 · 0.640 · 0.662 |
| bm25-1024 | lca-inproject-large | 115 · 0.043 · 0.052 | 18 · 0.000 · 0.000 | 119 · 0.521 · 0.571 |
| bm25-1024 | lca-inproject-huge | 133 · 0.105 · 0.135 | 22 · 0.045 · 0.045 | 104 · 0.548 · 0.635 |
| bm25-1024 | recceval | 232 · 0.043 · 0.095 | 33 · 0.061 · 0.061 | 200 · 0.550 · 0.650 |
| bm25-2048 | repoeval-line | 105 · 0.105 · 0.133 | 19 · 0.000 · 0.000 | 119 · 0.445 · 0.504 |
| bm25-2048 | repoeval-api | 108 · 0.111 · 0.120 | 33 · 0.030 · 0.030 | 106 · 0.415 · 0.509 |
| bm25-2048 | lca-inproject | 106 · 0.085 · 0.104 | 24 · 0.042 · 0.083 | 152 · 0.625 · 0.645 |
| bm25-2048 | lca-inproject-large | 93 · 0.054 · 0.065 | 24 · 0.000 · 0.000 | 135 · 0.504 · 0.563 |
| bm25-2048 | lca-inproject-huge | 112 · 0.116 · 0.143 | 24 · 0.042 · 0.042 | 123 · 0.569 · 0.650 |
| bm25-2048 | recceval | 153 · 0.072 · 0.124 | 36 · 0.139 · 0.139 | 276 · 0.522 · 0.612 |
| bm25-4096 | repoeval-line | 87 · 0.115 · 0.138 | 21 · 0.000 · 0.000 | 135 · 0.393 · 0.444 |
| bm25-4096 | repoeval-api | 81 · 0.099 · 0.160 | 41 · 0.049 · 0.049 | 125 · 0.376 · 0.464 |
| bm25-4096 | lca-inproject | 81 · 0.111 · 0.111 | 30 · 0.033 · 0.067 | 171 · 0.602 · 0.608 |
| bm25-4096 | lca-inproject-large | 74 · 0.027 · 0.054 | 28 · 0.000 · 0.000 | 150 · 0.500 · 0.547 |
| bm25-4096 | lca-inproject-huge | 91 · 0.088 · 0.110 | 28 · 0.036 · 0.036 | 140 · 0.507 · 0.571 |
| bm25-4096 | recceval | 105 · 0.086 · 0.162 | 35 · 0.057 · 0.057 | 325 · 0.508 · 0.591 |
| unranked-512 | repoeval-line | 211 · 0.076 · 0.090 | 19 · 0.000 · 0.053 | 13 · 0.231 · 0.385 |
| unranked-512 | repoeval-api | 230 · 0.083 · 0.104 | 12 · 0.000 · 0.000 | 5 · 0.000 · 0.000 |
| unranked-512 | lca-inproject | 249 · 0.096 · 0.100 | 17 · 0.059 · 0.059 | 16 · 0.188 · 0.250 |
| unranked-512 | lca-inproject-large | 231 · 0.078 · 0.091 | 16 · 0.000 · 0.000 | 5 · 0.200 · 0.200 |
| unranked-512 | lca-inproject-huge | 224 · 0.085 · 0.098 | 19 · 0.053 · 0.053 | 16 · 0.125 · 0.125 |
| unranked-512 | recceval | 416 · 0.060 · 0.103 | 16 · 0.000 · 0.000 | 33 · 0.606 · 0.667 |
| unranked-1024 | repoeval-line | 191 · 0.073 · 0.089 | 28 · 0.000 · 0.036 | 24 · 0.208 · 0.292 |
| unranked-1024 | repoeval-api | 212 · 0.085 · 0.108 | 22 · 0.000 · 0.000 | 13 · 0.000 · 0.000 |
| unranked-1024 | lca-inproject | 223 · 0.081 · 0.085 | 25 · 0.040 · 0.040 | 34 · 0.147 · 0.176 |
| unranked-1024 | lca-inproject-large | 206 · 0.058 · 0.068 | 23 · 0.000 · 0.043 | 23 · 0.130 · 0.130 |
| unranked-1024 | lca-inproject-huge | 210 · 0.081 · 0.095 | 26 · 0.000 · 0.000 | 23 · 0.087 · 0.130 |
| unranked-1024 | recceval | 362 · 0.066 · 0.105 | 31 · 0.000 · 0.032 | 72 · 0.361 · 0.458 |
| unranked-2048 | repoeval-line | 169 · 0.095 · 0.112 | 36 · 0.000 · 0.028 | 38 · 0.158 · 0.237 |
| unranked-2048 | repoeval-api | 191 · 0.084 · 0.105 | 32 · 0.031 · 0.031 | 24 · 0.042 · 0.125 |
| unranked-2048 | lca-inproject | 189 · 0.095 · 0.106 | 36 · 0.028 · 0.028 | 57 · 0.193 · 0.228 |
| unranked-2048 | lca-inproject-large | 180 · 0.061 · 0.072 | 39 · 0.026 · 0.051 | 33 · 0.061 · 0.091 |
| unranked-2048 | lca-inproject-huge | 191 · 0.094 · 0.110 | 32 · 0.000 · 0.000 | 36 · 0.167 · 0.222 |
| unranked-2048 | recceval | 306 · 0.056 · 0.101 | 36 · 0.000 · 0.028 | 123 · 0.382 · 0.472 |
| unranked-4096 | repoeval-line | 146 · 0.103 · 0.110 | 39 · 0.026 · 0.026 | 58 · 0.172 · 0.293 |
| unranked-4096 | repoeval-api | 164 · 0.104 · 0.116 | 45 · 0.000 · 0.022 | 38 · 0.053 · 0.105 |
| unranked-4096 | lca-inproject | 145 · 0.117 · 0.131 | 37 · 0.027 · 0.027 | 100 · 0.210 · 0.240 |
| unranked-4096 | lca-inproject-large | 141 · 0.064 · 0.085 | 49 · 0.000 · 0.020 | 62 · 0.145 · 0.161 |
| unranked-4096 | lca-inproject-huge | 165 · 0.079 · 0.097 | 43 · 0.023 · 0.023 | 51 · 0.157 · 0.176 |
| unranked-4096 | recceval | 236 · 0.030 · 0.072 | 35 · 0.029 · 0.029 | 194 · 0.428 · 0.521 |
| draco-512 | repoeval-line | 215 · 0.093 · 0.126 | 15 · 0.000 · 0.000 | 13 · 0.308 · 0.462 |
| draco-512 | repoeval-api | 204 · 0.098 · 0.123 | 22 · 0.000 · 0.000 | 21 · 0.143 · 0.143 |
| draco-512 | lca-inproject | 237 · 0.076 · 0.084 | 22 · 0.091 · 0.091 | 23 · 0.261 · 0.304 |
| draco-512 | lca-inproject-large | 207 · 0.058 · 0.087 | 20 · 0.000 · 0.050 | 25 · 0.120 · 0.120 |
| draco-512 | lca-inproject-huge | 230 · 0.074 · 0.083 | 14 · 0.000 · 0.000 | 15 · 0.067 · 0.200 |
| draco-512 | recceval | 257 · 0.082 · 0.144 | 38 · 0.053 · 0.053 | 170 · 0.529 · 0.606 |
| draco-1024 | repoeval-line | 204 · 0.098 · 0.118 | 19 · 0.000 · 0.000 | 20 · 0.500 · 0.550 |
| draco-1024 | repoeval-api | 183 · 0.104 · 0.109 | 29 · 0.000 · 0.000 | 35 · 0.086 · 0.086 |
| draco-1024 | lca-inproject | 211 · 0.095 · 0.104 | 33 · 0.061 · 0.061 | 38 · 0.132 · 0.211 |
| draco-1024 | lca-inproject-large | 190 · 0.047 · 0.074 | 28 · 0.000 · 0.036 | 34 · 0.206 · 0.206 |
| draco-1024 | lca-inproject-huge | 221 · 0.090 · 0.100 | 19 · 0.000 · 0.000 | 19 · 0.105 · 0.211 |
| draco-1024 | recceval | 181 · 0.088 · 0.160 | 41 · 0.146 · 0.146 | 243 · 0.531 · 0.617 |
| draco-2048 | repoeval-line | 194 · 0.098 · 0.119 | 22 · 0.000 · 0.000 | 27 · 0.296 · 0.370 |
| draco-2048 | repoeval-api | 165 · 0.121 · 0.139 | 38 · 0.000 · 0.000 | 44 · 0.114 · 0.136 |
| draco-2048 | lca-inproject | 190 · 0.105 · 0.111 | 33 · 0.030 · 0.030 | 59 · 0.153 · 0.220 |
| draco-2048 | lca-inproject-large | 175 · 0.057 · 0.086 | 32 · 0.000 · 0.031 | 45 · 0.156 · 0.156 |
| draco-2048 | lca-inproject-huge | 210 · 0.081 · 0.086 | 21 · 0.048 · 0.095 | 28 · 0.143 · 0.250 |
| draco-2048 | recceval | 130 · 0.077 · 0.138 | 40 · 0.125 · 0.150 | 295 · 0.536 · 0.627 |
| draco-4096 | repoeval-line | 183 · 0.098 · 0.109 | 27 · 0.000 · 0.000 | 33 · 0.333 · 0.394 |
| draco-4096 | repoeval-api | 152 · 0.138 · 0.151 | 42 · 0.000 · 0.000 | 53 · 0.057 · 0.094 |
| draco-4096 | lca-inproject | 168 · 0.107 · 0.113 | 34 · 0.059 · 0.059 | 80 · 0.250 · 0.312 |
| draco-4096 | lca-inproject-large | 154 · 0.065 · 0.097 | 28 · 0.000 · 0.036 | 70 · 0.171 · 0.186 |
| draco-4096 | lca-inproject-huge | 196 · 0.087 · 0.087 | 28 · 0.000 · 0.036 | 35 · 0.086 · 0.200 |
| draco-4096 | recceval | 99 · 0.081 · 0.131 | 38 · 0.132 · 0.132 | 328 · 0.512 · 0.604 |

## `bm25` by retrieval budget

Exact match / edit similarity; budget 0 is the baseline.

| Dataset | 0 | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|---|
| repoeval-line | 0.260 / 0.484 | 0.378 / 0.582 | 0.388 / 0.591 | 0.402 / 0.604 | 0.406 / 0.599 |
| repoeval-api | 0.280 / 0.556 | 0.330 / 0.612 | 0.370 / 0.621 | 0.368 / 0.618 | 0.362 / 0.622 |
| lca-inproject | 0.194 / 0.448 | 0.398 / 0.587 | 0.436 / 0.605 | 0.462 / 0.631 | 0.466 / 0.631 |
| lca-inproject-large | 0.202 / 0.455 | 0.332 / 0.559 | 0.360 / 0.573 | 0.388 / 0.595 | 0.400 / 0.606 |
| lca-inproject-huge | 0.192 / 0.476 | 0.344 / 0.573 | 0.354 / 0.589 | 0.370 / 0.599 | 0.370 / 0.596 |
| recceval | 0.078 / 0.422 | 0.230 / 0.543 | 0.276 / 0.573 | 0.362 / 0.624 | 0.388 / 0.651 |

## `unranked` by retrieval budget

Exact match / edit similarity; budget 0 is the baseline.

| Dataset | 0 | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|---|
| repoeval-line | 0.260 / 0.484 | 0.250 / 0.470 | 0.252 / 0.474 | 0.250 / 0.468 | 0.256 / 0.469 |
| repoeval-api | 0.280 / 0.556 | 0.256 / 0.537 | 0.250 / 0.520 | 0.244 / 0.519 | 0.234 / 0.516 |
| lca-inproject | 0.194 / 0.448 | 0.214 / 0.458 | 0.206 / 0.448 | 0.216 / 0.458 | 0.246 / 0.489 |
| lca-inproject-large | 0.202 / 0.455 | 0.192 / 0.446 | 0.178 / 0.434 | 0.180 / 0.431 | 0.186 / 0.433 |
| lca-inproject-huge | 0.192 / 0.476 | 0.192 / 0.464 | 0.180 / 0.453 | 0.192 / 0.465 | 0.182 / 0.454 |
| recceval | 0.078 / 0.422 | 0.106 / 0.439 | 0.118 / 0.448 | 0.138 / 0.479 | 0.194 / 0.520 |

## `draco` by retrieval budget

Exact match / edit similarity; budget 0 is the baseline.

| Dataset | 0 | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|---|
| repoeval-line | 0.260 / 0.484 | 0.272 / 0.489 | 0.278 / 0.492 | 0.278 / 0.491 | 0.280 / 0.494 |
| repoeval-api | 0.280 / 0.556 | 0.274 / 0.550 | 0.274 / 0.536 | 0.276 / 0.548 | 0.276 / 0.543 |
| lca-inproject | 0.194 / 0.448 | 0.220 / 0.468 | 0.218 / 0.466 | 0.226 / 0.474 | 0.254 / 0.499 |
| lca-inproject-large | 0.202 / 0.455 | 0.194 / 0.447 | 0.190 / 0.451 | 0.202 / 0.458 | 0.202 / 0.457 |
| lca-inproject-huge | 0.192 / 0.476 | 0.194 / 0.478 | 0.192 / 0.465 | 0.186 / 0.469 | 0.186 / 0.467 |
| recceval | 0.078 / 0.422 | 0.244 / 0.537 | 0.322 / 0.589 | 0.370 / 0.627 | 0.386 / 0.641 |

## Against `none`, task by task

| Condition | Dataset | Gained (only it right) | Lost (only baseline right) | Both right | Both wrong | Mean edit similarity change |
|---|---|---|---|---|---|---|
| bm25-512 | repoeval-line | 72 | 13 | 117 | 298 | +0.098 |
| bm25-512 | repoeval-api | 45 | 20 | 120 | 315 | +0.056 |
| bm25-512 | lca-inproject | 113 | 11 | 86 | 290 | +0.139 |
| bm25-512 | lca-inproject-large | 86 | 21 | 80 | 313 | +0.104 |
| bm25-512 | lca-inproject-huge | 89 | 13 | 83 | 315 | +0.097 |
| bm25-512 | recceval | 91 | 15 | 24 | 370 | +0.121 |
| bm25-1024 | repoeval-line | 84 | 20 | 110 | 286 | +0.108 |
| bm25-1024 | repoeval-api | 64 | 19 | 121 | 296 | +0.065 |
| bm25-1024 | lca-inproject | 132 | 11 | 86 | 271 | +0.157 |
| bm25-1024 | lca-inproject-large | 99 | 20 | 81 | 300 | +0.118 |
| bm25-1024 | lca-inproject-huge | 99 | 18 | 78 | 305 | +0.112 |
| bm25-1024 | recceval | 122 | 23 | 16 | 339 | +0.151 |
| bm25-2048 | repoeval-line | 89 | 18 | 112 | 281 | +0.121 |
| bm25-2048 | repoeval-api | 66 | 22 | 118 | 294 | +0.062 |
| bm25-2048 | lca-inproject | 152 | 18 | 79 | 251 | +0.182 |
| bm25-2048 | lca-inproject-large | 112 | 19 | 82 | 287 | +0.140 |
| bm25-2048 | lca-inproject-huge | 109 | 20 | 76 | 295 | +0.123 |
| bm25-2048 | recceval | 156 | 14 | 25 | 305 | +0.202 |
| bm25-4096 | repoeval-line | 92 | 19 | 111 | 278 | +0.116 |
| bm25-4096 | repoeval-api | 68 | 27 | 113 | 292 | +0.066 |
| bm25-4096 | lca-inproject | 150 | 14 | 83 | 253 | +0.183 |
| bm25-4096 | lca-inproject-large | 119 | 20 | 81 | 280 | +0.151 |
| bm25-4096 | lca-inproject-huge | 111 | 22 | 74 | 293 | +0.120 |
| bm25-4096 | recceval | 168 | 13 | 26 | 293 | +0.228 |
| unranked-512 | repoeval-line | 7 | 12 | 118 | 363 | -0.014 |
| unranked-512 | repoeval-api | 10 | 22 | 118 | 350 | -0.019 |
| unranked-512 | lca-inproject | 20 | 10 | 87 | 383 | +0.010 |
| unranked-512 | lca-inproject-large | 16 | 21 | 80 | 383 | -0.009 |
| unranked-512 | lca-inproject-huge | 13 | 13 | 83 | 391 | -0.012 |
| unranked-512 | recceval | 24 | 10 | 29 | 437 | +0.017 |
| unranked-1024 | repoeval-line | 14 | 18 | 112 | 356 | -0.010 |
| unranked-1024 | repoeval-api | 9 | 24 | 116 | 351 | -0.036 |
| unranked-1024 | lca-inproject | 18 | 12 | 85 | 385 | -0.000 |
| unranked-1024 | lca-inproject-large | 10 | 22 | 79 | 389 | -0.021 |
| unranked-1024 | lca-inproject-huge | 13 | 19 | 77 | 391 | -0.023 |
| unranked-1024 | recceval | 33 | 13 | 26 | 428 | +0.026 |
| unranked-2048 | repoeval-line | 15 | 20 | 110 | 355 | -0.016 |
| unranked-2048 | repoeval-api | 14 | 32 | 108 | 346 | -0.037 |
| unranked-2048 | lca-inproject | 22 | 11 | 86 | 381 | +0.010 |
| unranked-2048 | lca-inproject-large | 13 | 24 | 77 | 386 | -0.024 |
| unranked-2048 | lca-inproject-huge | 19 | 19 | 77 | 385 | -0.012 |
| unranked-2048 | recceval | 48 | 18 | 21 | 413 | +0.057 |
| unranked-4096 | repoeval-line | 22 | 24 | 106 | 348 | -0.014 |
| unranked-4096 | repoeval-api | 12 | 35 | 105 | 348 | -0.040 |
| unranked-4096 | lca-inproject | 41 | 15 | 82 | 362 | +0.041 |
| unranked-4096 | lca-inproject-large | 21 | 29 | 72 | 378 | -0.022 |
| unranked-4096 | lca-inproject-huge | 16 | 21 | 75 | 388 | -0.022 |
| unranked-4096 | recceval | 75 | 17 | 22 | 386 | +0.097 |
| draco-512 | repoeval-line | 11 | 5 | 125 | 359 | +0.005 |
| draco-512 | repoeval-api | 10 | 13 | 127 | 350 | -0.006 |
| draco-512 | lca-inproject | 20 | 7 | 90 | 383 | +0.019 |
| draco-512 | lca-inproject-large | 10 | 14 | 87 | 389 | -0.008 |
| draco-512 | lca-inproject-huge | 15 | 14 | 82 | 389 | +0.001 |
| draco-512 | recceval | 94 | 11 | 28 | 367 | +0.115 |
| draco-1024 | repoeval-line | 17 | 8 | 122 | 353 | +0.009 |
| draco-1024 | repoeval-api | 12 | 15 | 125 | 348 | -0.020 |
| draco-1024 | lca-inproject | 23 | 11 | 86 | 380 | +0.018 |
| draco-1024 | lca-inproject-large | 13 | 19 | 82 | 386 | -0.004 |
| draco-1024 | lca-inproject-huge | 14 | 14 | 82 | 390 | -0.011 |
| draco-1024 | recceval | 135 | 13 | 26 | 326 | +0.167 |
| draco-2048 | repoeval-line | 17 | 8 | 122 | 353 | +0.007 |
| draco-2048 | repoeval-api | 12 | 14 | 126 | 348 | -0.007 |
| draco-2048 | lca-inproject | 24 | 8 | 89 | 379 | +0.026 |
| draco-2048 | lca-inproject-large | 20 | 20 | 81 | 379 | +0.003 |
| draco-2048 | lca-inproject-huge | 15 | 18 | 78 | 389 | -0.007 |
| draco-2048 | recceval | 161 | 15 | 24 | 300 | +0.204 |
| draco-4096 | repoeval-line | 21 | 11 | 119 | 349 | +0.010 |
| draco-4096 | repoeval-api | 14 | 16 | 124 | 346 | -0.013 |
| draco-4096 | lca-inproject | 37 | 7 | 90 | 366 | +0.051 |
| draco-4096 | lca-inproject-large | 21 | 21 | 80 | 378 | +0.002 |
| draco-4096 | lca-inproject-huge | 15 | 18 | 78 | 389 | -0.009 |
| draco-4096 | recceval | 167 | 13 | 26 | 294 | +0.218 |

## `bm25` against `unranked` at the same budget, task by task

| Condition | Dataset | Gained (only it right) | Lost (only unranked right) | Both right | Both wrong | Mean edit similarity change |
|---|---|---|---|---|---|---|
| bm25-512 | repoeval-line | 76 | 12 | 113 | 299 | +0.113 |
| bm25-512 | repoeval-api | 52 | 15 | 113 | 320 | +0.076 |
| bm25-512 | lca-inproject | 107 | 15 | 92 | 286 | +0.129 |
| bm25-512 | lca-inproject-large | 95 | 25 | 71 | 309 | +0.113 |
| bm25-512 | lca-inproject-huge | 87 | 11 | 85 | 317 | +0.109 |
| bm25-512 | recceval | 86 | 24 | 29 | 361 | +0.104 |
| bm25-1024 | repoeval-line | 88 | 20 | 106 | 286 | +0.118 |
| bm25-1024 | repoeval-api | 72 | 12 | 113 | 303 | +0.101 |
| bm25-1024 | lca-inproject | 128 | 13 | 90 | 269 | +0.157 |
| bm25-1024 | lca-inproject-large | 105 | 14 | 75 | 306 | +0.140 |
| bm25-1024 | lca-inproject-huge | 98 | 11 | 79 | 312 | +0.136 |
| bm25-1024 | recceval | 101 | 22 | 37 | 340 | +0.125 |
| bm25-2048 | repoeval-line | 93 | 17 | 108 | 282 | +0.136 |
| bm25-2048 | repoeval-api | 74 | 12 | 110 | 304 | +0.099 |
| bm25-2048 | lca-inproject | 140 | 17 | 91 | 252 | +0.172 |
| bm25-2048 | lca-inproject-large | 116 | 12 | 78 | 294 | +0.165 |
| bm25-2048 | lca-inproject-huge | 104 | 15 | 81 | 300 | +0.135 |
| bm25-2048 | recceval | 128 | 16 | 53 | 303 | +0.145 |
| bm25-4096 | repoeval-line | 92 | 17 | 111 | 280 | +0.130 |
| bm25-4096 | repoeval-api | 77 | 13 | 104 | 306 | +0.106 |
| bm25-4096 | lca-inproject | 127 | 17 | 106 | 250 | +0.142 |
| bm25-4096 | lca-inproject-large | 122 | 15 | 78 | 285 | +0.173 |
| bm25-4096 | lca-inproject-huge | 109 | 15 | 76 | 300 | +0.142 |
| bm25-4096 | recceval | 113 | 16 | 81 | 290 | +0.131 |

## Tasks where `draco` retrieved nothing

`draco` retrieves nothing when no import in the prefix resolves into the repository, or those that do lead to no definition; those tasks get the `none` prompt. Tasks with nothing retrieved, per dataset and budget:

| Dataset | Tasks | `draco-512` | `draco-1024` | `draco-2048` | `draco-4096` |
|---|---|---|---|---|---|
| repoeval-line | 500 | 148 | 148 | 148 | 148 |
| repoeval-api | 500 | 146 | 146 | 146 | 146 |
| lca-inproject | 500 | 87 | 87 | 87 | 87 |
| lca-inproject-large | 500 | 78 | 78 | 78 | 78 |
| lca-inproject-huge | 500 | 97 | 97 | 97 | 97 |
| recceval | 500 | 2 | 2 | 2 | 2 |

Exact-match change against `none` in percentage points, at 2,048 tokens, on the tasks where `draco-2048` retrieved something:

| Dataset | Tasks with code retrieved | `none` exact match | `draco-2048` change | `bm25-2048` change |
|---|---|---|---|---|
| repoeval-line | 352 | 0.236 | +2.6 | +17.6 |
| repoeval-api | 354 | 0.220 | -0.6 | +11.3 |
| lca-inproject | 413 | 0.208 | +3.6 | +25.7 |
| lca-inproject-large | 422 | 0.206 | +0.2 | +19.7 |
| lca-inproject-huge | 403 | 0.203 | -1.0 | +18.6 |
| recceval | 498 | 0.078 | +29.3 | +28.5 |

## Tokens and cost

Every attempt counts, failed and retried calls included, as the provider reported them.

| Condition | Calls | Failed calls | Input tokens | Output tokens | Reasoning tokens | Cost |
|---|---|---|---|---|---|---|
| none | 3,026 | 32 | 4,324,371 | 358,978 | 0 | $0.2651 |
| bm25-512 | 3,041 | 50 | 5,853,534 | 356,420 | 0 | $0.3394 |
| bm25-1024 | 3,042 | 49 | 7,391,030 | 367,624 | 0 | $0.4138 |
| bm25-2048 | 3,033 | 39 | 10,453,699 | 369,016 | 0 | $0.5586 |
| bm25-4096 | 3,017 | 21 | 16,568,762 | 372,575 | 0 | $0.8515 |
| unranked-512 | 3,040 | 49 | 5,853,245 | 365,660 | 0 | $0.3414 |
| unranked-1024 | 3,032 | 37 | 7,392,538 | 376,779 | 0 | $0.4161 |
| unranked-2048 | 3,025 | 31 | 10,456,877 | 378,785 | 0 | $0.5620 |
| unranked-4096 | 3,012 | 13 | 16,593,794 | 380,434 | 0 | $0.8539 |
| draco-512 | 3,014 | 16 | 5,516,247 | 357,937 | 0 | $0.3152 |
| draco-1024 | 3,061 | 74 | 6,557,350 | 369,889 | 0 | $0.3514 |
| draco-2048 | 3,048 | 58 | 8,433,189 | 371,837 | 0 | $0.4262 |
| draco-4096 | 3,052 | 63 | 11,429,742 | 370,243 | 0 | $0.5518 |
| All | 39,443 | 532 | 116,824,378 | 4,796,177 | 0 | $6.2463 |

## Retrieval time

Measured in `prepare` on one machine, so compare methods within a run. Shared prompt building is not included. Per prompt: `index_seconds` and `query_seconds` in prompts.jsonl.

| Dataset | Method | Target files | Median index (ms) | Tasks | Median query (ms) | Total (s) |
|---|---|---|---|---|---|---|
| repoeval-line | none | 363 | 0.0 | 500 | 0.0 | 0.00 |
| repoeval-line | bm25 | 363 | 86.1 | 500 | 13.6 | 45.08 |
| repoeval-line | unranked | 363 | 37.9 | 500 | 0.1 | 15.32 |
| repoeval-line | draco | 363 | 120.7 | 500 | 2.7 | 51.53 |
| repoeval-api | none | 241 | 0.0 | 500 | 0.0 | 0.00 |
| repoeval-api | bm25 | 241 | 86.1 | 500 | 14.6 | 33.53 |
| repoeval-api | unranked | 241 | 38.0 | 500 | 0.1 | 10.61 |
| repoeval-api | draco | 241 | 124.2 | 500 | 3.8 | 36.45 |
| lca-inproject | none | 126 | 0.0 | 500 | 0.0 | 0.00 |
| lca-inproject | bm25 | 126 | 7.9 | 500 | 1.5 | 1.75 |
| lca-inproject | unranked | 126 | 3.4 | 500 | 0.1 | 0.43 |
| lca-inproject | draco | 126 | 19.7 | 500 | 2.2 | 4.00 |
| lca-inproject-large | none | 207 | 0.0 | 500 | 0.0 | 0.00 |
| lca-inproject-large | bm25 | 207 | 28.4 | 500 | 5.1 | 8.60 |
| lca-inproject-large | unranked | 207 | 12.1 | 500 | 0.1 | 2.51 |
| lca-inproject-large | draco | 207 | 66.5 | 500 | 2.3 | 17.63 |
| lca-inproject-huge | none | 244 | 0.0 | 500 | 0.0 | 0.00 |
| lca-inproject-huge | bm25 | 244 | 105.3 | 500 | 21.2 | 71.89 |
| lca-inproject-huge | unranked | 244 | 43.5 | 500 | 0.1 | 21.00 |
| lca-inproject-huge | draco | 244 | 276.0 | 500 | 3.4 | 149.82 |
| recceval | none | 500 | 0.0 | 500 | 0.0 | 0.00 |
| recceval | bm25 | 500 | 5.2 | 500 | 1.1 | 5.42 |
| recceval | unranked | 500 | 2.2 | 500 | 0.1 | 1.93 |
| recceval | draco | 500 | 16.9 | 500 | 1.3 | 20.11 |

## Calls per provider

| Provider | Calls |
|---|---|
| PrimeIntellect | 38,911 |
| not reported | 532 |

Scores are agreement with the reference line(s), ignoring indentation; they do not measure functional correctness. A task without a successful call scores zero. The relevance proxy reads the reference, so it compares methods after the fact.
