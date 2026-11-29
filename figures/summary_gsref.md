| Scenario | Method | lr | # params | RMSE (m/s) | shallow | deep | shallow high-k | wall (min) |
|---|---|---|---|---|---|---|---|---|
| lens_smooth | initial model | | | 340 | 169 | 135 | 57 | |
| | Gaussian (Gauss-FWI refinement), N 706 -> 3942 | 1 | 23652 | 159 | 57 | 134 | 41 | 4.9 |
| marmousi_smooth | initial model | | | 394 | 247 | 516 | 149 | |
| | Gaussian (Gauss-FWI refinement), N 1900 -> 4096 | 0.25 | 24576 | 240 | 112 | 332 | 95 | 7.3 |
| overthrust_smooth | initial model | | | 344 | 358 | 320 | 298 | |
| | Gaussian (Gauss-FWI refinement), N 1494 -> 4094 | 0.125 | 24564 | 221 | 216 | 228 | 196 | 5.2 |
| marmousi_linear | initial model | | | 481 | 339 | 607 | 149 | |
| | Gaussian (Gauss-FWI refinement), N 1900 -> 4096 | 0.5 | 24576 | 371 | 123 | 531 | 97 | 7.3 |
| overthrust_linear | initial model | | | 451 | 481 | 405 | 301 | |
| | Gaussian (Gauss-FWI refinement), N 1494 -> 4094 | 0.25 | 24564 | 260 | 253 | 268 | 217 | 3.4 |
| marmousi_const | initial model | | | 919 | 832 | 1011 | 179 | |
| | Gaussian (Gauss-FWI refinement), N 1900 -> 4096 | 0.25 | 24576 | 388 | 143 | 551 | 112 | 7.3 |
| overthrust_const | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Gaussian (Gauss-FWI refinement), N 1494 -> 4094 | 0.5 | 24564 | 280 | 220 | 350 | 200 | 3.4 |
| overthrust_const_fc2 | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Gaussian (Gauss-FWI refinement), N 1494 -> 4094 | 0.5 | 24564 | 494 | 364 | 638 | 200 | 3.5 |
| marmousi_const_fc2 | initial model | | | 919 | 832 | 1011 | 179 | |
| | Gaussian (Gauss-FWI refinement), N 1900 -> 4096 | 0.125 | 24576 | 691 | 333 | 954 | 151 | 7.3 |
