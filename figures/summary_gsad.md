| Scenario | Method | lr | # params | RMSE (m/s) | shallow | deep | shallow high-k | wall (min) |
|---|---|---|---|---|---|---|---|---|
| lens_smooth | initial model | | | 340 | 169 | 135 | 57 | |
| | Gaussian (adaptive), N 200 -> 1200 | 2 | 7200 | 204 | 89 | 204 | 46 | 4.0 |
| marmousi_smooth | initial model | | | 394 | 247 | 516 | 149 | |
| | Gaussian (adaptive), N 600 -> 3600 | 2 | 21600 | 258 | 114 | 360 | 97 | 6.8 |
| overthrust_smooth | initial model | | | 344 | 358 | 320 | 298 | |
| | Gaussian (adaptive), N 248 -> 1500 | 1 | 9000 | 289 | 261 | 326 | 210 | 1.9 |
| marmousi_linear | initial model | | | 481 | 339 | 607 | 149 | |
| | Gaussian (adaptive), N 600 -> 3600 | 4 | 21600 | 328 | 111 | 468 | 102 | 7.2 |
| overthrust_linear | initial model | | | 451 | 481 | 405 | 301 | |
| | Gaussian (adaptive), N 248 -> 1500 | 0.5 | 9000 | 306 | 282 | 338 | 228 | 4.1 |
| marmousi_const | initial model | | | 919 | 832 | 1011 | 179 | |
| | Gaussian (adaptive), N 600 -> 3600 | 2 | 21600 | 415 | 155 | 589 | 107 | 6.8 |
| overthrust_const | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Gaussian (adaptive), N 248 -> 1500 | 1 | 9000 | 306 | 247 | 376 | 209 | 5.5 |
| overthrust_const_fc2 | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Gaussian (adaptive), N 248 -> 1500 | 1 | 9000 | 547 | 314 | 769 | 202 | 5.6 |
| marmousi_const_fc2 | initial model | | | 919 | 832 | 1011 | 179 | |
| | Gaussian (adaptive), N 600 -> 3600 | 2 | 21600 | 875 | 536 | 1153 | 190 | 7.3 |
