| Scenario | Method | lr | # params | RMSE (m/s) | shallow | deep | shallow high-k | wall (min) |
|---|---|---|---|---|---|---|---|---|
| lens_smooth | initial model | | | 340 | 169 | 135 | 57 | |
| | Gaussian (fixed N), N = 1596 | 2 | 9576 | 167 | 56 | 135 | 43 | 3.0 |
| marmousi_smooth | initial model | | | 394 | 247 | 516 | 149 | |
| | Gaussian (fixed N), N = 2394 | 0.5 | 14364 | 214 | 98 | 298 | 88 | 7.2 |
| overthrust_smooth | initial model | | | 344 | 358 | 320 | 298 | |
| | Gaussian (fixed N), N = 1995 | 1 | 11970 | 232 | 211 | 260 | 193 | 4.1 |
| marmousi_linear | initial model | | | 481 | 339 | 607 | 149 | |
| | Gaussian (fixed N), N = 2394 | 2 | 14364 | 310 | 101 | 444 | 92 | 7.2 |
| overthrust_linear | initial model | | | 451 | 481 | 405 | 301 | |
| | Gaussian (fixed N), N = 1995 | 1 | 11970 | 244 | 221 | 275 | 200 | 4.2 |
| marmousi_const | initial model | | | 919 | 832 | 1011 | 179 | |
| | Gaussian (fixed N), N = 2394 | 1 | 14364 | 414 | 142 | 592 | 107 | 6.8 |
| overthrust_const | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Gaussian (fixed N), N = 1995 | 1 | 11970 | 290 | 208 | 380 | 188 | 4.1 |
| overthrust_const_fc2 | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Gaussian (fixed N), N = 1995 | 1 | 11970 | 570 | 290 | 823 | 166 | 4.1 |
| marmousi_const_fc2 | initial model | | | 919 | 832 | 1011 | 179 | |
| | Gaussian (fixed N), N = 2394 | 1 | 14364 | 852 | 346 | 1201 | 151 | 7.3 |
